#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train the byte-level BPE tokenizer for the looped-depth language models.

Why a custom tokenizer
----------------------
For a small model the vocabulary is a *parameter* budget decision, not a free
choice.  With tied embeddings the embedding matrix costs ``V * d_model``
parameters and the LM head costs ``V * d_model`` FLOPs per token per supervised
depth.  At d_model=512 and 8 unique blocks (~22.6M block parameters):

    V = 16,384  ->   8.4M embedding parameters
    V = 32,768  ->  16.8M
    V = 50,257  ->  25.7M   (GPT-2: more than all the transformer blocks)
    V = 151,669 ->  77.7M   (Qwen3)

Design (every choice maps to a requirement of the thesis code)
---------------------------------------------------------------
* Byte-level BPE with the full 256-byte initial alphabet: no <unk>, lossless
  round trip for any UTF-8 text, so ``decode(encode(x)) == x``.
* Digits are split individually (Digits(individual_digits=True)).  Number
  tokenization measurably affects arithmetic (Singh & Strouse, 2024); single
  digits give every number the same aligned representation, which is what the
  GSM8K-style training data needs.  Cost: longer sequences for numeric text.
* ``<|endoftext|>`` is id 0 and is the only true special token.  The thesis
  code reuses EOS as padding, and its loader infers ``<|endoftext|>`` from a
  bare tokenizer.json (no tokenizer_config.json is needed).
* The think delimiters are added as *non-special* tokens: one id each, never
  split by BPE, and they SURVIVE ``decode(..., skip_special_tokens=True)``.
  The evaluation code (``extract_after_think``) searches decoded text for the
  end-of-thinking marker; if it were a special token it would be stripped.
* Exactly ``--vocab-size`` tokens in total (default 16,384 = the default
  ``ModelConfig.vocab_size``), so no embedding rows are wasted.
* The tokenizer corpus is the thesis mixture itself (same sources, same
  weights, train split only, validation holdout excluded, benchmark n-gram
  decontamination applied), with a fraction of rendered chat transcripts so
  "User:", "Assistant:", "\\boxed{" and "The final answer is" become single
  tokens or short merges.

Usage
-----
    # Real run: streams the thesis mixture (needs `datasets` + network)
    python train_tokenizer.py train \
        --thesis-module thesis_recursive_16_pretrain_v2_1.py \
        --out modern_reasoning_tokenizer.json --vocab-size 16384 \
        --max-chars 200000000

    # Offline / custom text (no thesis module needed)
    python train_tokenizer.py train --corpus ./my_texts --out tok.json

    # Re-inspect any tokenizer.json
    python train_tokenizer.py inspect --tokenizer modern_reasoning_tokenizer.json

Dependencies: ``pip install tokenizers``  (``datasets`` + the thesis module's
own dependencies for the real run; ``transformers`` is optional and only used
for an extra load check).

References: Sennrich et al. (2016) BPE; Wang et al. (2020) byte-level BPE;
Singh & Strouse (2024) Tokenization counts; Tao et al. (2024) Scaling Laws with
Vocabulary.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import logging
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers
from tokenizers import pre_tokenizers, processors, trainers

LOGGER = logging.getLogger("train-tokenizer")

EOS_TOKEN = "<|endoftext|>"
# Must equal THINK_START / THINK_END in the thesis module.  When a thesis module
# is supplied its constants override these, so the two can never drift apart.
DEFAULT_THINK_START = "<think>"
DEFAULT_THINK_END = "<｜end▁of▁thinking｜>"


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------


class Source:
    """A named, weighted source of plain-text documents."""

    def __init__(self, name: str, weight: float, make: Callable[[], Iterator[str]]):
        self.name, self.weight, self.make = name, weight, make


def load_thesis_module(path: str | Path):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Thesis module not found: {path}")
    spec = importlib.util.spec_from_file_location("thesis_module", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["thesis_module"] = module
    spec.loader.exec_module(module)  # no import-time side effects by design
    return module


def _render_chat(thesis: Any, messages: Sequence[dict]) -> str:
    template = thesis.ChatTemplate()
    prefix = {
        "system": template.system_prefix,
        "user": template.user_prefix,
        "assistant": template.assistant_prefix,
    }
    parts = [
        prefix[m["role"]] + str(m["content"])
        for m in messages
        if m.get("role") in prefix and str(m.get("content", "")).strip()
    ]
    return template.turn_sep.join(parts)


def thesis_sources(thesis: Any, args: argparse.Namespace) -> list[Source]:
    """Thesis pretraining + SFT mixtures, train split, holdout excluded."""
    blocklist = None
    if not args.no_decontaminate and hasattr(thesis, "build_benchmark_ngram_blocklist"):
        data_cfg = thesis.DataConfig()
        blocklist = thesis.build_benchmark_ngram_blocklist(
            data_cfg.decontaminate_benchmarks, data_cfg.decontaminate_ngram
        )
    permille = thesis.DataConfig().holdout_permille
    params = inspect.signature(thesis._filtered_source).parameters

    def opener(spec: Any, chat: bool) -> Callable[[], Iterator[str]]:
        def make() -> Iterator[str]:
            kwargs: dict[str, Any] = dict(
                spec=spec, split="train", revision=None, shard_id=0, num_shards=1,
                seed=args.seed, holdout=False, holdout_permille=permille,
            )
            if "decontam_blocklist" in params:
                kwargs["decontam_blocklist"] = blocklist
                kwargs["decontam_ngram"] = thesis.DataConfig().decontaminate_ngram
            for item in thesis._filtered_source(**kwargs):
                text = _render_chat(thesis, item) if chat else str(item)
                if text.strip():
                    yield text
        return make

    sources: list[Source] = []
    cf = args.chat_fraction
    for spec in thesis.PRETRAIN_SPECS:
        sources.append(Source(f"pretrain/{spec.name}", spec.weight * (1 - cf), opener(spec, False)))
    for spec in thesis.SFT_SPECS:
        sources.append(Source(f"chat/{spec.name}", spec.weight * cf, opener(spec, True)))
    return sources


def directory_sources(paths: Sequence[str], glob: str) -> list[Source]:
    files: list[Path] = []
    for p in map(Path, paths):
        files.extend(sorted(p.rglob(glob)) if p.is_dir() else [p])
    files = [f for f in files if f.is_file()]
    if not files:
        raise FileNotFoundError(f"No files matched {paths} / {glob}")

    def make() -> Iterator[str]:
        for f in files:
            try:
                text = f.read_text(encoding="utf-8", errors="ignore")
            except OSError as exc:  # pragma: no cover
                LOGGER.warning("skipping %s: %s", f, exc)
                continue
            if text.strip():
                yield text

    return [Source("local-files", 1.0, make)]


def sample_corpus(
    sources: list[Source], max_chars: int, max_doc_chars: int, seed: int,
    scrub: Sequence[str], eval_every: int, eval_cap_chars: int,
    stats: dict[str, Any], eval_docs: list[str],
) -> Iterator[str]:
    """Weighted document stream; every ``eval_every``-th doc is held out for
    the report instead of training.  Marker strings are scrubbed because the
    BPE trainer does not extract added tokens from raw text and would learn
    merges over the literal characters of ``<think>``."""
    rng = random.Random(seed)
    iters = [s.make() for s in sources]
    weights = [max(s.weight, 0.0) for s in sources]
    chars = defaultdict(int)
    docs = defaultdict(int)
    total = 0
    n_seen = 0
    eval_chars = 0
    last_log = time.time()
    try:
        while total < max_chars:
            if not any(w > 0 for w in weights):
                raise RuntimeError("All corpus sources are exhausted or empty")
            i = rng.choices(range(len(sources)), weights=weights, k=1)[0]
            try:
                text = next(iters[i])
            except StopIteration:
                if docs[sources[i].name] == 0:
                    LOGGER.warning("source %s produced nothing; dropping it", sources[i].name)
                    weights[i] = 0.0
                else:
                    iters[i] = sources[i].make()  # restart a finite source
                continue
            for marker in scrub:
                text = text.replace(marker, "\n")
            text = text.replace("\x00", "")[:max_doc_chars]
            if not text.strip():
                continue
            n_seen += 1
            if eval_every and n_seen % eval_every == 0 and eval_chars < eval_cap_chars:
                eval_docs.append(text)
                eval_chars += len(text)
                continue
            chars[sources[i].name] += len(text)
            docs[sources[i].name] += 1
            total += len(text)
            if time.time() - last_log > 30:
                LOGGER.info("corpus: %.1fM / %.1fM chars", total / 1e6, max_chars / 1e6)
                last_log = time.time()
            yield text
    finally:
        stats["chars_by_source"] = dict(chars)
        stats["docs_by_source"] = dict(docs)
        stats["train_chars"] = total
        stats["eval_docs"] = len(eval_docs)
        stats["eval_chars"] = eval_chars


# ---------------------------------------------------------------------------
# Tokenizer construction
# ---------------------------------------------------------------------------


def build_tokenizer(split_digits: bool, nfc: bool) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token=None))
    if nfc:
        tok.normalizer = normalizers.NFC()
    steps: list[Any] = []
    if split_digits:
        steps.append(pre_tokenizers.Digits(individual_digits=True))
    steps.append(pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True))
    tok.pre_tokenizer = pre_tokenizers.Sequence(steps)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    return tok


def train_tokenizer(
    corpus: Iterator[str], vocab_size: int, think_start: str, think_end: str,
    reserved: int, split_digits: bool, nfc: bool, min_frequency: int,
) -> Tokenizer:
    n_post_added = 2 + reserved  # think markers + reserved slots
    bpe_size = vocab_size - n_post_added
    if bpe_size <= 256 + 1:
        raise ValueError("vocab_size is too small for a byte-level alphabet")
    tok = build_tokenizer(split_digits, nfc)
    trainer = trainers.BpeTrainer(
        vocab_size=bpe_size,
        min_frequency=min_frequency,
        special_tokens=[EOS_TOKEN],  # id 0
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(corpus, trainer=trainer)
    # Non-special added tokens: atomic in encode(), kept by decode().
    tok.add_tokens([
        AddedToken(think_start, special=False, normalized=False),
        AddedToken(think_end, special=False, normalized=False),
    ])
    if reserved:
        tok.add_special_tokens([
            AddedToken(f"<|reserved_{i}|>", special=True, normalized=False)
            for i in range(reserved)
        ])
    return tok


# ---------------------------------------------------------------------------
# Verification and report
# ---------------------------------------------------------------------------


ROUNDTRIP_SAMPLES = [
    "Hello, world!",
    "def f(x):\n    return x ** 2  # square\n",
    "Tab\tseparated\tvalues\r\nand CRLF line endings\r\n",
    "   leading spaces and trailing spaces   ",
    "Unicode: naïve café — 你好 — Привет — 😀 — ∑ ∫ ≤ ≥ ≠",
    "LaTeX: \\frac{a}{b} + \\sqrt{x^2+1} = \\boxed{42}",
    "Numbers: 0 1 12 123 1234567890 3.14159 -42 1,000,000 1e-5",
    "",
]


def verify(tok: Tokenizer, vocab_size: int, think_start: str, think_end: str,
           split_digits: bool) -> list[str]:
    """Hard checks the thesis code relies on.  Returns a list of failures."""
    bad: list[str] = []
    size = tok.get_vocab_size(with_added_tokens=True)
    if size != vocab_size:
        bad.append(f"vocab size {size} != requested {vocab_size} "
                   "(corpus too small to learn enough merges?)")
    if tok.token_to_id(EOS_TOKEN) != 0:
        bad.append("EOS is not id 0")
    for marker in (think_start, think_end):
        ids = tok.encode(marker, add_special_tokens=False).ids
        if len(ids) != 1:
            bad.append(f"{marker!r} encodes to {len(ids)} ids, expected 1")
        kept = tok.decode(ids, skip_special_tokens=True)
        if kept != marker:
            bad.append(f"{marker!r} is stripped by skip_special_tokens decoding")
    if tok.decode([0], skip_special_tokens=True) != "":
        bad.append("EOS should be dropped by skip_special_tokens decoding")
    if split_digits:
        n = len(tok.encode("1234567890", add_special_tokens=False).ids)
        if n != 10:
            bad.append(f"digits are not split individually ({n} tokens for 10 digits)")
    for text in ROUNDTRIP_SAMPLES:
        if tok.decode(tok.encode(text, add_special_tokens=False).ids) != text:
            bad.append(f"round trip failed for {text[:40]!r}")
    both = f"{think_start}\nreasoning 12\n{think_end}\nThe final answer is \\boxed{{12}}"
    if tok.decode(tok.encode(both, add_special_tokens=False).ids) != both:
        bad.append("think-block round trip failed")
    return bad


def report(tok: Tokenizer, eval_docs: Sequence[str], dims: Sequence[int],
           think_start: str, think_end: str) -> None:
    V = tok.get_vocab_size(with_added_tokens=True)
    print(f"\nvocabulary size: {V:,}  (multiple of 64: {V % 64 == 0})")
    print("embedding parameters V*d (tied embeddings):")
    for d in dims:
        print(f"  d_model={d:<5d} {V * d / 1e6:6.2f}M")
    sample = (
        f"{think_start}\nNatalia sold 48/2 = 24 clips in May. 48 + 24 = 72.\n{think_end}\n"
        "The final answer is \\boxed{72}"
    )
    print("\nsample tokenization:")
    print("  " + " | ".join(tok.encode(sample, add_special_tokens=False).tokens))
    if eval_docs:
        n_tok = n_bytes = n_words = 0
        used: set[int] = set()
        for doc in eval_docs:
            ids = tok.encode(doc, add_special_tokens=False).ids
            n_tok += len(ids)
            n_bytes += len(doc.encode("utf-8"))
            n_words += len(doc.split())
            used.update(ids)
        print(f"\nheld-out text ({len(eval_docs)} docs, {n_bytes/1e6:.1f} MB):")
        print(f"  bytes/token      : {n_bytes / max(n_tok, 1):.3f}")
        print(f"  tokens/word      : {n_tok / max(n_words, 1):.3f}")
        print(f"  vocab used       : {len(used) / V:.1%}  "
              "(low => vocab larger than the data supports)")
    vocab = tok.get_vocab()
    longest = sorted(vocab, key=len, reverse=True)[:12]
    print("\nlongest vocabulary entries (sanity check for junk merges):")
    print("  " + " | ".join(repr(t) for t in longest))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_train(args: argparse.Namespace) -> int:
    thesis = load_thesis_module(args.thesis_module) if args.thesis_module else None
    think_start = getattr(thesis, "THINK_START", DEFAULT_THINK_START)
    think_end = getattr(thesis, "THINK_END", DEFAULT_THINK_END)
    if args.vocab_size % 64:
        LOGGER.warning("vocab_size %d is not a multiple of 64 (slower GPU matmuls)",
                       args.vocab_size)

    if args.corpus:
        sources = directory_sources(args.corpus, args.glob)
    elif thesis is not None:
        sources = thesis_sources(thesis, args)
    else:
        raise SystemExit("Provide --thesis-module (real mixture) or --corpus (local text)")

    stats: dict[str, Any] = {}
    eval_docs: list[str] = []
    corpus = sample_corpus(
        sources, args.max_chars, args.max_doc_chars, args.seed,
        scrub=(think_start, think_end), eval_every=args.eval_every,
        eval_cap_chars=args.eval_cap_chars, stats=stats, eval_docs=eval_docs,
    )
    t0 = time.time()
    tok = train_tokenizer(
        corpus, args.vocab_size, think_start, think_end, args.reserved,
        split_digits=not args.no_split_digits, nfc=args.nfc,
        min_frequency=args.min_frequency,
    )
    LOGGER.info("trained in %.0fs on %.1fM chars", time.time() - t0, stats["train_chars"] / 1e6)

    failures = verify(tok, args.vocab_size, think_start, think_end, not args.no_split_digits)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out))
    meta = {
        "vocab_size": tok.get_vocab_size(with_added_tokens=True),
        "eos_token": EOS_TOKEN, "eos_id": tok.token_to_id(EOS_TOKEN),
        "think_start": think_start, "think_end": think_end,
        "think_start_id": tok.token_to_id(think_start),
        "think_end_id": tok.token_to_id(think_end),
        "split_digits": not args.no_split_digits, "nfc": args.nfc,
        "reserved": args.reserved, "seed": args.seed,
        "tokenizer_sha256": sha256_file(out),
        "thesis_module_sha256": sha256_file(Path(args.thesis_module)) if args.thesis_module else None,
        "corpus": stats, "verify_failures": failures,
        "tokenizers_version": __import__("tokenizers").__version__,
    }
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    report(tok, eval_docs, args.dims, think_start, think_end)
    if failures:
        print("\nVERIFICATION FAILED:")
        for f in failures:
            print("  -", f)
        return 1
    print(f"\nOK. Wrote {out} (sha256 {meta['tokenizer_sha256'][:16]}...) and {out}.meta.json")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    tok = Tokenizer.from_file(args.tokenizer)
    thesis = load_thesis_module(args.thesis_module) if args.thesis_module else None
    think_start = getattr(thesis, "THINK_START", DEFAULT_THINK_START)
    think_end = getattr(thesis, "THINK_END", DEFAULT_THINK_END)
    docs: list[str] = []
    if args.sample_text:
        docs = [Path(p).read_text(encoding="utf-8", errors="ignore") for p in args.sample_text]
    report(tok, docs, args.dims, think_start, think_end)
    failures = verify(tok, tok.get_vocab_size(with_added_tokens=True), think_start, think_end,
                      split_digits=True)
    print("\nchecks:", "ALL PASSED" if not failures else failures)
    return 0 if not failures else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train and verify a tokenizer")
    t.add_argument("--out", default="modern_reasoning_tokenizer.json")
    t.add_argument("--vocab-size", type=int, default=16384)
    t.add_argument("--thesis-module", default=None,
                   help="path to the thesis .py (real mixture + exact special-token strings)")
    t.add_argument("--corpus", nargs="+", default=None, help="local files/dirs instead of the mixture")
    t.add_argument("--glob", default="*", help="file pattern inside --corpus directories")
    t.add_argument("--max-chars", type=int, default=200_000_000)
    t.add_argument("--max-doc-chars", type=int, default=20_000)
    t.add_argument("--chat-fraction", type=float, default=0.10,
                   help="share of the corpus taken from rendered SFT chat transcripts")
    t.add_argument("--min-frequency", type=int, default=2)
    t.add_argument("--reserved", type=int, default=0, help="extra reserved special tokens")
    t.add_argument("--no-split-digits", action="store_true")
    t.add_argument("--nfc", action="store_true", help="NFC-normalize (makes decode lossy for non-NFC text)")
    t.add_argument("--no-decontaminate", action="store_true")
    t.add_argument("--eval-every", type=int, default=50, help="hold out every Nth doc for the report")
    t.add_argument("--eval-cap-chars", type=int, default=5_000_000)
    t.add_argument("--dims", type=int, nargs="+", default=[384, 512, 768])
    t.add_argument("--seed", type=int, default=1026)
    t.set_defaults(fn=cmd_train)

    i = sub.add_parser("inspect", help="report and verify an existing tokenizer.json")
    i.add_argument("--tokenizer", required=True)
    i.add_argument("--thesis-module", default=None)
    i.add_argument("--sample-text", nargs="*", default=None)
    i.add_argument("--dims", type=int, nargs="+", default=[384, 512, 768])
    i.set_defaults(fn=cmd_inspect)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        datefmt="%H:%M:%S")
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
