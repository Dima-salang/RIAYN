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

Memory behaviour (important on Colab / small machines)
------------------------------------------------------
The BPE trainer's memory is NOT used while text is being collected.  It is used
afterwards, in the merge phase, and it scales with the number of *distinct*
pre-tokenized words (not characters).  Ordinary prose saturates quickly;
base64 blobs, hashes, minified code and generated data keep producing new
words, so a small share of such text can multiply peak RAM.  (Measured on a
30M-character corpus of random base64/identifiers: 0.16 GB when collection
ended, 2.3 GB at the peak.)  This script therefore:

* drops unbroken non-space runs longer than ``--max-word-chars`` (default 100):
  they never become useful tokens but each one is a never-repeating word;
* collects the corpus into memory first and releases the dataset streams, so
  streaming buffers do not coexist with the trainer's peak;
* calibrates: trains on a 4M-character slice, measures peak RSS per character,
  and, if the projection for the full corpus exceeds ``--max-rss-gb`` (default:
  60% of total/cgroup RAM), shortens the corpus to fit.  The projection is
  linear in characters, which over-estimates (distinct words grow sub-linearly),
  so it errs on the safe side.  ``--max-rss-gb -1`` disables the check.

Usage
-----
    # Real run: streams the thesis mixture (needs `datasets` + network)
    python train_tokenizer.py train \
        --thesis-module thesis_recursive_16_pretrain_v2.py \
        --out modern_reasoning_tokenizer.json --vocab-size 16384 \
        --max-chars 100000000

    # Config-driven run (all train flags can live in a YAML file)
    python train_tokenizer.py train --config configs/tokenizer.yaml
    # Any explicit CLI flag overrides the YAML value, e.g.:
    python train_tokenizer.py train --config configs/tokenizer.yaml \
        --wandb --wandb-run-name tokenizer-16k

    # Optional Weights & Biases logging (standard logging still runs)
    python train_tokenizer.py train \
        --thesis-module thesis_recursive_16_pretrain_v2.py \
        --out modern_reasoning_tokenizer.json \
        --wandb --wandb-run-name tokenizer-16k
    # Prefer WANDB_API_KEY in the environment over --wandb-token, which can
    # leak through shell history or process listings.  Tokens are rejected in
    # YAML config files.

    # Offline / custom text (no thesis module needed)
    python train_tokenizer.py train --corpus ./my_texts --out tok.json

    # Re-inspect any tokenizer.json
    python train_tokenizer.py inspect --tokenizer modern_reasoning_tokenizer.json

    # Tokenizer YAML config (keys = CLI flags with '-' -> '_'):
    #   out, vocab_size, thesis_module, corpus, glob, max_chars, max_doc_chars,
    #   max_word_chars, max_rss_gb, chat_fraction, min_frequency, reserved,
    #   split_digits, nfc, decontaminate, eval_every, eval_cap_chars, dims,
    #   seed, wandb, wandb_project, wandb_run_name, wandb_entity, wandb_tags,
    #   wandb_mode
    # Negated CLI flags are written positively in YAML:
    #   split_digits: true       (default; --no-split-digits => false)
    #   decontaminate: true      (default; --no-decontaminate => false)
    # See configs/tokenizer.yaml for a commented example.

Dependencies: ``pip install tokenizers pyyaml psutil``  (``pyyaml`` is only
needed for ``--config``; ``psutil`` improves memory readings but a /proc
fallback exists; ``datasets`` + the thesis module's own dependencies for the
real run; ``transformers`` is optional and only used for an extra load check).

References: Sennrich et al. (2016) BPE; Wang et al. (2020) byte-level BPE;
Singh & Strouse (2024) Tokenization counts; Tao et al. (2024) Scaling Laws with
Vocabulary.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import inspect
import json
import logging
import os
import random
import re
import sys
import threading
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

# Share of total (cgroup-aware) RAM the whole process may reach at its peak.
AUTO_RSS_FRACTION = 0.60
# Calibration: train on this many characters to measure peak RSS per character.
CALIBRATION_CHARS = 4_000_000
# Skip calibration when the whole corpus is barely larger than the slice.
MIN_CALIBRATION_TOTAL = 6_000_000


# ---------------------------------------------------------------------------
# Memory monitoring
# ---------------------------------------------------------------------------


def current_rss_gb() -> float:
    """Resident set size of this process in GiB (NaN if unavailable)."""
    try:
        import psutil

        return psutil.Process().memory_info().rss / 2**30
    except Exception:
        pass
    try:
        with open("/proc/self/statm", encoding="utf-8") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
    except Exception:
        return float("nan")


def _cgroup_limit_gb() -> float | None:
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if raw.isdigit():
            gb = int(raw) / 2**30
            if gb < 4096:  # ignore the "unlimited" sentinels
                return gb
    return None


def total_ram_gb() -> float:
    """Usable RAM in GiB: the smaller of physical memory and any cgroup limit."""
    candidates: list[float] = []
    try:
        import psutil

        candidates.append(psutil.virtual_memory().total / 2**30)
    except Exception:
        try:
            candidates.append(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30)
        except Exception:
            pass
    cg = _cgroup_limit_gb()
    if cg:
        candidates.append(cg)
    return min(candidates) if candidates else float("nan")


class RssMonitor:
    """Background RSS sampler that tracks the peak, including inside the Rust
    trainer (which releases the GIL, so the thread keeps running)."""

    def __init__(self, interval: float = 0.25) -> None:
        self.interval = interval
        self.last_gb = current_rss_gb()
        self.peak_gb = self.last_gb if self.last_gb == self.last_gb else 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="rss-monitor", daemon=True)

    def start(self) -> "RssMonitor":
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        self.sample()

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self.sample()

    def sample(self) -> float:
        gb = current_rss_gb()
        if gb == gb:  # not NaN
            self.last_gb = gb
            self.peak_gb = max(self.peak_gb, gb)
        return self.last_gb

    def reset_peak(self) -> float:
        """Forget the old peak; returns the current RSS (the new baseline)."""
        gb = self.sample()
        self.peak_gb = gb
        return gb


def resolve_rss_limit(max_rss_gb: float) -> float:
    """CLI/YAML value -> absolute limit in GiB (0 = disabled)."""
    if max_rss_gb < 0:
        return 0.0
    if max_rss_gb > 0:
        return float(max_rss_gb)
    total = total_ram_gb()
    return AUTO_RSS_FRACTION * total if total == total else 0.0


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
    on_progress: Callable[[int, int, int], None] | None = None,
    max_word_chars: int = 0,
) -> Iterator[str]:
    """Weighted document stream; every ``eval_every``-th doc is held out for
    the report instead of training.  Marker strings are scrubbed because the
    BPE trainer does not extract added tokens from raw text and would learn
    merges over the literal characters of ``<think>``.

    ``max_word_chars > 0`` removes unbroken non-whitespace runs longer than
    that (base64, hashes, separator lines): they never become useful tokens but
    each one adds a never-repeating entry to the trainer's word table.

    ``on_progress(train_chars, eval_chars, docs_seen)`` is called at most every
    30 seconds while the corpus is consumed; it feeds the optional W&B logger
    and does not affect the stream."""
    rng = random.Random(seed)
    iters = [s.make() for s in sources]
    weights = [max(s.weight, 0.0) for s in sources]
    chars = defaultdict(int)
    docs = defaultdict(int)
    total = 0
    n_seen = 0
    eval_chars = 0
    long_runs_removed = 0
    long_chars_removed = 0
    long_run = re.compile(r"\S{%d,}" % (max_word_chars + 1)) if max_word_chars > 0 else None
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
            if long_run is not None:
                before = len(text)
                text, n_removed = long_run.subn(" ", text)
                if n_removed:
                    long_runs_removed += n_removed
                    long_chars_removed += before - len(text)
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
                LOGGER.info("corpus: %.1fM / %.1fM chars | rss %.2f GB",
                            total / 1e6, max_chars / 1e6, current_rss_gb())
                if on_progress is not None:
                    on_progress(total, eval_chars, n_seen)
                last_log = time.time()
            yield text
    finally:
        stats["chars_by_source"] = dict(chars)
        stats["docs_by_source"] = dict(docs)
        stats["train_chars"] = total
        stats["eval_docs"] = len(eval_docs)
        stats["eval_chars"] = eval_chars
        stats["long_runs_removed"] = long_runs_removed
        stats["long_run_chars_removed"] = long_chars_removed
        stats["rss_gb_at_corpus_end"] = current_rss_gb()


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


def fit_corpus_to_memory(
    docs: list[str], limit_gb: float, monitor: RssMonitor,
    train_fn: Callable[[Iterator[str]], Any],
) -> tuple[list[str], dict[str, Any]]:
    """Shorten ``docs`` so the trainer's peak RSS is projected to stay under
    ``limit_gb``.  ``docs`` is in random-mixture order, so any prefix is
    representative.  Returns (docs_to_use, info)."""
    total = sum(len(d) for d in docs)
    info: dict[str, Any] = {"requested_chars": total, "used_chars": total,
                            "calibrated": False, "trimmed": False}
    if limit_gb <= 0 or total <= MIN_CALIBRATION_TOTAL:
        return docs, info
    cal_docs: list[str] = []
    cal_chars = 0
    for doc in docs:
        cal_docs.append(doc)
        cal_chars += len(doc)
        if cal_chars >= CALIBRATION_CHARS:
            break
    baseline = monitor.reset_peak()
    t0 = time.time()
    train_fn(iter(cal_docs))
    time.sleep(2 * monitor.interval)
    monitor.sample()
    peak = monitor.peak_gb
    per_char = max(peak - baseline, 0.0) / max(cal_chars, 1)  # GiB per character
    allowed = limit_gb - baseline
    projected = per_char * total
    info.update(calibrated=True, calibration_chars=cal_chars, baseline_gb=baseline,
                calibration_peak_gb=peak, bytes_per_char=per_char * 2**30,
                projected_extra_gb=projected, projected_peak_gb=baseline + projected,
                limit_gb=limit_gb, calibration_seconds=time.time() - t0)
    LOGGER.info("memory calibration: %.1fM chars -> +%.2f GB (%.0f bytes/char); projected "
                "peak for %.1fM chars = %.1f GB (limit %.1f GB)",
                cal_chars / 1e6, peak - baseline, per_char * 2**30, total / 1e6,
                baseline + projected, limit_gb)
    if projected <= allowed:
        return docs, info
    if allowed <= 0 or per_char <= 0:
        raise SystemExit("Memory limit is below the baseline footprint; raise --max-rss-gb "
                         "or use a machine with more RAM")
    fit_chars = max(int(allowed / per_char), CALIBRATION_CHARS)
    kept: list[str] = []
    n = 0
    for doc in docs:
        if n >= fit_chars:
            break
        kept.append(doc)
        n += len(doc)
    info.update(trimmed=True, used_chars=n)
    LOGGER.warning("corpus trimmed from %.1fM to %.1fM chars to stay under %.1f GB RAM "
                   "(this corpus has many distinct words: lower --max-chars or raise "
                   "--max-rss-gb on a larger machine to use more)", total / 1e6, n / 1e6, limit_gb)
    return kept, info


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


def heldout_stats(tok: Tokenizer, eval_docs: Sequence[str]) -> dict[str, float]:
    """Held-out compression/usage metrics, shared by the report and W&B."""
    if not eval_docs:
        return {}
    n_tok = n_bytes = n_words = 0
    used: set[int] = set()
    for doc in eval_docs:
        ids = tok.encode(doc, add_special_tokens=False).ids
        n_tok += len(ids)
        n_bytes += len(doc.encode("utf-8"))
        n_words += len(doc.split())
        used.update(ids)
    V = tok.get_vocab_size(with_added_tokens=True)
    return {
        "heldout/docs": float(len(eval_docs)),
        "heldout/mb": n_bytes / 1e6,
        "heldout/bytes_per_token": n_bytes / max(n_tok, 1),
        "heldout/tokens_per_word": n_tok / max(n_words, 1),
        "heldout/vocab_used": len(used) / max(V, 1),
    }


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
    hstats = heldout_stats(tok, eval_docs)
    if hstats:
        print(f"\nheld-out text ({int(hstats['heldout/docs'])} docs, "
              f"{hstats['heldout/mb']:.1f} MB):")
        print(f"  bytes/token      : {hstats['heldout/bytes_per_token']:.3f}")
        print(f"  tokens/word      : {hstats['heldout/tokens_per_word']:.3f}")
        print(f"  vocab used       : {hstats['heldout/vocab_used']:.1%}  "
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


class WandbLogger:
    """Optional, non-fatal Weights & Biases logging for tokenizer training.

    Standard ``logging`` always runs.  W&B is initialized only when
    ``--wandb`` is passed.  A missing package, bad token, or network error
    disables W&B with a warning so tokenizer training still completes.
    """

    def __init__(
        self, *, run_name: str | None, project: str, entity: str | None,
        token: str | None, mode: str, tags: Sequence[str] | None,
        config: dict[str, Any],
    ) -> None:
        self.run: Any | None = None
        if mode == "disabled":
            return
        try:
            import wandb
        except ImportError as exc:
            LOGGER.warning("W&B logging disabled: wandb is not installed (%s)", exc)
            return
        try:
            if token and mode != "offline":
                wandb.login(key=token, relogin=True)
            self.run = wandb.init(
                project=project,
                name=run_name or None,
                entity=entity or None,
                mode=mode,
                tags=list(tags) if tags else None,
                config=config,
            )
        except Exception as exc:
            LOGGER.warning("W&B logging disabled: %s", exc)
            self.run = None
            return
        LOGGER.info("W&B logging enabled: %s", getattr(self.run, "url", project))

    @property
    def enabled(self) -> bool:
        return self.run is not None

    def log(self, metrics: dict[str, Any]) -> None:
        if self.run is None:
            return
        try:
            self.run.log(dict(metrics))
        except Exception as exc:
            LOGGER.warning("W&B log failed (training continues): %s", exc)

    def summary(self, metrics: dict[str, Any]) -> None:
        if self.run is None:
            return
        try:
            self.run.summary.update(dict(metrics))
        except Exception as exc:
            LOGGER.warning("W&B summary failed (training continues): %s", exc)

    def finish(self) -> None:
        if self.run is None:
            return
        try:
            self.run.finish()
        except Exception as exc:
            LOGGER.warning("W&B finish failed: %s", exc)
        finally:
            self.run = None


# ---------------------------------------------------------------------------
# Optional YAML config (train subcommand)
# ---------------------------------------------------------------------------

# Config key -> (argparse destination, value kind).  Keys are the long CLI
# flag names with '-' replaced by '_'; negated flags use positive names.
TOKENIZER_CONFIG_FIELDS: dict[str, tuple[str, str]] = {
    "out": ("out", "str"),
    "vocab_size": ("vocab_size", "int"),
    "thesis_module": ("thesis_module", "str_or_none"),
    "corpus": ("corpus", "str_list_or_none"),
    "glob": ("glob", "str"),
    "max_chars": ("max_chars", "int"),
    "max_doc_chars": ("max_doc_chars", "int"),
    "max_word_chars": ("max_word_chars", "int"),
    "max_rss_gb": ("max_rss_gb", "float"),
    "chat_fraction": ("chat_fraction", "float"),
    "min_frequency": ("min_frequency", "int"),
    "reserved": ("reserved", "int"),
    "split_digits": ("no_split_digits", "not_bool"),
    "nfc": ("nfc", "bool"),
    "decontaminate": ("no_decontaminate", "not_bool"),
    "eval_every": ("eval_every", "int"),
    "eval_cap_chars": ("eval_cap_chars", "int"),
    "dims": ("dims", "int_list"),
    "seed": ("seed", "int"),
    "wandb": ("wandb", "bool"),
    "wandb_project": ("wandb_project", "str"),
    "wandb_run_name": ("wandb_run_name", "str_or_none"),
    "wandb_entity": ("wandb_entity", "str_or_none"),
    "wandb_tags": ("wandb_tags", "str_list_or_none"),
    "wandb_mode": ("wandb_mode", "choice"),
}
_WANDB_MODES = ("online", "offline", "disabled")


def _coerce_config_value(path: Path, key: str, value: Any, kind: str) -> Any:
    def fail(expected: str) -> Any:
        raise ValueError(
            f"{path}: {key!r} must be {expected}, got {type(value).__name__} ({value!r})"
        )

    if kind in {"bool", "not_bool"}:
        if not isinstance(value, bool):
            fail("a boolean")
        return value
    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            fail("an integer")
        return value
    if kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            fail("a number")
        return float(value)
    if kind == "str":
        if not isinstance(value, str) or not value:
            fail("a non-empty string")
        return value
    if kind == "str_or_none":
        if value is not None and not isinstance(value, str):
            fail("a string or null")
        return value
    if kind == "int_list":
        if (not isinstance(value, list) or not value
                or any(isinstance(x, bool) or not isinstance(x, int) for x in value)):
            fail("a non-empty list of integers")
        return list(value)
    if kind in {"str_list", "str_list_or_none"}:
        if value is None and kind == "str_list_or_none":
            return None
        if isinstance(value, str):
            return [value]
        if isinstance(value, list) and all(isinstance(x, str) for x in value):
            return list(value)
        fail("a string, a list of strings" + (" or null" if kind == "str_list_or_none" else ""))
    if kind == "choice":
        if value not in _WANDB_MODES:
            fail("one of " + ", ".join(_WANDB_MODES))
        return value
    raise AssertionError(f"unknown config kind {kind!r}")


def load_tokenizer_config(path: str | Path) -> dict[str, Any]:
    """Load an optional YAML config for ``train`` as argparse defaults.

    CLI flags parsed afterwards override these values.  Unknown keys and wrong
    types raise ``ValueError``; secrets are rejected.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Tokenizer config not found: {path}")
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("PyYAML is required for --config: pip install pyyaml") from exc
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: config must be a YAML mapping")
    defaults: dict[str, Any] = {}
    seen_dests: set[str] = set()
    for raw_key, value in raw.items():
        if not isinstance(raw_key, str):
            raise ValueError(f"{path}: keys must be strings, got {raw_key!r}")
        key = raw_key.strip().replace("-", "_")
        if key == "wandb_token":
            raise ValueError(
                f"{path}: do not store wandb_token in YAML; use WANDB_API_KEY "
                "in the environment or pass --wandb-token on the CLI"
            )
        spec = TOKENIZER_CONFIG_FIELDS.get(key)
        if spec is None:
            raise ValueError(
                f"{path}: unknown key {raw_key!r}; allowed keys: "
                + ", ".join(sorted(TOKENIZER_CONFIG_FIELDS))
            )
        dest, kind = spec
        if dest in seen_dests:
            raise ValueError(f"{path}: duplicate setting for {raw_key!r}")
        parsed = _coerce_config_value(path, key, value, kind)
        if kind == "not_bool":
            parsed = not parsed
        defaults[dest] = parsed
        seen_dests.add(dest)
    return defaults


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

    rss_limit = resolve_rss_limit(args.max_rss_gb)
    total_ram = total_ram_gb()
    LOGGER.info("memory: total RAM %.1f GB | peak limit %s | rss now %.2f GB",
                total_ram, f"{rss_limit:.1f} GB" if rss_limit > 0 else "disabled",
                current_rss_gb())
    monitor = RssMonitor().start()

    wb = None
    if args.wandb:
        # Never put the API token in the W&B config or the local meta.json.
        wb_config = {k: v for k, v in vars(args).items()
                     if k not in {"fn", "wandb_token"}}
        wb_config["sources"] = [{"name": s.name, "weight": s.weight} for s in sources]
        wb_config["memory/total_ram_gb"] = total_ram
        wb_config["memory/rss_limit_gb"] = rss_limit
        wb = WandbLogger(
            run_name=args.wandb_run_name, project=args.wandb_project,
            entity=args.wandb_entity, token=args.wandb_token,
            mode=args.wandb_mode, tags=args.wandb_tags, config=wb_config,
        )

    stats: dict[str, Any] = {}
    eval_docs: list[str] = []

    def on_progress(train_chars: int, eval_chars: int, docs_seen: int) -> None:
        if wb is not None:
            wb.log({
                "corpus/train_chars": train_chars,
                "corpus/train_megachars": train_chars / 1e6,
                "corpus/eval_chars": eval_chars,
                "corpus/docs_seen": docs_seen,
                "mem/rss_gb": monitor.sample(),
                "mem/peak_rss_gb": monitor.peak_gb,
            })

    try:
        # 1) Collect the filtered corpus in memory (cheap: ~1 byte per character).
        docs = list(sample_corpus(
            sources, args.max_chars, args.max_doc_chars, args.seed,
            scrub=(think_start, think_end), eval_every=args.eval_every,
            eval_cap_chars=args.eval_cap_chars, stats=stats, eval_docs=eval_docs,
            on_progress=on_progress, max_word_chars=args.max_word_chars,
        ))
        # Drop the dataset streams (and their buffers) before the trainer's peak.
        del sources
        gc.collect()
        LOGGER.info("collected %.1fM chars in %d docs | rss %.2f GB",
                    stats["train_chars"] / 1e6, len(docs), monitor.sample())
        if stats.get("long_runs_removed"):
            LOGGER.info("removed %d unbroken runs longer than %d chars (%.1fM chars total)",
                        stats["long_runs_removed"], args.max_word_chars,
                        stats["long_run_chars_removed"] / 1e6)

        def train_fn(it: Iterator[str]) -> Tokenizer:
            return train_tokenizer(
                it, args.vocab_size, think_start, think_end, args.reserved,
                split_digits=not args.no_split_digits, nfc=args.nfc,
                min_frequency=args.min_frequency,
            )

        # 2) Measure memory per character on a slice; trim the corpus if needed.
        docs, mem_info = fit_corpus_to_memory(docs, rss_limit, monitor, train_fn)
        gc.collect()
        stats["memory_fit"] = mem_info
        stats["train_chars"] = mem_info["used_chars"]

        # 3) Final training run.
        monitor.reset_peak()
        t0 = time.time()
        tok = train_fn(iter(docs))
        elapsed = time.time() - t0
        monitor.sample()
        final_peak = monitor.peak_gb
        del docs
        LOGGER.info("trained in %.0fs on %.1fM chars | peak rss %.2f GB",
                    elapsed, stats["train_chars"] / 1e6, final_peak)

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
            "max_word_chars": args.max_word_chars,
            "tokenizer_sha256": sha256_file(out),
            "thesis_module_sha256": sha256_file(Path(args.thesis_module)) if args.thesis_module else None,
            "corpus": stats, "verify_failures": failures,
            "memory": {
                "total_ram_gb": total_ram, "rss_limit_gb": rss_limit,
                "final_train_peak_rss_gb": final_peak, **mem_info,
            },
            "tokenizers_version": __import__("tokenizers").__version__,
        }
        Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                                 encoding="utf-8")
        report(tok, eval_docs, args.dims, think_start, think_end)

        if wb is not None:
            final: dict[str, Any] = {
                "tokenizer/vocab_size": meta["vocab_size"],
                "tokenizer/vocab_multiple_of_64": float(meta["vocab_size"] % 64 == 0),
                "tokenizer/train_chars": stats.get("train_chars", 0),
                "tokenizer/train_seconds": elapsed,
                "tokenizer/sha256": meta["tokenizer_sha256"],
                "verify/failures": len(failures),
                "verify/passed": float(not failures),
                "mem/peak_rss_gb": final_peak,
                "mem/corpus_trimmed": float(mem_info["trimmed"]),
                "mem/bytes_per_char": mem_info.get("bytes_per_char", 0.0),
                "corpus/long_runs_removed": stats.get("long_runs_removed", 0),
                **heldout_stats(tok, eval_docs),
            }
            for d in args.dims:
                final[f"embedding_params/d{d}"] = meta["vocab_size"] * d
            for name, n_chars in stats.get("chars_by_source", {}).items():
                final[f"corpus/chars/{name}"] = n_chars
                final[f"corpus/docs/{name}"] = stats.get("docs_by_source", {}).get(name, 0)
            wb.log(final)
            wb.summary(final)

        if failures:
            print("\nVERIFICATION FAILED:")
            for f in failures:
                print("  -", f)
            return 1
        print(f"\nOK. Wrote {out} (sha256 {meta['tokenizer_sha256'][:16]}...) and {out}.meta.json")
        return 0
    finally:
        monitor.close()
        if wb is not None:
            wb.finish()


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


def build_parser(train_defaults: dict[str, Any] | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train and verify a tokenizer")
    t.add_argument("--config", default=None,
                   help="optional YAML tokenizer config (see configs/tokenizer.yaml); "
                        "explicit CLI flags override values from the file")
    t.add_argument("--out", default="modern_reasoning_tokenizer.json")
    t.add_argument("--vocab-size", type=int, default=16384)
    t.add_argument("--thesis-module", default=None,
                   help="path to the thesis .py (real mixture + exact special-token strings)")
    t.add_argument("--corpus", nargs="+", default=None, help="local files/dirs instead of the mixture")
    t.add_argument("--glob", default="*", help="file pattern inside --corpus directories")
    t.add_argument("--max-chars", type=int, default=100_000_000)
    t.add_argument("--max-doc-chars", type=int, default=20_000)
    t.add_argument("--max-word-chars", type=int, default=100,
                   help="drop unbroken non-space runs longer than this (base64, hashes, "
                        "separator lines); they bloat the trainer's word table. 0 = keep all")
    t.add_argument("--max-rss-gb", type=float, default=0.0,
                   help="peak-RAM budget in GiB: the corpus is trimmed if a calibration "
                        "run projects a higher peak. 0 = auto (60%% of total/cgroup RAM), "
                        "negative = disabled")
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
    t.add_argument("--wandb", action="store_true",
                   help="also log corpus/tokenizer metrics to Weights & Biases "
                        "(standard logging always runs)")
    t.add_argument("--wandb-project", default="looped-lm-tokenizer")
    t.add_argument("--wandb-run-name", default=None,
                   help="W&B run name (default: auto-generated)")
    t.add_argument("--wandb-token", default=None,
                   help="W&B API key; prefer WANDB_API_KEY in the environment, "
                        "since CLI values can leak through shell history")
    t.add_argument("--wandb-entity", default=None)
    t.add_argument("--wandb-tags", nargs="*", default=None)
    t.add_argument("--wandb-mode", choices=["online", "offline", "disabled"],
                   default="online",
                   help="'disabled' skips W&B entirely")
    t.set_defaults(fn=cmd_train)
    if train_defaults:
        # Config values are applied as parser defaults so explicitly passed
        # CLI flags still win.
        t.set_defaults(**train_defaults)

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
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    train_defaults: dict[str, Any] | None = None
    if raw_argv and raw_argv[0] == "train":
        # Pre-parse only --config so the full parser can receive YAML values
        # as defaults; explicit CLI flags then override them normally.
        pre = argparse.ArgumentParser(add_help=False)
        pre.add_argument("--config", default=None)
        pre_args, _ = pre.parse_known_args(raw_argv[1:])
        if pre_args.config:
            try:
                train_defaults = load_tokenizer_config(pre_args.config)
            except (OSError, ValueError, RuntimeError) as exc:
                raise SystemExit(f"tokenizer config error: {exc}") from None
    args = build_parser(train_defaults=train_defaults).parse_args(raw_argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())