#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train the byte-level BPE tokenizer for the looped-depth language models,
memory-safely (built for Colab-class machines).

Why a custom tokenizer
----------------------
For a small model the vocabulary is a *parameter* budget decision.  With tied
embeddings the embedding matrix costs ``V * d_model`` parameters and the LM head
``V * d_model`` FLOPs per token per supervised depth.  At d_model=512 and 8
unique blocks (~22.6M block parameters):

    V = 16,384  ->   8.4M embedding parameters
    V = 32,768  ->  16.8M
    V = 50,257  ->  25.7M   (GPT-2: more than all the transformer blocks)
    V = 151,669 ->  77.7M   (Qwen3)

Tokenizer design (unchanged from v1; each choice maps to the thesis code)
-------------------------------------------------------------------------
* Byte-level BPE, full 256-byte alphabet: no <unk>, ``decode(encode(x)) == x``.
* Digits split individually (Singh & Strouse, 2024) for aligned number tokens.
* ``<|endoftext|>`` is id 0 and the only true special token.
* Think delimiters are *non-special* added tokens: atomic in encode(), and they
  SURVIVE ``decode(..., skip_special_tokens=True)``.
* Exactly ``--vocab-size`` tokens (default 16,384): no wasted embedding rows.
* Corpus = the thesis mixture (train split, validation holdout excluded,
  benchmark n-gram decontamination), plus rendered chat transcripts.

Where the RAM went, and what v2 does about it
---------------------------------------------
The Rust BPE trainer's memory is not used while text is collected; it peaks in
the merge phase and scales with the number of DISTINCT pre-tokenized words
(roughly 25-60 bytes per character of distinct-word text).  v1 stacked that
peak on top of everything else living in one process: the thesis module's heavy
imports (torch, transformers, wandb), ~15 concurrently open HF streams, the whole
corpus as a Python list, and the heap left over from a calibration training run
(glibc does not return freed Rust allocations to the OS).

v2 runs three isolated stages, communicating through files in ``--work-dir``:

  1. ``_collect`` worker  imports the thesis module, streams ONE source at a time
                          (never ~15 open streams), cleans each document and
                          appends it to an on-disk corpus.  Exits => all of its
                          memory (torch, HF buffers, decontamination blocklist)
                          returns to the OS.
  2. ``_fit`` workers     (calibration + final) read the corpus from disk through
                          a generator: no Python copy of the corpus, no datasets,
                          no torch.  Each is a fresh process, so measurements are
                          clean and nothing is retained between runs.
  3. orchestrator         (this process, ~100 MB) supervises children, kills any
                          child whose RSS crosses the limit (the session survives),
                          retries with a smaller corpus, then verifies and reports.

Other savings / fixes:
* Sources are collected to exact CHARACTER quotas (v1 sampled sources by document
  count, so long-document sources silently dominated the mix).  A source that
  fails or runs dry hands its shortfall to the next one.
* Cleaning removes what only inflates the word table: unbroken runs longer than
  ``--max-word-chars`` (default 64), high-entropy documents (base64/hex/hashes,
  detected with a zlib ratio; ``--max-compress-ratio``), and exact duplicates.
* Calibration fits peak-RSS = a * chars^b on two slices (b in [0.5, 1], Heaps-law
  growth) instead of assuming linear growth, so the corpus is trimmed far less.
* Corpus and per-source stats are reused across runs (``--work-dir``), so tuning
  memory settings does not re-download anything.
* ``MALLOC_ARENA_MAX=2`` for the trainer curbs glibc arena fragmentation.

Usage
-----
    python train_tokenizer.py train --config configs/tokenizer.yaml
    python train_tokenizer.py train --thesis-module thesis_recursive_16_pretrain_v2.py \
        --out modern_reasoning_tokenizer.json --vocab-size 16384 --max-chars 100000000
    python train_tokenizer.py train --corpus ./my_texts --out tok.json    # local text
    python train_tokenizer.py inspect --tokenizer modern_reasoning_tokenizer.json

In Colab run it as ``!python train_tokenizer.py train ...`` (child output is
forwarded either way).  Prefer WANDB_API_KEY in the environment over
--wandb-token; tokens are rejected in YAML.  All train flags can live in YAML
(keys = long flag names with '-' -> '_'; negated flags are positive, e.g.
``dedup: true`` for ``--no-dedup``).  See configs/tokenizer.yaml.

Dependencies: ``pip install tokenizers pyyaml psutil`` (+ ``datasets`` and the
thesis module's dependencies for the real run; they are only imported by the
collect worker).

References: Sennrich et al. (2016) BPE; Wang et al. (2020) byte-level BPE;
Singh & Strouse (2024) Tokenization counts; Tao et al. (2024) Scaling Laws with
Vocabulary.
"""

from __future__ import annotations

import argparse
import bisect
import gc
import hashlib
import importlib.util
import inspect
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zlib
from array import array
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Sequence

from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers
from tokenizers import pre_tokenizers, processors, trainers

LOGGER = logging.getLogger("train-tokenizer")

try:
    SCRIPT_PATH: Path | None = Path(__file__).resolve()
except NameError:  # exec()'d inside a notebook cell
    SCRIPT_PATH = None

EOS_TOKEN = "<|endoftext|>"
# Overridden by the thesis module's THINK_START / THINK_END when one is supplied
# (the collect worker records them in the corpus manifest, so they cannot drift).
DEFAULT_THINK_START = "<think>"
DEFAULT_THINK_END = "<｜end▁of▁thinking｜>"

FORMAT_VERSION = 3            # bump when corpus layout or cleaning semantics change
DOC_SEP = b"\x00"             # document delimiter in corpus files (stripped from text)
AUTO_RSS_FRACTION = 0.70      # of total/cgroup RAM, for ONE worker process
MIN_AVAILABLE_GB = 0.75       # kill a worker if the machine has less than this free
LINGER_GRACE_S = 15          # a worker that wrote its result but won't exit is killed after this
RSS_SAFETY = 1.15             # multiplicative margin on projected memory
EXPONENT_PAD = 0.08           # added to the fitted exponent b: two small slices give a noisy b, and a
                              # too-small b under-predicts exactly where it matters (far extrapolation)
ENTROPY_CHECK_MIN_BYTES = 1000  # shorter documents compress too poorly to judge


# ---------------------------------------------------------------------------
# Memory utilities
# ---------------------------------------------------------------------------


def current_rss_gb(pid: int | None = None) -> float:
    """Resident set size of a process (default: this one) in GiB; NaN if unknown."""
    try:
        import psutil

        return psutil.Process(pid or os.getpid()).memory_info().rss / 2**30
    except Exception:
        pass
    try:
        with open(f"/proc/{pid or 'self'}/statm", encoding="utf-8") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
    except Exception:
        return float("nan")


def peak_rss_gb() -> float:
    """Exact peak RSS of this process (kernel high-water mark), GiB; NaN if unknown."""
    try:
        import resource

        kb_or_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return kb_or_bytes / (2**30 if sys.platform == "darwin" else 2**20)
    except Exception:
        return float("nan")


def available_ram_gb() -> float | None:
    try:
        import psutil

        return psutil.virtual_memory().available / 2**30
    except Exception:
        return None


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


def resolve_rss_limit(max_rss_gb: float) -> float:
    """CLI/YAML value -> absolute per-worker limit in GiB (0 = disabled)."""
    if max_rss_gb < 0:
        return 0.0
    if max_rss_gb > 0:
        return float(max_rss_gb)
    total = total_ram_gb()
    return AUTO_RSS_FRACTION * total if total == total else 0.0


def release_memory() -> None:
    """Collect garbage and hand freed heap pages back to the OS (glibc only)."""
    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Worker processes: isolation + memory watchdog
# ---------------------------------------------------------------------------


class MemoryLimitExceeded(RuntimeError):
    def __init__(self, stage: str, rss_gb: float, limit_gb: float, low_available: bool) -> None:
        why = ("machine free memory fell below %.2f GB" % MIN_AVAILABLE_GB if low_available
               else "RSS exceeded the %.1f GB limit" % limit_gb)
        super().__init__(f"{stage} worker stopped ({why}; RSS was {rss_gb:.2f} GB)")
        self.stage, self.rss_gb, self.limit_gb = stage, rss_gb, limit_gb


def _pump(stream: Any, sink: Any) -> None:
    for line in iter(stream.readline, ""):
        sink.write(line)
        sink.flush()


def run_worker(
    stage: str, job: dict[str, Any], work_dir: Path, *, rss_limit_gb: float,
    env: dict[str, str] | None = None, on_tick: Callable[[float], None] | None = None,
    poll: float = 0.25,
) -> dict[str, Any]:
    """Run ``<this script> <stage> --job <json>`` as a fresh process.

    The child's output is forwarded live.  Its RSS is sampled every ``poll``
    seconds; if it crosses ``rss_limit_gb`` (or the machine runs out of free
    RAM) it is killed and ``MemoryLimitExceeded`` is raised, so the notebook
    kernel and the orchestrator survive.  Returns the child's result JSON.
    """
    if SCRIPT_PATH is None:
        raise RuntimeError("Save this script to a file and run it with `python`/`!python`; "
                           "workers are launched as separate processes.")
    work_dir.mkdir(parents=True, exist_ok=True)
    job_path, result_path = work_dir / f"{stage}.job.json", work_dir / f"{stage}.result.json"
    result_path.unlink(missing_ok=True)
    job_path.write_text(json.dumps(dict(job, result_path=str(result_path))), encoding="utf-8")
    child_env = {**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})}
    proc = subprocess.Popen(
        [sys.executable, str(SCRIPT_PATH), stage, "--job", str(job_path)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        encoding="utf-8", errors="replace", env=child_env,
    )
    pump = threading.Thread(target=_pump, args=(proc.stdout, sys.stdout), daemon=True)
    pump.start()
    peak, tripped, low_avail, done_at = 0.0, None, False, None
    try:
        while proc.poll() is None:
            time.sleep(poll)
            if result_path.exists():  # written atomically => the work is complete
                done_at = done_at or time.time()
                if time.time() - done_at > LINGER_GRACE_S:
                    LOGGER.warning("%s worker finished but did not exit within %ds (lingering library "
                                   "threads); terminating it", stage, LINGER_GRACE_S)
                    proc.kill()
                    break
            rss = current_rss_gb(proc.pid)
            if rss == rss:
                peak = max(peak, rss)
                if rss_limit_gb > 0 and rss > rss_limit_gb:
                    tripped = rss
            avail = available_ram_gb()
            if tripped is None and avail is not None and avail < MIN_AVAILABLE_GB:
                tripped, low_avail = (rss if rss == rss else 0.0), True
            if tripped is not None:
                proc.kill()
                break
            if on_tick is not None:
                on_tick(rss)
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    proc.wait()
    pump.join(timeout=5)
    if tripped is not None:
        raise MemoryLimitExceeded(stage, tripped, rss_limit_gb, low_avail)
    if proc.returncode != 0 and not (done_at is not None and result_path.exists()):
        hint = " (killed by the OS: out of memory?)" if proc.returncode in (-9, 137) else ""
        raise RuntimeError(f"{stage} worker failed with exit code {proc.returncode}{hint}")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["parent_peak_rss_gb"] = peak
    return result


# ---------------------------------------------------------------------------
# On-disk corpus
# ---------------------------------------------------------------------------


def iter_docs_file(path: Path, block: int = 1 << 22) -> Iterator[str]:
    """Yield documents from a ``\\0``-separated UTF-8 file without loading it.

    NUL never occurs inside a UTF-8 multi-byte sequence, so splitting raw bytes
    at the delimiter is always safe."""
    buf = b""
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(block)
            if not chunk:
                break
            buf += chunk
            *docs, buf = buf.split(DOC_SEP)
            for d in docs:
                if d:
                    yield d.decode("utf-8")
    if buf:
        yield buf.decode("utf-8")


def iter_corpus(corpus_dir: Path, manifest: dict[str, Any], budget_chars: int | None) -> Iterator[str]:
    """Stream the corpus from disk.  With a budget, take the FIRST fraction of every
    source part, so any budget is a stratified (representative) subset."""
    total = max(int(manifest["total_chars"]), 1)
    frac = 1.0 if budget_chars is None or budget_chars >= total else budget_chars / total
    for part in manifest["parts"]:
        limit, read = part["chars"] * frac, 0
        if limit <= 0:
            continue
        for doc in iter_docs_file(corpus_dir / part["file"]):
            yield doc
            read += len(doc)
            if read >= limit:
                break


def load_manifest(corpus_dir: Path) -> dict[str, Any] | None:
    path = corpus_dir / "manifest.json"
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if m.get("format") != FORMAT_VERSION:
        return None
    for part in m.get("parts", []):
        if part.get("file") and not (corpus_dir / part["file"]).exists():
            return None
    return m


def compute_corpus_key(args: argparse.Namespace) -> str:
    """Hash of everything that determines the corpus content (for safe reuse)."""
    parts: dict[str, Any] = {
        "format": FORMAT_VERSION, "max_chars": args.max_chars, "max_doc_chars": args.max_doc_chars,
        "max_word_chars": args.max_word_chars, "max_compress_ratio": args.max_compress_ratio,
        "dedup": not args.no_dedup, "chat_fraction": args.chat_fraction,
        "eval_every": args.eval_every, "eval_cap_chars": args.eval_cap_chars,
        "decontaminate": not args.no_decontaminate, "seed": args.seed,
        "skip_sources": sorted(args.skip_sources or []),
    }
    if args.corpus:
        files: list[Path] = []
        for p in map(Path, args.corpus):
            files.extend(sorted(p.rglob(args.glob)) if p.is_dir() else [p])
        parts["local"] = [(str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in files if f.is_file()]
    else:
        parts["thesis_sha256"] = sha256_file(Path(args.thesis_module))
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Corpus sources and document cleaning (collect worker)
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
    prefix = {"system": template.system_prefix, "user": template.user_prefix,
              "assistant": template.assistant_prefix}
    parts = [prefix[m["role"]] + str(m["content"]) for m in messages
             if m.get("role") in prefix and str(m.get("content", "")).strip()]
    return template.turn_sep.join(parts)


def thesis_sources(thesis: Any, args: Any) -> list[Source]:
    """Thesis pretraining + SFT mixtures, train split, holdout excluded."""
    blocklist = None
    data_cfg = thesis.DataConfig()
    if not args.no_decontaminate and hasattr(thesis, "build_benchmark_ngram_blocklist"):
        LOGGER.info("building decontamination blocklist (rss %.2f GB)", current_rss_gb())
        blocklist = CompactBlocklist(thesis.build_benchmark_ngram_blocklist(
            data_cfg.decontaminate_benchmarks, data_cfg.decontaminate_ngram))
        release_memory()  # the thesis' frozenset of Python ints is garbage now
        LOGGER.info("blocklist: %d n-gram hashes held in %.0f MB | rss %.2f GB",
                    len(blocklist), len(blocklist) * 8 / 1e6, current_rss_gb())
        # Only the first max_doc_chars of each document are ever kept, so only scan that prefix:
        # this bounds CPU and the transient word list the thesis scan builds for giant documents.
        original, limit = thesis._is_contaminated, args.max_doc_chars

        def bounded(item: Any, n: int, block: Any) -> bool:
            if isinstance(item, str) and len(item) > limit:
                item = item[:limit]
            return original(item, n, block)

        thesis._is_contaminated = bounded
    permille = data_cfg.holdout_permille
    params = inspect.signature(thesis._filtered_source).parameters

    def opener(spec: Any, chat: bool) -> Callable[[], Iterator[str]]:
        def make() -> Iterator[str]:
            kwargs: dict[str, Any] = dict(
                spec=spec, split="train", revision=None, shard_id=0, num_shards=1,
                seed=args.seed, holdout=False, holdout_permille=permille)
            if "decontam_blocklist" in params:
                kwargs["decontam_blocklist"] = blocklist
                kwargs["decontam_ngram"] = data_cfg.decontaminate_ngram
            for item in thesis._filtered_source(**kwargs):
                text = _render_chat(thesis, item) if chat else str(item)
                if text.strip():
                    yield text
        return make

    cf = args.chat_fraction
    sources = [Source(f"pretrain/{s.name}", s.weight * (1 - cf), opener(s, False))
               for s in thesis.PRETRAIN_SPECS]
    sources += [Source(f"chat/{s.name}", s.weight * cf, opener(s, True)) for s in thesis.SFT_SPECS]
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


class CompactBlocklist:
    """Membership test over 64-bit n-gram hashes stored as a sorted uint64 array
    (8 bytes/entry) instead of a frozenset of Python ints (~75 bytes/entry)."""

    def __init__(self, hashes: Any) -> None:
        self._a = array("Q", sorted(hashes))

    def __len__(self) -> int:
        return len(self._a)

    def __contains__(self, x: int) -> bool:
        i = bisect.bisect_left(self._a, x)
        return i < len(self._a) and self._a[i] == x


class DocCleaner:
    """Per-document cleaning that shrinks the BPE word table without hurting merges.

    * scrub the think-marker strings (the trainer does not extract added tokens
      from raw text and would learn merges over the literal characters);
    * truncate to ``max_doc_chars``;
    * replace unbroken non-space runs longer than ``max_word_chars`` (base64,
      hashes, separator lines): each is a never-repeating word;
    * drop high-entropy documents: zlib(level 1) ratio above ``max_compress_ratio``
      (prose ~0.45-0.6, code ~0.3, base64 ~0.76);
    * drop exact duplicates (64-bit content hash).
    Returns ``(utf-8 bytes, n_chars)`` or None.  Lone surrogates are replaced so
    the Rust trainer never sees invalid UTF-8.
    """

    def __init__(self, scrub: Sequence[str], max_doc_chars: int, max_word_chars: int,
                 max_compress_ratio: float, dedup: bool) -> None:
        self.scrub, self.max_doc_chars = tuple(scrub), max_doc_chars
        self.max_ratio, self.dedup = max_compress_ratio, dedup
        self.long_run = re.compile(r"\S{%d,}" % (max_word_chars + 1)) if max_word_chars > 0 else None
        self.seen: set[int] = set()
        self.counts = {"docs_in": 0, "kept": 0, "empty": 0, "high_entropy": 0, "duplicate": 0,
                       "long_runs_removed": 0, "long_run_chars_removed": 0}

    def __call__(self, text: str) -> tuple[bytes, int] | None:
        c = self.counts
        c["docs_in"] += 1
        for marker in self.scrub:
            text = text.replace(marker, "\n")
        text = text.replace("\x00", "")
        if len(text) > self.max_doc_chars:
            text = text[: self.max_doc_chars]
        if self.long_run is not None:
            before = len(text)
            text, n = self.long_run.subn(" ", text)
            if n:
                c["long_runs_removed"] += n
                c["long_run_chars_removed"] += before - len(text)
        if not text.strip():
            c["empty"] += 1
            return None
        raw = text.encode("utf-8", "replace")
        if self.max_ratio > 0 and len(raw) >= ENTROPY_CHECK_MIN_BYTES:
            if len(zlib.compress(raw, 1)) > self.max_ratio * len(raw):
                c["high_entropy"] += 1
                return None
        if self.dedup:
            h = int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "big")
            if h in self.seen:
                c["duplicate"] += 1
                return None
            self.seen.add(h)
        c["kept"] += 1
        return raw, len(text)


def _write_json_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def run_collect(job: dict[str, Any]) -> None:
    """Collect worker: one source at a time -> ``corpus_dir/part-*.txt`` (+ eval-*.txt, manifest).

    Quotas are exact character budgets proportional to source weight.  Sources run in
    ascending-weight order, so the big streaming sources come last and absorb the shortfall
    of any source that fails, runs dry or is skipped.  Every ``eval_every``-th cleaned document
    of each source is held out for the report.  With ``resume`` the sources already completed
    by an earlier (killed) attempt are reused, and the orchestrator adds the source that was
    being read when the watchdog fired to ``skip_sources``.
    """
    a = SimpleNamespace(**job["args"])
    corpus_dir = Path(job["corpus_dir"])
    corpus_dir.mkdir(parents=True, exist_ok=True)
    progress_path = Path(job["progress_path"])
    resume, skip = bool(job.get("resume")), set(a.skip_sources or [])
    LOGGER.info("collect worker started | rss %.2f GB", current_rss_gb())
    thesis = load_thesis_module(a.thesis_module) if a.thesis_module else None
    LOGGER.info("thesis module imported | rss %.2f GB", current_rss_gb())
    think_start = getattr(thesis, "THINK_START", DEFAULT_THINK_START)
    think_end = getattr(thesis, "THINK_END", DEFAULT_THINK_END)
    sources = directory_sources(a.corpus, a.glob) if a.corpus else thesis_sources(thesis, a)
    unknown = skip - {s.name for s in sources}
    if unknown:
        LOGGER.warning("--skip-sources names no known source: %s", sorted(unknown))
    sources = sorted((s for s in sources if s.weight > 0), key=lambda s: s.weight)
    if not sources:
        raise RuntimeError("no corpus source has positive weight")
    total_w = sum(s.weight for s in sources)
    cleaner = DocCleaner((think_start, think_end), a.max_doc_chars, a.max_word_chars,
                         a.max_compress_ratio, not a.no_dedup)  # (dedup state is not shared with reused parts)
    parts: list[dict[str, Any]] = []
    carry, last_prog = 0, 0.0

    def progress(idx: int, name: str, got: int) -> None:
        _write_json_atomic(progress_path, {
            "train_chars": sum(p["chars"] for p in parts) + got, "source": name,
            "source_idx": idx, "n_sources": len(sources), "rss_gb": current_rss_gb()})

    for idx, src in enumerate(sources):
        quota = int(a.max_chars * src.weight / total_w) + carry
        eval_quota = int(a.eval_cap_chars * src.weight / total_w)
        part_file, eval_file = f"part-{idx:03d}.txt", f"eval-{idx:03d}.txt"
        meta_path = corpus_dir / f"part-{idx:03d}.json"
        if src.name in skip:
            LOGGER.warning("source %s is skipped; its %.1fM chars go to the next source", src.name, quota / 1e6)
            parts.append({"name": src.name, "file": None, "chars": 0, "docs": 0, "quota": quota, "short": True,
                          "error": "skipped", "seconds": 0.0, "eval_file": None, "eval_chars": 0, "eval_docs": 0})
            carry = quota
            continue
        prior = _read_json(meta_path) if resume else {}
        if (prior.get("name") == src.name and prior.get("quota") == quota and prior.get("file")
                and (corpus_dir / prior["file"]).exists()):
            LOGGER.info("source %s already collected (%.1fM chars); reusing", src.name, prior["chars"] / 1e6)
            parts.append(prior)
            carry = max(quota - prior["chars"], 0)
            continue
        got = docs = seen = src_eval = eval_docs = 0
        error, t0 = None, time.time()
        LOGGER.info("source %d/%d %-28s quota %.1fM chars | rss %.2f GB", idx + 1, len(sources),
                    src.name, quota / 1e6, current_rss_gb())
        progress(idx, src.name, 0)  # lets the orchestrator name the culprit if this source gets us killed
        it = src.make()
        with open(corpus_dir / part_file, "wb") as fh, open(corpus_dir / eval_file, "wb") as eval_fh:
            try:
                for text in it:
                    cleaned = cleaner(str(text))
                    if cleaned is None:
                        continue
                    raw, n = cleaned
                    seen += 1
                    if a.eval_every and seen % a.eval_every == 0 and src_eval < eval_quota:
                        eval_fh.write(raw + DOC_SEP)
                        src_eval += n
                        eval_docs += 1
                        continue
                    fh.write(raw + DOC_SEP)
                    got += n
                    docs += 1
                    if time.time() - last_prog > 10:
                        progress(idx, src.name, got)
                        LOGGER.info("  %s: %.1fM/%.1fM chars | rss %.2f GB", src.name, got / 1e6, quota / 1e6,
                                    current_rss_gb())
                        last_prog = time.time()
                    if got >= quota:
                        break
            except Exception as exc:  # a dead source must not waste a long run
                error = f"{type(exc).__name__}: {exc}"
                LOGGER.error("source %s failed after %.1fM chars: %s", src.name, got / 1e6, error)
            finally:
                close = getattr(it, "close", None)
                if close is not None:
                    close()
                del it
        carry = max(quota - got, 0)
        if carry:
            LOGGER.warning("source %s short by %.1fM chars (%s); handing shortfall to the next source",
                           src.name, carry / 1e6, error or "exhausted")
        part = {"name": src.name, "file": part_file, "chars": got, "docs": docs, "quota": quota,
                "short": carry > 0, "error": error, "seconds": round(time.time() - t0, 1),
                "eval_file": eval_file, "eval_chars": src_eval, "eval_docs": eval_docs}
        parts.append(part)
        _write_json_atomic(meta_path, part)
        release_memory()
        LOGGER.info("source %s done | rss %.2f GB", src.name, current_rss_gb())
    if carry:
        LOGGER.warning("final shortfall of %.1fM chars could not be redistributed", carry / 1e6)
    total_chars = sum(p["chars"] for p in parts)
    manifest = {
        "format": FORMAT_VERSION, "key": job["key"], "think_start": think_start, "think_end": think_end,
        "parts": parts, "total_chars": total_chars, "total_docs": sum(p["docs"] for p in parts),
        "eval_files": [p["eval_file"] for p in parts if p.get("eval_file")],
        "eval_chars": sum(p["eval_chars"] for p in parts), "eval_docs": sum(p["eval_docs"] for p in parts),
        "skipped": sorted(skip), "requested_chars": a.max_chars, "cleaning": cleaner.counts,
    }
    _write_json_atomic(corpus_dir / "manifest.json", manifest)
    _write_json_atomic(Path(job["result_path"]), {"total_chars": total_chars, "peak_rss_gb": peak_rss_gb()})
    LOGGER.info("collected %.1fM chars in %d docs (+%.1fM eval chars) | cleaning %s | peak rss %.2f GB",
                total_chars / 1e6, manifest["total_docs"], manifest["eval_chars"] / 1e6, cleaner.counts, peak_rss_gb())


# ---------------------------------------------------------------------------
# Tokenizer construction (fit worker)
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
    max_token_length: int = 0,
) -> Tokenizer:
    bpe_size = vocab_size - (2 + reserved)  # think markers + reserved slots are added afterwards
    if bpe_size <= 256 + 1:
        raise ValueError("vocab_size is too small for a byte-level alphabet")
    tok = build_tokenizer(split_digits, nfc)
    kwargs: dict[str, Any] = dict(
        vocab_size=bpe_size, min_frequency=min_frequency,
        special_tokens=[EOS_TOKEN],  # id 0
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    if max_token_length > 0:
        kwargs["max_token_length"] = max_token_length
    try:
        trainer = trainers.BpeTrainer(**kwargs)
    except TypeError:
        LOGGER.warning("installed `tokenizers` has no max_token_length; ignoring it")
        kwargs.pop("max_token_length", None)
        trainer = trainers.BpeTrainer(**kwargs)
    tok.train_from_iterator(corpus, trainer=trainer)
    # Non-special added tokens: atomic in encode(), kept by decode().
    tok.add_tokens([AddedToken(think_start, special=False, normalized=False),
                    AddedToken(think_end, special=False, normalized=False)])
    if reserved:
        tok.add_special_tokens([AddedToken(f"<|reserved_{i}|>", special=True, normalized=False)
                                for i in range(reserved)])
    return tok


def run_fit(job: dict[str, Any]) -> None:
    """Fit worker: train on a (stratified prefix of the) on-disk corpus and save.

    A fresh process per run => the measured peak is this run's alone, and all
    trainer memory goes back to the OS on exit.  No datasets/torch are imported."""
    a = SimpleNamespace(**job["args"])
    release_memory()
    baseline = current_rss_gb()
    corpus_dir = Path(job["corpus_dir"])
    manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    seen = {"chars": 0, "docs": 0}

    def stream() -> Iterator[str]:
        for doc in iter_corpus(corpus_dir, manifest, job.get("budget_chars")):
            seen["chars"] += len(doc)
            seen["docs"] += 1
            yield doc

    t0 = time.time()
    tok = train_tokenizer(
        stream(), a.vocab_size, manifest["think_start"], manifest["think_end"], a.reserved,
        split_digits=not a.no_split_digits, nfc=a.nfc, min_frequency=a.min_frequency,
        max_token_length=a.max_token_length)
    elapsed = time.time() - t0
    out = Path(job["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tok.save(str(tmp))
    os.replace(tmp, out)
    _write_json_atomic(Path(job["result_path"]), {
        "chars": seen["chars"], "docs": seen["docs"], "seconds": elapsed,
        "baseline_gb": baseline, "peak_rss_gb": peak_rss_gb()})
    LOGGER.info("fit: %.1fM chars, %d docs in %.0fs | baseline %.2f GB, peak %.2f GB",
                seen["chars"] / 1e6, seen["docs"], elapsed, baseline, peak_rss_gb())


# ---------------------------------------------------------------------------
# Memory planning (pure functions)
# ---------------------------------------------------------------------------


def fit_memory_model(points: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """Fit extra_rss_gb = a * chars**b from the two largest (chars, extra_gb) points.

    Distinct words (hence trainer memory) grow sub-linearly in corpus size
    (Heaps' law), so b < 1 is expected; b is clamped to [0.5, 1] and falls back
    to the conservative linear b = 1 when the measurement is too small/noisy."""
    (n1, m1), (n2, m2) = points[-2], points[-1]
    if m2 <= 0:
        raise ValueError("calibration measured no memory growth")
    b = 1.0
    if n2 > n1 > 0 and m1 > 0.02 and m2 > m1:
        b = min(max(math.log(m2 / m1) / math.log(n2 / n1), 0.5), 1.0)
    return m2 / n2 ** b, b


def max_chars_within(a: float, b: float, allowed_gb: float) -> int:
    """Largest corpus (chars) whose projected extra RSS stays within ``allowed_gb``."""
    if allowed_gb <= 0:
        return 0
    return int((allowed_gb / a) ** (1.0 / b))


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
        if tok.decode(ids, skip_special_tokens=True) != marker:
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
    sample = (f"{think_start}\nNatalia sold 48/2 = 24 clips in May. 48 + 24 = 72.\n{think_end}\n"
              "The final answer is \\boxed{72}")
    print("\nsample tokenization:")
    print("  " + " | ".join(tok.encode(sample, add_special_tokens=False).tokens))
    hstats = heldout_stats(tok, eval_docs)
    if hstats:
        print(f"\nheld-out text ({int(hstats['heldout/docs'])} docs, {hstats['heldout/mb']:.1f} MB):")
        print(f"  bytes/token      : {hstats['heldout/bytes_per_token']:.3f}")
        print(f"  tokens/word      : {hstats['heldout/tokens_per_word']:.3f}")
        print(f"  vocab used       : {hstats['heldout/vocab_used']:.1%}  "
              "(low => vocab larger than the data supports)")
    longest = sorted(tok.get_vocab(), key=len, reverse=True)[:12]
    print("\nlongest vocabulary entries (sanity check for junk merges):")
    print("  " + " | ".join(repr(t) for t in longest))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class WandbLogger:
    """Optional, non-fatal Weights & Biases logging (orchestrator process only).

    Standard ``logging`` always runs.  A missing package, bad token or network
    error disables W&B with a warning so tokenizer training still completes."""

    def __init__(self, *, run_name: str | None, project: str, entity: str | None,
                 token: str | None, mode: str, tags: Sequence[str] | None,
                 config: dict[str, Any], run_id: str | None = None,
                 resume: str | None = None, group: str | None = None) -> None:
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
            init_kwargs: dict[str, Any] = {
                "project": project, "name": run_name or None, "entity": entity or None,
                "mode": mode, "tags": list(tags) if tags else None, "config": config,
            }
            if run_id:
                init_kwargs["id"] = run_id
            if resume:
                init_kwargs["resume"] = resume
            if group:
                init_kwargs["group"] = group
            self.run = wandb.init(**init_kwargs)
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

# Config key -> (argparse destination, value kind).  Keys are the long CLI flag
# names with '-' replaced by '_'; negated flags use positive names.
TOKENIZER_CONFIG_FIELDS: dict[str, tuple[str, str]] = {
    "out": ("out", "str"),
    "vocab_size": ("vocab_size", "int"),
    "thesis_module": ("thesis_module", "str_or_none"),
    "corpus": ("corpus", "str_list_or_none"),
    "glob": ("glob", "str"),
    "skip_sources": ("skip_sources", "str_list_or_none"),
    "work_dir": ("work_dir", "str"),
    "keep_corpus": ("no_keep_corpus", "not_bool"),
    "reuse_corpus": ("no_reuse_corpus", "not_bool"),
    "max_chars": ("max_chars", "int"),
    "max_doc_chars": ("max_doc_chars", "int"),
    "max_word_chars": ("max_word_chars", "int"),
    "max_compress_ratio": ("max_compress_ratio", "float"),
    "dedup": ("no_dedup", "not_bool"),
    "max_rss_gb": ("max_rss_gb", "float"),
    "calibrate": ("no_calibrate", "not_bool"),
    "calibration_chars": ("calibration_chars", "int_list"),
    "max_retries": ("max_retries", "int"),
    "threads": ("threads", "int"),
    "max_token_length": ("max_token_length", "int"),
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
    "wandb_group": ("wandb_group", "str_or_none"),
    "wandb_run_name": ("wandb_run_name", "str_or_none"),
    "wandb_entity": ("wandb_entity", "str_or_none"),
    "wandb_tags": ("wandb_tags", "str_list_or_none"),
    "wandb_mode": ("wandb_mode", "choice"),
    "wandb_run_id": ("wandb_run_id", "str_or_none"),
    "wandb_resume": ("wandb_resume", "wandb_resume"),
}
_WANDB_MODES = ("online", "offline", "disabled")
_WANDB_RESUME_MODES = ("allow", "must", "never", "auto")


def _coerce_config_value(path: Path, key: str, value: Any, kind: str) -> Any:
    def fail(expected: str) -> Any:
        raise ValueError(f"{path}: {key!r} must be {expected}, got {type(value).__name__} ({value!r})")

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
    if kind == "wandb_resume":
        if value is None or value is False:
            return None
        if value is True:
            return "allow"
        if isinstance(value, str) and value in _WANDB_RESUME_MODES:
            return value
        fail("a boolean, null, or one of " + ", ".join(_WANDB_RESUME_MODES))
    if kind == "choice":
        if value not in _WANDB_MODES:
            fail("one of " + ", ".join(_WANDB_MODES))
        return value
    raise AssertionError(f"unknown config kind {kind!r}")


def load_tokenizer_config(path: str | Path) -> dict[str, Any]:
    """Load an optional YAML config for ``train`` as argparse defaults (CLI flags
    parsed afterwards override).  Unknown keys / wrong types raise ValueError;
    secrets are rejected."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Tokenizer config not found: {path}")
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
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
            raise ValueError(f"{path}: do not store wandb_token in YAML; use WANDB_API_KEY in the "
                             "environment or pass --wandb-token on the CLI")
        spec = TOKENIZER_CONFIG_FIELDS.get(key)
        if spec is None:
            raise ValueError(f"{path}: unknown key {raw_key!r}; allowed keys: "
                             + ", ".join(sorted(TOKENIZER_CONFIG_FIELDS)))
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


def _collect_args(args: argparse.Namespace) -> dict[str, Any]:
    keys = ("thesis_module", "corpus", "glob", "max_chars", "max_doc_chars", "max_word_chars",
            "max_compress_ratio", "no_dedup", "no_decontaminate", "chat_fraction", "eval_every",
            "eval_cap_chars", "seed", "skip_sources")
    return {k: getattr(args, k) for k in keys}


def _fit_args(args: argparse.Namespace) -> dict[str, Any]:
    keys = ("vocab_size", "reserved", "no_split_digits", "nfc", "min_frequency", "max_token_length")
    return {k: getattr(args, k) for k in keys}


def _fit_env(args: argparse.Namespace) -> dict[str, str]:
    env = {"MALLOC_ARENA_MAX": "2"}  # fewer glibc arenas => less fragmentation in the Rust trainer
    if args.threads == 1:
        env["TOKENIZERS_PARALLELISM"] = "false"
    elif args.threads > 1:
        env["RAYON_NUM_THREADS"] = str(args.threads)
    return env


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def cmd_train(args: argparse.Namespace) -> int:
    if not args.corpus and not args.thesis_module:
        raise SystemExit("Provide --thesis-module (real mixture) or --corpus (local text)")
    if args.vocab_size % 64:
        LOGGER.warning("vocab_size %d is not a multiple of 64 (slower GPU matmuls)", args.vocab_size)
    work_dir = Path(args.work_dir)
    if str(work_dir.resolve()).startswith("/dev/shm"):
        LOGGER.warning("--work-dir is in /dev/shm (RAM); use a disk path to keep the corpus out of memory")
    work_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir = work_dir / "corpus"
    progress_path = work_dir / "progress.json"

    rss_limit = resolve_rss_limit(args.max_rss_gb)
    total_ram = total_ram_gb()
    LOGGER.info("memory: total RAM %.1f GB | per-worker limit %s | orchestrator rss %.2f GB",
                total_ram, f"{rss_limit:.1f} GB" if rss_limit > 0 else "disabled", current_rss_gb())

    wb = None
    if args.wandb:
        wb_config = {k: v for k, v in vars(args).items() if k not in {"fn", "wandb_token"}}  # never the token
        wb_config.update({"memory/total_ram_gb": total_ram, "memory/rss_limit_gb": rss_limit})
        wb = WandbLogger(run_name=args.wandb_run_name, project=args.wandb_project,
                         entity=args.wandb_entity, token=args.wandb_token, mode=args.wandb_mode,
                         tags=args.wandb_tags, config=wb_config,
                         run_id=args.wandb_run_id, resume=args.wandb_resume,
                         group=args.wandb_group)
    last_tick = {"t": 0.0}

    def tick(rss: float) -> None:
        if wb is None or time.time() - last_tick["t"] < 30:
            return
        last_tick["t"] = time.time()
        prog = _read_json(progress_path)
        wb.log({"mem/worker_rss_gb": rss,
                "corpus/train_megachars": prog.get("train_chars", 0) / 1e6,
                "corpus/source_idx": prog.get("source_idx", 0)})

    try:
        # ---- stage 1: collect (isolated; thesis imports + HF streams die with the worker) ----
        key = compute_corpus_key(args)
        manifest = None if args.no_reuse_corpus else load_manifest(corpus_dir)
        if manifest is not None and manifest.get("key") == key:
            LOGGER.info("reusing collected corpus in %s (%.1fM chars)", corpus_dir, manifest["total_chars"] / 1e6)
        else:
            shutil.rmtree(corpus_dir, ignore_errors=True)
            skipped = list(args.skip_sources or [])
            for attempt in range(args.max_retries + 1):
                progress_path.unlink(missing_ok=True)
                job_args = dict(_collect_args(args), skip_sources=skipped)
                try:
                    run_worker("_collect", {"args": job_args, "corpus_dir": str(corpus_dir),
                                            "progress_path": str(progress_path), "key": key,
                                            "resume": attempt > 0},
                               work_dir, rss_limit_gb=rss_limit, env={"TOKENIZERS_PARALLELISM": "false"},
                               on_tick=tick)
                    break
                except MemoryLimitExceeded as exc:
                    culprit = _read_json(progress_path).get("source")
                    if not culprit or culprit in skipped or attempt == args.max_retries:
                        raise SystemExit(
                            f"{exc}\nThe collect worker ran out of memory"
                            + (f" while reading {culprit!r}" if culprit else " before reading any source "
                               "(thesis imports / decontamination blocklist; try --no-decontaminate)")
                            + ". Add the source to --skip-sources, raise --max-rss-gb, or use a larger runtime.")
                    LOGGER.warning("%s while reading %s; skipping that source and resuming", exc, culprit)
                    skipped.append(culprit)
            manifest = load_manifest(corpus_dir)
            if manifest is None:
                raise SystemExit("collect worker did not produce a valid manifest")
        total_chars = int(manifest["total_chars"])
        if total_chars < 1_000:
            raise SystemExit("collected corpus is empty; check the source errors above")
        think_start, think_end = manifest["think_start"], manifest["think_end"]
        eval_docs = [d for f in manifest["eval_files"] for d in iter_docs_file(corpus_dir / f)]

        def fit_job(budget: int | None, out: Path) -> dict[str, Any]:
            return {"args": _fit_args(args), "corpus_dir": str(corpus_dir), "budget_chars": budget,
                    "out": str(out)}

        # ---- stage 2: calibrate memory on two slices, fit a*N^b, pick the corpus size ----
        budget, plan = total_chars, {"calibrated": False, "trimmed": False}
        cal_small, cal_large = sorted(args.calibration_chars)[0], sorted(args.calibration_chars)[-1]
        min_budget = min(cal_small, total_chars // 4)  # below this the tokenizer would be too poor to keep
        if rss_limit > 0 and not args.no_calibrate and total_chars > 2 * cal_large:
            points = []
            for n in sorted(set(args.calibration_chars)):
                res = run_worker("_fit", fit_job(n, work_dir / f"calibration_{n}.json"), work_dir,
                                 rss_limit_gb=rss_limit, env=_fit_env(args), on_tick=tick)
                extra = max(res["peak_rss_gb"] - res["baseline_gb"], 0.0)
                points.append((res["chars"], extra))
                LOGGER.info("calibration: %.1fM chars -> +%.2f GB in %.0fs", res["chars"] / 1e6, extra, res["seconds"])
            if len(points) < 2:
                points = points * 2
            a, b_fit = fit_memory_model(points)
            # Steepen the curve beyond the last measured point (it still passes through it).
            b = min(1.0, b_fit + EXPONENT_PAD)
            a *= points[-1][0] ** (b_fit - b)
            allowed = (rss_limit - res["baseline_gb"]) / RSS_SAFETY
            n_allowed = max_chars_within(a, b, allowed)
            plan.update(calibrated=True, points=points, a=a, b=b, b_fit=b_fit, allowed_gb=allowed,
                        projected_full_gb=a * total_chars ** b, n_allowed=n_allowed)
            LOGGER.info("memory model: extra_gb = %.3g * chars^%.2f (fitted b=%.2f + %.2f margin) -> full corpus "
                        "%.1fM chars projects to +%.2f GB (allowed %.2f GB); corpus fits up to %.1fM chars",
                        a, b, b_fit, b - b_fit, total_chars / 1e6, a * total_chars ** b, allowed, n_allowed / 1e6)
            if n_allowed < total_chars:
                budget = n_allowed
                plan["trimmed"] = True
                if budget < min_budget:
                    raise SystemExit(f"only ~{budget / 1e6:.1f}M chars fit under {rss_limit:.1f} GB; "
                                     "raise --max-rss-gb, use a bigger machine, or lower --vocab-size")
                LOGGER.warning("corpus trimmed from %.1fM to %.1fM chars to stay under the RAM limit",
                               total_chars / 1e6, budget / 1e6)

        # ---- stage 3: final fit; if the watchdog trips, retry on 60% of the corpus ----
        out = Path(args.out)
        attempts, result = [], None
        for attempt in range(args.max_retries + 1):
            try:
                result = run_worker("_fit", fit_job(None if budget >= total_chars else budget, out), work_dir,
                                    rss_limit_gb=rss_limit, env=_fit_env(args), on_tick=tick)
                attempts.append({"budget": budget, "ok": True})
                break
            except MemoryLimitExceeded as exc:
                attempts.append({"budget": budget, "ok": False, "reason": str(exc)})
                plan["trimmed"] = True
                next_budget = int(budget * 0.6)
                if next_budget < min_budget or attempt == args.max_retries:
                    LOGGER.error("%s; giving up (next budget %.1fM chars, minimum %.1fM, attempt %d/%d)",
                                 exc, next_budget / 1e6, min_budget / 1e6, attempt + 1, args.max_retries + 1)
                    break
                LOGGER.warning("%s; retrying on %.1fM chars (attempt %d/%d)",
                               exc, next_budget / 1e6, attempt + 2, args.max_retries + 1)
                budget = next_budget
        if result is None:
            raise SystemExit("could not train within the memory limit; see warnings above")
        final_peak = result["peak_rss_gb"]
        LOGGER.info("trained on %.1fM chars in %.0fs | trainer peak rss %.2f GB",
                    result["chars"] / 1e6, result["seconds"], final_peak)

        # ---- verify + report (orchestrator loads only the finished tokenizer) ----
        tok = Tokenizer.from_file(str(out))
        failures = verify(tok, args.vocab_size, think_start, think_end, not args.no_split_digits)
        meta = {
            "vocab_size": tok.get_vocab_size(with_added_tokens=True),
            "eos_token": EOS_TOKEN, "eos_id": tok.token_to_id(EOS_TOKEN),
            "think_start": think_start, "think_end": think_end,
            "think_start_id": tok.token_to_id(think_start), "think_end_id": tok.token_to_id(think_end),
            "split_digits": not args.no_split_digits, "nfc": args.nfc, "reserved": args.reserved,
            "seed": args.seed, "max_word_chars": args.max_word_chars,
            "max_compress_ratio": args.max_compress_ratio, "max_token_length": args.max_token_length,
            "tokenizer_sha256": sha256_file(out),
            "thesis_module_sha256": sha256_file(Path(args.thesis_module)) if args.thesis_module else None,
            "corpus": {k: manifest[k] for k in ("total_chars", "total_docs", "requested_chars",
                                                "eval_docs", "eval_chars", "cleaning", "parts", "skipped")},
            "trained_chars": result["chars"], "verify_failures": failures,
            "memory": {"total_ram_gb": total_ram, "rss_limit_gb": rss_limit,
                       "final_train_peak_rss_gb": final_peak, "plan": plan, "attempts": attempts},
            "tokenizers_version": __import__("tokenizers").__version__,
        }
        Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        report(tok, eval_docs, args.dims, think_start, think_end)

        if wb is not None:
            final: dict[str, Any] = {
                "tokenizer/vocab_size": meta["vocab_size"],
                "tokenizer/vocab_multiple_of_64": float(meta["vocab_size"] % 64 == 0),
                "tokenizer/train_chars": result["chars"], "tokenizer/train_seconds": result["seconds"],
                "tokenizer/sha256": meta["tokenizer_sha256"],
                "verify/failures": len(failures), "verify/passed": float(not failures),
                "mem/trainer_peak_rss_gb": final_peak, "mem/corpus_trimmed": float(plan["trimmed"]),
                "mem/retries": len(attempts) - 1,
                **{f"corpus/cleaning/{k}": v for k, v in manifest["cleaning"].items()},
                **heldout_stats(tok, eval_docs),
            }
            if plan.get("calibrated"):
                final.update({"mem/model_a": plan["a"], "mem/model_b": plan["b"]})
            for d in args.dims:
                final[f"embedding_params/d{d}"] = meta["vocab_size"] * d
            for part in manifest["parts"]:
                final[f"corpus/chars/{part['name']}"] = part["chars"]
                final[f"corpus/docs/{part['name']}"] = part["docs"]
            wb.log(final)
            wb.summary(final)

        if args.no_keep_corpus:
            shutil.rmtree(work_dir, ignore_errors=True)
        else:
            LOGGER.info("corpus kept for reuse in %s (delete it, or pass --no-keep-corpus, to reclaim disk)", corpus_dir)
        if failures:
            print("\nVERIFICATION FAILED:")
            for f in failures:
                print("  -", f)
            return 1
        print(f"\nOK. Wrote {out} (sha256 {meta['tokenizer_sha256'][:16]}...) and {out}.meta.json")
        return 0
    finally:
        if wb is not None:
            wb.finish()


def _exit_now() -> None:
    """Terminate immediately after a worker's results are safely on disk.

    ``datasets`` streaming leaves non-daemon reader threads (retrying on file descriptors we closed
    when a source hit its quota); a normal interpreter exit joins them and can stall for minutes."""
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def cmd_collect(args: argparse.Namespace) -> int:
    run_collect(json.loads(Path(args.job).read_text(encoding="utf-8")))
    _exit_now()
    return 0


def cmd_fit(args: argparse.Namespace) -> int:
    run_fit(json.loads(Path(args.job).read_text(encoding="utf-8")))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    tok = Tokenizer.from_file(args.tokenizer)
    meta = _read_json(Path(str(args.tokenizer) + ".meta.json"))
    think_start = meta.get("think_start", DEFAULT_THINK_START)
    think_end = meta.get("think_end", DEFAULT_THINK_END)
    if args.thesis_module:
        thesis = load_thesis_module(args.thesis_module)
        think_start = getattr(thesis, "THINK_START", think_start)
        think_end = getattr(thesis, "THINK_END", think_end)
    docs = [Path(p).read_text(encoding="utf-8", errors="ignore") for p in (args.sample_text or [])]
    report(tok, docs, args.dims, think_start, think_end)
    failures = verify(tok, tok.get_vocab_size(with_added_tokens=True), think_start, think_end,
                      split_digits=True)
    print("\nchecks:", "ALL PASSED" if not failures else failures)
    return 0 if not failures else 1


def build_parser(train_defaults: dict[str, Any] | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="collect, train and verify a tokenizer")
    t.add_argument("--config", default=None,
                   help="optional YAML config (see configs/tokenizer.yaml); explicit CLI flags override it")
    t.add_argument("--out", default="modern_reasoning_tokenizer.json")
    t.add_argument("--vocab-size", type=int, default=16384)
    t.add_argument("--thesis-module", default=None,
                   help="path to the thesis .py (real mixture + exact special-token strings)")
    t.add_argument("--corpus", nargs="+", default=None, help="local files/dirs instead of the mixture")
    t.add_argument("--glob", default="*", help="file pattern inside --corpus directories")
    t.add_argument("--skip-sources", nargs="*", default=None,
                   help="source names to exclude, e.g. chat/openhermes (a source that exhausts RAM is "
                        "skipped automatically and its quota redistributed)")
    t.add_argument("--work-dir", default="tokenizer_work",
                   help="disk directory for the collected corpus and worker files (NOT /dev/shm)")
    t.add_argument("--no-keep-corpus", action="store_true", help="delete the work dir when done")
    t.add_argument("--no-reuse-corpus", action="store_true", help="always re-collect the corpus")
    t.add_argument("--max-chars", type=int, default=100_000_000)
    t.add_argument("--max-doc-chars", type=int, default=20_000)
    t.add_argument("--max-word-chars", type=int, default=64,
                   help="drop unbroken non-space runs longer than this (base64, hashes, separator "
                        "lines); each is a never-repeating word. 0 = keep all")
    t.add_argument("--max-compress-ratio", type=float, default=0.70,
                   help="drop documents (>=1 KB) whose zlib ratio exceeds this (random/base64/hash "
                        "dumps ~0.75+, prose ~0.5). 0 = off")
    t.add_argument("--no-dedup", action="store_true", help="keep exact duplicate documents")
    t.add_argument("--max-rss-gb", type=float, default=0.0,
                   help="per-worker peak-RAM budget in GiB; the corpus is trimmed if calibration "
                        "projects more and a worker is killed if it exceeds it. 0 = auto (%d%%%% of "
                        "total/cgroup RAM), negative = disabled" % int(AUTO_RSS_FRACTION * 100))
    t.add_argument("--no-calibrate", action="store_true", help="skip the two-slice memory calibration")
    t.add_argument("--calibration-chars", type=int, nargs="+", default=[4_000_000, 12_000_000],
                   help="slice sizes (chars) used to fit the memory model; calibration runs only "
                        "if the corpus exceeds twice the largest")
    t.add_argument("--max-retries", type=int, default=3,
                   help="retries (on 60%% of the corpus) if the watchdog stops the final fit")
    t.add_argument("--threads", type=int, default=0,
                   help="trainer threads (0 = auto; 1 also disables parallel feeding => lowest RAM)")
    t.add_argument("--max-token-length", type=int, default=0,
                   help="forbid merges longer than this many characters (0 = off; needs tokenizers>=0.15)")
    t.add_argument("--chat-fraction", type=float, default=0.10,
                   help="share of the corpus taken from rendered SFT chat transcripts")
    t.add_argument("--min-frequency", type=int, default=2)
    t.add_argument("--reserved", type=int, default=0, help="extra reserved special tokens")
    t.add_argument("--no-split-digits", action="store_true")
    t.add_argument("--nfc", action="store_true", help="NFC-normalize (makes decode lossy for non-NFC text)")
    t.add_argument("--no-decontaminate", action="store_true")
    t.add_argument("--eval-every", type=int, default=50, help="hold out every Nth doc of each source for the report")
    t.add_argument("--eval-cap-chars", type=int, default=5_000_000)
    t.add_argument("--dims", type=int, nargs="+", default=[384, 512, 768])
    t.add_argument("--seed", type=int, default=1026)
    t.add_argument("--wandb", action="store_true",
                   help="also log corpus/tokenizer metrics to Weights & Biases")
    t.add_argument("--wandb-project", default="looped-lm-tokenizer")
    t.add_argument("--wandb-group", default=None,
                   help="W&B group name used to organize related runs")
    t.add_argument("--wandb-run-name", default=None, help="W&B run name (default: auto-generated)")
    t.add_argument("--wandb-run-id", default=None,
                   help="W&B run ID to reuse (with --wandb-resume) or to fix deterministically")
    t.add_argument("--wandb-token", default=None,
                   help="W&B API key; prefer WANDB_API_KEY in the environment (CLI values leak via history)")
    t.add_argument("--wandb-entity", default=None)
    t.add_argument("--wandb-tags", nargs="*", default=None)
    t.add_argument("--wandb-mode", choices=list(_WANDB_MODES), default="online", help="'disabled' skips W&B")
    t.add_argument("--wandb-resume", nargs="?", const="allow", default=None,
                   choices=list(_WANDB_RESUME_MODES),
                   help="resume the W&B run given by --wandb-run-id: allow (default when no value "
                        "is given) resumes if it exists else creates it, must requires an existing "
                        "run, never/auto defer to W&B; omit to always start a new run")
    # Keep the YAML schema and CLI in lockstep: every config field must map to
    # a train-subparser destination, so no YAML key is silently unoverridable.
    expected_dests = {dest for dest, _ in TOKENIZER_CONFIG_FIELDS.values()}
    missing_dests = expected_dests - {a.dest for a in t._actions}
    if missing_dests:
        raise AssertionError(f"TOKENIZER_CONFIG_FIELDS without a CLI flag: {sorted(missing_dests)}")
    t.set_defaults(fn=cmd_train)
    if train_defaults:
        t.set_defaults(**train_defaults)  # YAML values are defaults, so explicit CLI flags win

    i = sub.add_parser("inspect", help="report and verify an existing tokenizer.json")
    i.add_argument("--tokenizer", required=True)
    i.add_argument("--thesis-module", default=None)
    i.add_argument("--sample-text", nargs="*", default=None)
    i.add_argument("--dims", type=int, nargs="+", default=[384, 512, 768])
    i.set_defaults(fn=cmd_inspect)

    # internal worker entry points (launched by `train`; not for direct use)
    for name, fn in (("_collect", cmd_collect), ("_fit", cmd_fit)):
        w = sub.add_parser(name, help=argparse.SUPPRESS)
        w.add_argument("--job", required=True)
        w.set_defaults(fn=fn)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        datefmt="%H:%M:%S")
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    train_defaults: dict[str, Any] | None = None
    if raw_argv and raw_argv[0] == "train":
        # Pre-parse only --config so the full parser can take YAML values as defaults.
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