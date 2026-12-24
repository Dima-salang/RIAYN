#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Looped-Depth Language Models: Pretraining, Supervised Fine-Tuning,
Rejection-Sampling Fine-Tuning, and Evaluation
============================================================================

A reproducible, configurable research codebase for three decoder-only
architectures that share one transformer block implementation:

1. ``vanilla``       -- a standard pre-norm decoder with ``n_layer`` unique
                        blocks (GPT/LLaMA-style).
2. ``simplelooped``  -- ``n_layer`` unique blocks applied ``n_passes`` times
                        (weight sharing; ALBERT/Universal-Transformer family).
3. ``recursive``     -- a two-timescale coupled recurrence: an inner latent
                        state ``z`` is updated ``max_z_steps`` times, then an
                        outer state ``y`` is updated once, for ``max_y_steps``
                        outer steps.  Every update reuses the same ``n_layer``
                        blocks.  This is a finite-depth looped model, *not* a
                        Deep Equilibrium model: no fixed point is solved and
                        no implicit-function gradients are used.

Scientific scope and honest claims
----------------------------------
* The recurrence is depth-wise, not time-wise.  Each token starts from
  ``y_0 = z_0 = 0``; the model does not carry hidden state across batches.
  The previous version did carry detached states across minibatches, which
  couples IID samples and is not part of the architecture.  That behavior
  has been removed.
* "ACT" (Adaptive Computation Time; Graves 2016) was declared in the old
  code but never implemented: the halting head ``W_h`` was created and then
  overwritten by the global initializer, and ``act_epsilon``/``act_tau``
  were unused.  Here ACT is an explicit, off-by-default option with the
  standard per-token halting distribution and ponder cost.  If you enable
  it, read the loss code; if you do not, no halting head exists.
* The "RAFT" stage in the old code is not RAFT and not reinforcement
  learning.  It is rejection-sampling fine-tuning (a.k.a. expert iteration
  or STaR/RFT): sample trajectories, keep those whose final answer matches
  the label, then run supervised fine-tuning on the kept trajectories.
  See Zelikman et al. (2022), Dong et al. (2023), Yuan et al. (2023).
* Deep supervision (a cross-entropy term at every outer step) is optional
  and configurable.  The final-step loss is reported separately because it
  is the metric comparable across architectures; averaging CE over depths
  and exponentiating is *not* the perplexity of a single distribution.

Key correctness fixes relative to the original Colab export
------------------------------------------------------------
* Removed hard-coded Hugging Face and Weights & Biases credentials.
* Removed Colab shell magics from the Python module; installation belongs in
  the notebook or environment, not in library code.
* One ``Attention`` implementation with optional KV cache, GQA, padding
  masks, absolute position ids, and PyTorch SDPA (``enable_gqa`` when
  available) replaces four near-duplicate attention classes.
* One RoPE implementation with explicit ``[B, L, H, D]`` layout replaces two
  fragile implementations that guessed the layout from tensor shapes.
* Training and inference now run the *same* number of outer steps (the old
  inference path ran ``T - 1``).
* The data pipeline is worker- and rank-sharded; the old ``IterableDataset``
  duplicated the full stream in every DataLoader worker.
* SFT loss masks include the EOS token; the old offset-based mask skipped
  special tokens, so the model was never trained to stop.
* Checkpoints contain model, optimizer, scaler, scheduler, step, epoch,
  configuration, and RNG state, and are written atomically.
* Gradient accumulation uses one optimizer step per ``grad_accum``
  microbatches with correct scaling and clipping.
* Non-finite losses are detected before backward; the old code scanned every
  gradient tensor on every step (a GPU synchronization per parameter).
* Evaluation uses official test/validation splits, reports Wilson 95%
  confidence intervals and invalid-output rates, and never selects
  checkpoints on test data.
* ``--self-test`` checks RoPE, causality, KV-cache equivalence, loss masking,
  and gradient flow on CPU without downloading anything.

Mathematical conventions
------------------------
* RoPE (Su et al., 2021) rotates interleaved pairs ``(x_{2i}, x_{2i+1})`` by
  angle ``pos * theta^{-2i/d}``.  The rotation preserves the L2 norm of each
  head vector.
* RMSNorm (Zhang & Sennrich, 2019): ``x / sqrt(mean(x^2) + eps) * g``,
  computed in float32 and returned in the input dtype.
* QK norm (``model.qk_norm``; Henry et al., 2020; Dehghani et al., 2023),
  in the per-head RMSNorm form used by Qwen3: ``q' = RoPE(N_q(q))`` and
  ``k' = RoPE(N_k(k))``, where ``N(u) = g * u / sqrt(mean(u^2) + eps)`` over
  the ``Dh`` channels of one head.  Since ``||u / rms(u)||_2 <= sqrt(Dh)``,
  every logit obeys ``|q'.k'| / sqrt(Dh) <= max_i |g_q,i g_k,i| sqrt(Dh)``.
  The norm precedes RoPE because ``g`` is per channel: rotating afterwards
  keeps ``q'.k'`` a function of relative position only.
* SwiGLU (Shazeer, 2020): ``W3( SiLU(W1 x) * (W2 x) )`` with
  ``d_ff = ceil((8/3) d_model / multiple_of) * multiple_of``, which keeps the
  parameter count close to a 4d classical FFN.
* GQA (Ainslie et al., 2023): ``n_head`` query heads share ``n_kv_head``
  key/value heads; ``n_head % n_kv_head == 0``.
* Causal attention is computed with ``F.scaled_dot_product_attention``
  (Dao et al., 2022).  For a decode step with a cache, ``is_causal=False`` is
  correct because the query is the newest token and all cached keys are in
  its past.  For chunked prefill with a non-empty cache, an explicit
  bottom-right-aligned mask is built.
* AdamW (Loshchilov & Hutter, 2019) with linear warmup, then one of two
  schedules.  Weight decay is applied to matrix weights only, never to
  embeddings, norms, or biases.
* ``optimizer=muon``: ``torch.optim.Muon`` (Jordan et al., 2024; Liu et al.,
  2025) for hidden-layer matrices, AdamW for embeddings, LM head, halting head,
  norms and biases.  Both share ``lr``, the schedule and ``weight_decay``.
* ``schedule=cosine`` (default): cosine decay towards ``min_lr_ratio * lr``
  (SGDR, Loshchilov & Hutter, 2017).
* ``schedule=wsd``: warmup-stable-decay (Zhai et al., 2022; Hu et al., 2024).
  With ``W`` warmup steps, ``N`` total steps, decay start ``S`` and optimizer
  update ``k = 1..N``, the LR multiplier is ``k/W`` for ``k <= W``, ``1`` for
  ``W < k <= S``, and ``r + (1 - r) h(p)`` afterwards, where
  ``p = (k - S)/(N - S)``, ``r = min_lr_ratio`` and ``h(p)`` is ``1 - p``
  (linear), ``(1 + cos(pi p))/2`` (cosine) or ``1 - sqrt(p)`` (1-sqrt;
  Hagele et al., 2024).  Update ``N`` therefore runs at exactly ``r * lr``.
* ``ema=true``: debiased exponential moving average of the parameters,
  ``a_t = a_{t-1} + (theta_t - a_{t-1}) / Z_t`` with ``Z_t = beta Z_{t-1} + 1``
  and ``Z_0 = 0``.  This equals the normalized geometric average of
  ``theta_1..theta_t``; the random initialization carries no weight.  Raw and
  averaged weights are both validated and ``best.pt`` records the winner
  (Polyak & Juditsky, 1992, for iterate averaging).

Compute accounting
------------------
Let ``B = n_layer`` be the number of *unique* blocks and ``A`` the number of
block applications per token:

    vanilla:       A = B
    simplelooped:  A = B * n_passes
    recursive:     A = B * max_y_steps * (max_z_steps + 1)


Usage
-----
Install (CPU example; use the official CUDA wheel for a GPU)::

    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    python -m pip install "pydantic>=2" numpy pyyaml tqdm
    # optional, only for real data / real tokenizers / logging:
    python -m pip install datasets transformers wandb

Validate the implementation without network access::

    python thesis_recursive_16_pretrain_v2.py self-test
    python thesis_recursive_16_pretrain_v2.py smoke-test

Pretrain, fine-tune, evaluate::

    python thesis_recursive_16_pretrain_v2.py train --arch recursive --phase pretrain \
        --tokenizer modern_reasoning_tokenizer.json --steps 50000
    python thesis_recursive_16_pretrain_v2.py train --arch recursive --phase sft \
        --tokenizer modern_reasoning_tokenizer.json \
        --init-checkpoint checkpoints/pretrain_last.pt --steps 2000
    python thesis_recursive_16_pretrain_v2.py mine --checkpoint checkpoints/sft_best.pt
    python thesis_recursive_16_pretrain_v2.py eval --checkpoint checkpoints/sft_best.pt

Distributed (one process per GPU)::

    torchrun --standalone --nproc_per_node=4 thesis_recursive_16_pretrain_v2.py \
        train --arch recursive --phase pretrain

Jupyter
-------
Either run a cell with ``%run thesis_recursive_16_pretrain_v2.py smoke-test``
or import the module and call ``main([...])``; no top-level side effects run
on import.  See ``README``-style notes at the bottom of this docstring:
``main`` is the only entry point and returns a process exit code.

References
----------
Vaswani et al. (2017) Attention Is All You Need; Dehghani et al. (2018)
Universal Transformers; Lan et al. (2019) ALBERT; Bai et al. (2019) Deep
Equilibrium Models; Su et al. (2021) RoFormer; Zhang & Sennrich (2019) Root
Mean Square Layer Normalization; Shazeer (2020) GLU Variants Improve
Transformer; Ainslie et al. (2023) GQA; Dao et al. (2022) FlashAttention;
Loshchilov & Hutter (2019) Decoupled Weight Decay; Kaplan et al. (2020)
Scaling Laws; Hoffmann et al. (2022) Chinchilla; Graves (2016) Adaptive
Computation Time; Zelikman et al. (2022) STaR; Dong et al. (2023) RAFT;
Yuan et al. (2023) RFT; Geiping et al. (2025) recurrent-depth latent
reasoning; Wilson (1927) score interval; McNemar (1947) paired test.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import logging
import math
import os
import random
import re
import sys
import tempfile
import time
import types
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Literal, Sequence, Union, get_args, get_origin

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from torch.utils.checkpoint import checkpoint as activation_checkpoint

try:  # PyYAML is only needed for --config files.
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

LOGGER = logging.getLogger("looped-lm")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class DataConfig(BaseModel):
    """Data loading, packing, and holdout configuration.

    ``holdout_permille`` defines a deterministic document-level holdout: a
    document whose content-hash bucket is below the threshold is used for
    validation, and training skips it.  Content hashing keeps the same
    document on the same side across reordering, sharding, and stream
    restarts.  This is preferable to consuming the first N training batches
    as validation (the old behavior), which makes the validation set depend on
    batch order and silently removes it from training.  For publishable
    numbers, prefer official validation splits where they exist.

    ``decontaminate`` optionally removes training documents sharing a word
    n-gram with the official benchmark splits (see
    ``build_benchmark_ngram_blocklist``).
    """

    model_config = ConfigDict(extra="forbid")

    seq_len: int = Field(default=512, gt=0)
    batch_size: int = Field(default=8, gt=0)
    grad_accum: int = Field(default=8, gt=0)
    num_workers: int = Field(default=0, ge=0)
    prefetch_factor: int | None = Field(default=None, ge=0)
    tokenizer_batch_size: int = Field(default=64, ge=1)
    shuffle_buffer: int = Field(default=500, ge=1)
    val_batches: int = Field(default=20, ge=1)
    # Optional fixed seed for the validation stream, independent of train.seed.
    # None keeps the historical behavior (validation follows train.seed).
    val_seed: int | None = Field(default=None, ge=0)
    holdout_permille: int = Field(default=10, ge=0, le=500)
    drop_last: bool = True
    pin_memory: bool = True
    # Remove training documents that share any word n-gram with the official
    # benchmark splits used for thesis evaluation.  The blocklist is built from
    # GSM8K test, COPA validation, BoolQ validation, and RuleTaker test unless
    # overridden.  Disable for debugging or when offline.
    decontaminate: bool = True
    decontaminate_ngram: int = Field(default=13, ge=5, le=50)
    decontaminate_benchmarks: list[str] = Field(
        default_factory=lambda: ["gsm8k", "copa", "boolq", "ruletaker"]
    )

    @model_validator(mode="after")
    def _prefetch(self) -> "DataConfig":
        if self.num_workers == 0 and self.prefetch_factor not in (None, 0):
            raise ValueError("prefetch_factor must be None when num_workers == 0")
        if self.num_workers > 0 and self.prefetch_factor is None:
            object.__setattr__(self, "prefetch_factor", 2)
        return self


class ModelConfig(BaseModel):
    """Architecture configuration shared by all three model families.

    Only the fields relevant to ``arch`` are used; the rest are ignored and
    documented as such.  ``d_ff``, ``head_dim``, ``block_applications``, and
    ``param_estimate`` are derived, never hand-set.
    """

    model_config = ConfigDict(extra="forbid")

    arch: Literal["vanilla", "simplelooped", "recursive"] = "recursive"
    vocab_size: int = Field(default=16384, gt=0)
    d_model: int = Field(default=512, gt=0)
    n_head: int = Field(default=8, gt=0)
    n_kv_head: int = Field(default=2, gt=0)
    n_layer: int = Field(default=8, gt=0)
    max_seq_len: int = Field(default=512, gt=0)
    multiple_of: int = Field(default=128, gt=0)

    dropout: float = Field(default=0.0, ge=0.0, le=1.0)
    attention_dropout: float = Field(default=0.0, ge=0.0, le=1.0)
    rope_theta: float = Field(default=10000.0, gt=0.0)
    tie_embeddings: bool = True
    attention_type: Literal["gqa", "mha"] = "gqa"
    # RMSNorm on every query and key head vector, before RoPE.  Each block gets
    # one gain of size head_dim for q and one for k, shared across heads and
    # across every reuse of the block.  Off by default, which leaves the
    # computation and the state_dict of existing checkpoints unchanged.
    qk_norm: bool = False
    residual_init_scale: float | None = Field(default=None, gt=0.0)
    # Loss regularizers live on the model because the model computes its own
    # deep-supervision loss.  ``ExperimentConfig`` mirrors TrainConfig values
    # into these fields so there is one source of truth.
    label_smoothing: float = Field(default=0.0, ge=0.0, lt=1.0)
    z_loss: float = Field(default=0.0, ge=0.0)

    # simplelooped
    n_passes: int = Field(default=2, gt=0)
    # recursive
    max_y_steps: int = Field(default=4, gt=0)
    max_z_steps: int = Field(default=3, gt=0)
    use_act: bool = False
    act_tau: float = Field(default=0.01, ge=0.0)
    # ``deep_supervision`` is ignored when use_act=True: ACT per-token halting
    # weights define the depth mixture instead.  "last" trains on the final
    # outer step only; it then skips the LM head at earlier depths and, together
    # with ``truncate_recurrence``, runs earlier steps without a graph.
    deep_supervision: Literal["uniform", "last", "decay"] = "uniform"
    truncate_recurrence: bool = False
    gradient_checkpointing: bool = False

    @model_validator(mode="before")
    @classmethod
    def _drop_derived(cls, data: Any) -> Any:
        # Config files written by this script include computed fields so the
        # effective architecture is auditable.  Accept them on reload instead
        # of failing with extra="forbid".
        if isinstance(data, dict):
            return {
                k: v for k, v in data.items()
                if k not in {"head_dim", "d_ff", "block_applications",
                             "unique_blocks", "param_estimate"}
            }
        return data

    @model_validator(mode="after")
    def _validate(self) -> "ModelConfig":
        if self.attention_type == "mha":
            object.__setattr__(self, "n_kv_head", self.n_head)
        if self.d_model % self.n_head != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})"
            )
        if self.n_head % self.n_kv_head != 0:
            raise ValueError(
                f"n_head ({self.n_head}) must be divisible by n_kv_head ({self.n_kv_head})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"head_dim ({self.head_dim}) must be even for interleaved RoPE"
            )
        if self.head_dim < 16:
            LOGGER.warning("head_dim=%d is very small; quality may suffer", self.head_dim)
        if self.use_act and self.arch != "recursive":
            raise ValueError("use_act is only implemented for arch='recursive'")
        return self

    @computed_field
    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    @computed_field
    @property
    def d_ff(self) -> int:
        # (8/3)d rounded up to a hardware-friendly multiple (Shazeer 2020).
        hidden = int(2 * self.d_model * 4 / 3)
        return self.multiple_of * ((hidden + self.multiple_of - 1) // self.multiple_of)

    @computed_field
    @property
    def block_applications(self) -> int:
        """Number of times the shared block stack is applied per token."""
        if self.arch == "vanilla":
            return self.n_layer
        if self.arch == "simplelooped":
            return self.n_layer * self.n_passes
        return self.n_layer * self.max_y_steps * (self.max_z_steps + 1)

    @computed_field
    @property
    def unique_blocks(self) -> int:
        return self.n_layer

    @computed_field
    @property
    def param_estimate(self) -> int:
        """Analytic parameter count (no buffers, no tied head duplicate)."""
        d, hd, kv = self.d_model, self.head_dim, self.n_kv_head
        attn = d * d + 2 * d * kv * hd + d * d  # q, k, v, o
        ffn = 3 * d * self.d_ff
        qk = 2 * hd if self.qk_norm else 0  # q and k RMSNorm gains
        block = attn + ffn + 2 * d + qk  # plus two pre-norm RMSNorm gains
        embed = self.vocab_size * d
        head = 0 if self.tie_embeddings else self.vocab_size * d
        # RecursiveLM adds two RMSNorm gains (input and recurrent state).
        recurrent_norms = 2 * d if self.arch == "recursive" else 0
        return embed + block * self.n_layer + d + recurrent_norms + head

    def kv_cache_bytes(self, seq_len: int, batch_size: int, dtype_bytes: int = 2) -> int:
        """Upper bound for the recurrent KV cache (all steps, all layers)."""
        if self.arch == "vanilla":
            entries = self.n_layer
        elif self.arch == "simplelooped":
            entries = self.n_layer * self.n_passes
        else:
            entries = self.n_layer * self.max_y_steps * (self.max_z_steps + 1)
        return entries * 2 * batch_size * seq_len * self.n_kv_head * self.head_dim * dtype_bytes

    def compute_matched_vanilla(self) -> "ModelConfig":
        """A vanilla model with the same block applications (more parameters).

        Parameter-matched comparisons use ``n_layer`` unchanged; this factory
        is for compute-matched comparisons and makes the trade-off explicit.
        """
        return self.model_copy(update={"arch": "vanilla", "n_layer": self.block_applications})

    def param_matched_vanilla(self) -> "ModelConfig":
        """A vanilla model with the same unique blocks (same parameter count)."""
        return self.model_copy(update={"arch": "vanilla"})


class TrainConfig(BaseModel):
    """Optimization and bookkeeping configuration."""

    model_config = ConfigDict(extra="forbid")

    phase: Literal["pretrain", "sft", "rl"] = "pretrain"
    lr: float = Field(default=4e-4, gt=0.0)
    min_lr_ratio: float = Field(default=0.2, ge=0.0, le=1.0)
    warmup_ratio: float = Field(default=0.05, ge=0.0, le=1.0)
    steps: int = Field(default=50_000, gt=0)
    # Absolute warmup length; overrides warmup_ratio.  Needed to extend a WSD
    # run without the warmup growing with ``steps``.
    warmup_steps_override: int | None = Field(default=None, ge=1)
    schedule: Literal["cosine", "wsd"] = "cosine"
    # WSD only.  The cooldown is the last ``decay_ratio`` of ``steps`` unless
    # ``decay_start_step`` gives the last full-LR step explicitly.
    decay_ratio: float = Field(default=0.2, gt=0.0, le=1.0)
    decay_start_step: int | None = Field(default=None, ge=1)
    decay_shape: Literal["linear", "cosine", "1-sqrt"] = "1-sqrt"
    # Exponential moving average of the weights (works with either schedule).
    ema: bool = False
    ema_decay: float = Field(default=0.999, ge=0.0, lt=1.0)
    ema_start_step: int = Field(default=0, ge=0)
    epochs: int = Field(default=1, gt=0)
    log_every: int = Field(default=50, gt=0)
    eval_every: int = Field(default=500, gt=0)
    checkpoint_every: int = Field(default=500, gt=0)
    keep_last_n: int = Field(default=3, ge=1)
    seed: int = 1026
    precision: Literal["fp32", "fp16", "bf16"] = "bf16"
    compile: bool = False
    deterministic: bool = False
    tf32: bool = True
    grad_clip: float = Field(default=1.0, ge=0.0)
    weight_decay: float = Field(default=0.1, ge=0.0)
    beta1: float = Field(default=0.9, ge=0.0, lt=1.0)
    beta2: float = Field(default=0.95, ge=0.0, lt=1.0)
    adam_eps: float = Field(default=1e-8, gt=0.0)
    optimizer: Literal["adamw", "muon"] = "adamw"
    # Used only with optimizer="muon".  Shared train.lr/weight_decay are the
    # Moonlight defaults with "match_rms_adamw": reuse the AdamW-tuned LR and
    # weight decay (e.g. 4e-4 for the d=256 pilots, 3e-4 for the d=512 main
    # and scale configs).  "original" follows Keller Jordan's scaling and typically
    # needs a much larger LR; "spectral_unclamped" uses sqrt(A/B).
    muon_momentum: float = Field(default=0.95, ge=0.0, lt=1.0)
    muon_nesterov: bool = True
    muon_ns_steps: int = Field(default=5, ge=1, lt=100)
    muon_ns_coefficients: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
    muon_eps: float = Field(default=1e-7, gt=0.0)
    muon_adjust_lr_fn: Literal[
        "match_rms_adamw", "original", "spectral_unclamped"
    ] = "match_rms_adamw"
    label_smoothing: float = Field(default=0.0, ge=0.0, lt=1.0)
    z_loss: float = Field(default=0.0, ge=0.0)
    early_stop_patience: int = Field(default=0, ge=0)
    resume: bool = False
    reset_optimizer: bool = False
    log_layer_gnorms: bool = False
    # Optional checkpoint backup to a Hugging Face Hub repo.  Off by default;
    # enable with train.hf_upload=true (plus train.hf_repo_id) or the
    # --hf-upload/--hf-repo CLI flags.  Requires huggingface_hub and HF_TOKEN
    # (or a stored `hf auth login`) with write access.
    hf_upload: bool = False
    hf_repo_id: str | None = None
    hf_repo_type: Literal["dataset", "model"] = "model"

    @model_validator(mode="before")
    @classmethod
    def _drop_derived(cls, data: Any) -> Any:
        if isinstance(data, dict):
            derived = {"warmup_steps", "min_lr", "decay_start"}
            return {k: v for k, v in data.items() if k not in derived}
        return data

    @model_validator(mode="after")
    def _validate_schedule(self) -> "TrainConfig":
        if self.schedule != "wsd":
            return self
        if not self.warmup_steps <= self.decay_start < self.steps:
            raise ValueError(
                "schedule='wsd' requires warmup_steps <= decay_start < steps, got "
                f"warmup_steps={self.warmup_steps}, decay_start={self.decay_start}, "
                f"steps={self.steps}"
            )
        if self.early_stop_patience > 0:
            raise ValueError(
                "early_stop_patience must be 0 with schedule='wsd': stopping on a "
                "stable-phase plateau would skip the cooldown"
            )
        return self

    @computed_field
    @property
    def warmup_steps(self) -> int:
        if self.warmup_steps_override is not None:
            return self.warmup_steps_override
        return max(1, int(self.warmup_ratio * self.steps))

    @computed_field
    @property
    def decay_start(self) -> int:
        """Last optimizer step at full LR under WSD (unused by cosine)."""
        if self.decay_start_step is not None:
            return self.decay_start_step
        return self.steps - max(1, round(self.decay_ratio * self.steps))

    @computed_field
    @property
    def min_lr(self) -> float:
        return self.lr * self.min_lr_ratio

    @classmethod
    def for_phase(cls, phase: Literal["pretrain", "sft", "rl"]) -> "TrainConfig":
        """Phase-appropriate defaults, kept explicit instead of via subclassing.

        Subclassing Pydantic models to change defaults (the old approach) makes
        the effective configuration hard to audit.  This factory is explicit.
        """
        if phase == "pretrain":
            return cls(phase=phase)
        if phase == "sft":
            # ``reset_optimizer`` belongs to an *initialization* load, not to
            # the phase preset.  The ``init_checkpoint`` path in Trainer.fit
            # already calls load(..., reset_optimizer=True); leaving this true
            # here would make ``--resume`` on an SFT run discard the optimizer,
            # scheduler, RNG state, and step counter and restart at step 0.
            return cls(
                phase=phase,
                lr=2e-5,
                steps=2000,
                eval_every=200,
                checkpoint_every=200,
            )
        return cls(
            phase=phase,
            lr=1.5e-5,
            steps=500,
            eval_every=100,
            checkpoint_every=100,
        )


class ExperimentConfig(BaseModel):
    """Top-level experiment configuration, loadable from YAML/JSON."""

    model_config = ConfigDict(extra="forbid")

    run_name: str = "recursive-16-pretrain"
    output_dir: str = "runs"
    tokenizer_path: str = "modern_reasoning_tokenizer.json"
    # A bare tokenizer.json does not carry tokenizer_config.json's EOS/pad
    # assignment.  Set these explicitly for unusual tokenizers; otherwise the
    # loader infers common EOS spellings and reuses EOS as padding.
    tokenizer_eos_token: str | None = None
    tokenizer_pad_token: str | None = None
    init_checkpoint: str | None = None
    # Which weights eval/mine/--init-checkpoint read.  "auto" follows the
    # checkpoint's record (best.pt marks "ema" when the average validated
    # better).  --resume always continues from the raw training weights.
    checkpoint_weights: Literal["auto", "raw", "ema"] = "auto"
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)

    wandb_project: str = "looped-depth-lm"
    wandb_group: str | None = None
    wandb_mode: Literal["online", "offline", "disabled"] = "disabled"
    wandb_run_id: str | None = None
    wandb_resume: bool | Literal["allow", "must", "never", "auto"] = False
    eval_limit: int | None = Field(default=None, gt=0)
    save_predictions: bool = True
    eval_temperature: float = Field(default=0.0, ge=0.0)

    mined_data_path: str = "data/mined_gsm8k.jsonl"
    mined_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    mine_limit: int = Field(default=1000, gt=0)
    mine_samples_per_prompt: int = Field(default=4, gt=0)
    mine_temperature: float = Field(default=0.7, gt=0.0)
    mine_top_p: float = Field(default=0.9, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate(self) -> "ExperimentConfig":
        if self.model.max_seq_len < self.data.seq_len:
            # Keep the model window and the packed sequence length coherent.
            object.__setattr__(self.model, "max_seq_len", self.data.seq_len)
        # Single source of truth for loss regularizers: the Trainer config.
        object.__setattr__(self.model, "label_smoothing", self.train.label_smoothing)
        object.__setattr__(self.model, "z_loss", self.train.z_loss)
        if self.train.phase == "sft" and self.init_checkpoint is None and not self.train.resume:
            LOGGER.warning("SFT without init_checkpoint starts from random weights")
        return self

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @classmethod
    def from_file(cls, path: str | Path) -> "ExperimentConfig":
        path = Path(path)
        raw = path.read_text(encoding="utf-8")
        if path.suffix in {".yaml", ".yml"}:
            if yaml is None:
                raise RuntimeError("PyYAML is required for YAML configs")
            data = yaml.safe_load(raw)
        elif path.suffix == ".json":
            data = json.loads(raw)
        else:
            raise ValueError(f"Unsupported config extension: {path.suffix}")
        return cls.model_validate(data)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch (including all CUDA devices).

    ``deterministic=True`` requests deterministic kernels.  Note that
    FlashAttention's backward pass is not bitwise deterministic, so enabling
    this can force slower math kernels; the trade-off is documented rather
    than hidden.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception as exc:  # pragma: no cover - platform dependent
            LOGGER.warning("Could not enable deterministic algorithms: %s", exc)


def configure_backends(tf32: bool = True) -> None:
    """Enable TF32 matmuls on Ampere+ and let SDPA choose its backend."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        torch.set_float32_matmul_precision("high" if tf32 else "highest")


def resolve_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_context(device: torch.device, precision: str):
    """Return an autocast context (or a null context for fp32).

    bf16 is supported on CPU and on Ampere+ GPUs and needs no gradient
    scaling.  fp16 is CUDA-only in this codebase and uses GradScaler.
    """
    if precision == "fp32":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    enabled = device.type == "cuda" or (device.type == "cpu" and precision == "bf16")
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled)


def make_grad_scaler(device: torch.device, precision: str):
    """GradScaler for fp16 CUDA; a disabled scaler elsewhere (no-op API)."""
    enabled = device.type == "cuda" and precision == "fp16"
    return torch.amp.GradScaler(device.type, enabled=enabled)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def fmt_int(n: float) -> str:
    for unit in ("", "K", "M", "B", "T"):
        if abs(n) < 1000:
            return f"{n:.2f}{unit}"
        n /= 1000
    return f"{n:.2f}P"


def clean_text(text: str) -> str:
    """Undo byte-level BPE display artifacts without destroying whitespace.

    The old code called ``.replace(" ", "")`` before parsing answers, which
    corrupts code, units, and multi-token numbers.  This helper only fixes the
    two byte-level markers and normalizes line endings.
    """
    return text.replace("Ġ", " ").replace("Ċ", "\n").replace("\r\n", "\n")


def sha256_file(path: str | Path) -> str | None:
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_torch_save(obj: Any, path: str | Path) -> None:
    """Write to a temporary file in the same directory, then replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def get_rng_state() -> dict[str, Any]:
    """Capture RNG state using only checkpoint-safe primitives.

    ``np.random.get_state`` contains an ndarray, which ``torch.load`` with
    ``weights_only=True`` may reject.  Store the array as a list and rebuild
    it in ``set_rng_state``.
    """
    np_name, np_keys, np_pos, np_has_gauss, np_cached = np.random.get_state()
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": {
            "name": np_name, "keys": np_keys.tolist(), "pos": int(np_pos),
            "has_gauss": int(np_has_gauss), "cached_gaussian": float(np_cached),
        },
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np_state = state["numpy"]
    if isinstance(np_state, dict):
        np.random.set_state((
            np_state["name"], np.asarray(np_state["keys"], dtype=np.uint32),
            np_state["pos"], np_state["has_gauss"], np_state["cached_gaussian"],
        ))
    else:  # backwards compatibility with old checkpoints
        np.random.set_state(np_state)
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def training_pass_plan(cfg: ModelConfig) -> dict[str, int]:
    """Block applications and LM-head applications in one training step.

    ``fwd_apps``: block applications in the forward pass (always all of them).
    ``bwd_apps``: block applications that are backpropagated.  ``heads``:
    LM-head (V x d) applications, forward and backward.  For the recursive
    model with last-only supervision, only the final depth has a head, and with
    truncated recurrence only the final outer step has a backward pass.
    """
    apps = cfg.block_applications
    if cfg.arch != "recursive":
        return {"fwd_apps": apps, "bwd_apps": apps, "heads": 1}
    per_step = cfg.n_layer * (cfg.max_z_steps + 1)
    if cfg.deep_supervision == "last" and not cfg.use_act:
        bwd = per_step if cfg.truncate_recurrence else apps
        return {"fwd_apps": apps, "bwd_apps": bwd, "heads": 1}
    return {"fwd_apps": apps, "bwd_apps": apps, "heads": cfg.max_y_steps}


def estimate_training_flops(cfg: ModelConfig, tokens: int) -> float:
    """Approximate training FLOPs per the 6N rule, adjusted for what runs.

    Forward costs 2 FLOPs per parameter-application; backward costs 4.  Block
    parameters are charged once per application, the LM head once per
    supervised depth, and the backward pass only for applications that are
    actually backpropagated (see ``training_pass_plan``).  Gradient
    checkpointing re-runs the backpropagated applications' forward.  For
    vanilla and simple-looped models this reduces to ``6 * N_eff * tokens``
    (Kaplan et al., 2020).  Attention's quadratic term is not included because
    it depends on sequence length.
    """
    d, hd, kv = cfg.d_model, cfg.head_dim, cfg.n_kv_head
    attn = d * d + 2 * d * kv * hd + d * d
    ffn = 3 * d * cfg.d_ff
    block = attn + ffn + 2 * d
    plan = training_pass_plan(cfg)
    head = cfg.vocab_size * d * plan["heads"]
    forward = 2.0 * (block * plan["fwd_apps"] + head)
    backward = 4.0 * (block * plan["bwd_apps"] + head)
    recompute = 2.0 * block * plan["bwd_apps"] if cfg.gradient_checkpointing else 0.0
    return (forward + backward + recompute) * tokens


def print_compute_report(cfg: ModelConfig) -> None:
    """Print parameter, application, FLOP, and cache accounting."""
    params = cfg.param_estimate
    apps = cfg.block_applications
    tokens = 1
    flops_per_token = estimate_training_flops(cfg, tokens)
    plan = training_pass_plan(cfg)
    cache_mb = cfg.kv_cache_bytes(cfg.max_seq_len, 1) / (1024**2)
    LOGGER.info("architecture        : %s", cfg.arch)
    LOGGER.info("unique blocks       : %d", cfg.unique_blocks)
    LOGGER.info("block applications  : %d per token", apps)
    LOGGER.info("backpropagated apps : %d  |  LM-head applications: %d",
                plan["bwd_apps"], plan["heads"])
    LOGGER.info("parameters (approx) : %s", fmt_int(params))
    LOGGER.info("training FLOPs/token: %s", fmt_int(flops_per_token))
    LOGGER.info("KV cache @ len %d  : %.1f MiB per sequence", cfg.max_seq_len, cache_mb)
    if cfg.arch == "recursive":
        LOGGER.info(
            "depth formula       : %d blocks * %d y-steps * (%d z-steps + 1)",
            cfg.n_layer, cfg.max_y_steps, cfg.max_z_steps,
        )


# ---------------------------------------------------------------------------
# Tokenizer and chat serialization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChatTemplate:
    """A minimal, explicit chat serialization.

    The same template is used for pretraining-style SFT data, evaluation
    prompts, and generation prompts.  The old code trained on ``"Assistant: "``
    but generated from ``"Assistant: \n"``; that distribution shift is a
    silent evaluation bug.
    """

    system_prefix: str = "System: "
    user_prefix: str = "User: "
    assistant_prefix: str = "Assistant: "
    turn_sep: str = "\n\n"


def _encode(tok: Any, text: str) -> list[int]:
    return list(tok.encode(text, add_special_tokens=False))


def validate_tokenizer(tok: Any) -> tuple[int, int, int]:
    """Return ``(vocab_size, pad_id, eos_id)`` after enforcing requirements."""
    if tok.eos_token_id is None:
        raise ValueError("Tokenizer must define an EOS token")
    if tok.pad_token_id is None:
        # Reuse EOS instead of adding a new vocabulary row: adding a pad token
        # silently changes vocab_size and invalidates pretrained checkpoints.
        tok.pad_token = tok.eos_token
    pad_id, eos_id = int(tok.pad_token_id), int(tok.eos_token_id)
    if pad_id == eos_id:
        LOGGER.warning("pad_token_id == eos_token_id; padding will be masked by loss_mask")
    return len(tok), pad_id, eos_id


def load_tokenizer(
    path: str | Path, fallback_gpt2: bool = False,
    eos_token: str | None = None, pad_token: str | None = None,
) -> Any:
    """Load a fast tokenizer from a tokenizer.json.

    ``fallback_gpt2`` exists for explicitly configured experiments only.  It is
    off by default: silently substituting GPT-2 after a typo in the tokenizer
    path changes the entire token distribution and invalidates comparison with
    earlier checkpoints.  EOS/pad are explicit when supplied; otherwise common
    EOS spellings are inferred because a bare tokenizer.json has no
    tokenizer_config.json to declare them.

    The original notebook embedded a Google Drive download and credentials.
    Those are environment concerns, not model code.  Pin the tokenizer file
    and record its SHA-256 in run metadata for reproducibility.
    """
    try:
        from transformers import AutoTokenizer, PreTrainedTokenizerFast
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "transformers is required for real tokenizers. Install it with "
            "`pip install transformers`, or run `--smoke-test` for the offline path."
        ) from exc

    path = Path(path)
    if path.exists():
        # Load the tokenizer exactly as trained; only fill special tokens if
        # they are absent.
        tok = PreTrainedTokenizerFast(tokenizer_file=str(path))
        vocab = tok.get_vocab()
        if eos_token and eos_token not in vocab:
            raise ValueError(f"--eos-token {eos_token!r} is not in {path}'s vocabulary")
        if pad_token and pad_token not in vocab:
            raise ValueError(f"--pad-token {pad_token!r} is not in {path}'s vocabulary")
        if eos_token:
            tok.eos_token = eos_token
        if pad_token:
            tok.pad_token = pad_token
        if tok.eos_token_id is None:
            vocab = tok.get_vocab()
            for candidate in (
                "<|endoftext|>", "<|end_of_text|>", "</s>", "<eos>",
                "<|im_end|>", "<｜end▁of▁sentence｜>",
            ):
                if candidate in vocab:
                    tok.eos_token = candidate
                    LOGGER.info("Inferred EOS token %r", candidate)
                    break
        if tok.eos_token_id is None:
            raise ValueError(
                f"Tokenizer {path} has no EOS token. Pass --eos-token TOKEN "
                "(a token present in its vocabulary)."
            )
    elif fallback_gpt2:
        LOGGER.warning("Tokenizer %s not found; falling back to GPT-2 (explicit only)", path)
        tok = AutoTokenizer.from_pretrained("gpt2", use_fast=True)
        tok.pad_token = tok.eos_token
    else:
        raise FileNotFoundError(
            f"Tokenizer not found: {path}. Download the tokenizer.json used to "
            "train the model; do not substitute a different tokenizer."
        )
    validate_tokenizer(tok)
    return tok


def encode_prompt(
    messages: Sequence[dict[str, str]],
    tokenizer: Any,
    template: ChatTemplate = ChatTemplate(),
) -> list[int]:
    """Tokenize system/user turns and prior assistant turns, ending at the
    assistant header.  This is the exact prefix used by ``encode_chat``."""
    ids: list[int] = []
    eos = int(tokenizer.eos_token_id)
    for msg in messages:
        role, content = msg["role"], str(msg["content"])
        if role == "system":
            ids += _encode(tokenizer, template.system_prefix + content + template.turn_sep)
        elif role == "user":
            ids += _encode(tokenizer, template.user_prefix + content + template.turn_sep)
        elif role == "assistant":
            ids += _encode(tokenizer, template.assistant_prefix + content)
            ids.append(eos)
        else:
            raise ValueError(f"Unknown role: {role}")
    ids += _encode(tokenizer, template.assistant_prefix)
    return ids


def encode_chat(
    messages: Sequence[dict[str, str]],
    tokenizer: Any,
    template: ChatTemplate = ChatTemplate(),
) -> tuple[list[int], list[int]]:
    """Segment-wise SFT encoding with an exact assistant-token loss mask.

    Returns ``(input_ids, loss_mask)`` where every assistant body token and
    the terminal EOS are supervised.  Segment-wise tokenization avoids the
    offset-mapping pitfall in the old code: special tokens have zero-width
    offsets, so the EOS was never masked and the model never learned to stop.
    """
    ids: list[int] = []
    mask: list[int] = []
    eos = int(tokenizer.eos_token_id)

    for msg in messages:
        role, content = msg["role"], str(msg["content"])
        if role == "system":
            piece = _encode(tokenizer, template.system_prefix + content + template.turn_sep)
            ids += piece
            mask += [0] * len(piece)
        elif role == "user":
            piece = _encode(tokenizer, template.user_prefix + content + template.turn_sep)
            ids += piece
            mask += [0] * len(piece)
        elif role == "assistant":
            prefix = _encode(tokenizer, template.assistant_prefix)
            body = _encode(tokenizer, content)
            ids += prefix + body + [eos]
            mask += [0] * len(prefix) + [1] * (len(body) + 1)
        else:
            raise ValueError(f"Unknown role: {role}")
    return ids, mask


def decode_tokens(tokenizer: Any, ids: Sequence[int]) -> str:
    return clean_text(tokenizer.decode(list(ids), skip_special_tokens=True))


# ---------------------------------------------------------------------------
# Transformer primitives
# ---------------------------------------------------------------------------

try:
    import inspect

    _SDPA_SUPPORTS_GQA = "enable_gqa" in inspect.signature(
        F.scaled_dot_product_attention
    ).parameters
except Exception:  # pragma: no cover
    _SDPA_SUPPORTS_GQA = False


def precompute_rope(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos/sin tables for interleaved RoPE.

    Frequencies are ``theta^{-2i/d}`` for ``i < d/2``.  The tables are kept in
    float32 for numerical stability and cast per call.
    """
    if head_dim % 2 != 0:
        raise ValueError("RoPE requires an even head_dim")
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)  # [S, D/2]
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate interleaved pairs of ``x`` of shape ``[B, L, H, D]``.

    ``cos``/``sin`` are ``[B, L, D/2]`` or broadcastable ``[1, L, D/2]``.
    The operation is orthogonal, so ``||apply_rope(x)||_2 == ||x||_2``.
    """
    xf = x.float()
    x1, x2 = xf[..., 0::2], xf[..., 1::2]
    c = cos[:, :, None, :].float()
    s = sin[:, :, None, :].float()
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2).to(dtype=x.dtype)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand ``[B, H_kv, L, D]`` to ``[B, H_kv*n_rep, L, D]`` for MHA fallback."""
    if n_rep == 1:
        return x
    b, h, l, d = x.shape
    return x[:, :, None].expand(b, h, n_rep, l, d).reshape(b, h * n_rep, l, d)


class RMSNorm(nn.Module):
    """Root-mean-square normalization (Zhang & Sennrich, 2019).

    Computed in float32 for stability, returned in the input dtype.  The old
    implementation multiplied by a float32 gain after casting to fp16, which
    silently promoted the residual stream to float32 and defeated autocast.
    """

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(dtype=x.dtype)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward: ``W3(SiLU(W1 x) * W2 x)`` (Shazeer, 2020)."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)  # gate
        self.w2 = nn.Linear(d_model, d_ff, bias=False)  # up
        self.w3 = nn.Linear(d_ff, d_model, bias=False)  # down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


@dataclass
class KVCache:
    """Key/value cache keyed by an arbitrary hashable path.

    A recursive model needs one cache per (outer step, inner step, layer);
    a looped model per (pass, layer); a vanilla model per layer.  Storing the
    post-RoPE keys is correct because each cached position keeps its absolute
    rotation; the new query/key use the same absolute position ids.
    """

    store: dict[Any, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)

    def get(self, key: Any) -> tuple[torch.Tensor, torch.Tensor] | None:
        return self.store.get(key)

    def set(self, key: Any, k: torch.Tensor, v: torch.Tensor) -> None:
        self.store[key] = (k, v)

    def clear(self) -> None:
        self.store.clear()

    def __len__(self) -> int:
        return len(self.store)


class Attention(nn.Module):
    """Causal grouped-query attention with optional KV cache.

    Shapes: input ``[B, L, D]``; queries ``[B, H, L, Dh]``; keys/values
    ``[B, H_kv, L, Dh]``.  SDPA applies the ``1/sqrt(Dh)`` scale internally.
    With ``qk_norm`` the head vectors have unit RMS (L2 norm ``sqrt(Dh)``, not
    1) before their gains, so that scale is still the right one.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.n_rep = self.n_head // self.n_kv_head
        self.head_dim = cfg.head_dim
        self.dropout = cfg.attention_dropout

        self.q_proj = nn.Linear(cfg.d_model, self.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_head * self.head_dim, cfg.d_model, bias=False)
        # nn.Identity has no parameters, so qk_norm=False adds no state.
        self.q_norm = RMSNorm(self.head_dim) if cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if cfg.qk_norm else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cache: KVCache | None = None,
        cache_key: Any = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        b, seq, _ = x.shape
        q = self.q_proj(x).view(b, seq, self.n_head, self.head_dim)
        k = self.k_proj(x).view(b, seq, self.n_kv_head, self.head_dim)
        v = self.v_proj(x).view(b, seq, self.n_kv_head, self.head_dim)

        # Normalize, then rotate (see the module docstring).  Both norms act on
        # one token at a time, so cached keys never need to be renormalized.
        q = apply_rope(self.q_norm(q), cos, sin).transpose(1, 2)
        k = apply_rope(self.k_norm(k), cos, sin).transpose(1, 2)
        v = v.transpose(1, 2)

        past_len = 0
        if use_cache and cache is not None:
            past = cache.get(cache_key)
            if past is not None:
                past_k, past_v = past
                past_len = past_k.shape[2]
                k = torch.cat((past_k, k), dim=2)
                v = torch.cat((past_v, v), dim=2)
            cache.set(cache_key, k, v)

        attn_mask = None
        if attention_mask is not None:
            key_valid = attention_mask[:, None, None, :].bool()
            if seq > 1:
                # Bottom-right aligned causal mask for prefill with/without cache.
                causal = torch.ones(seq, past_len + seq, dtype=torch.bool, device=x.device)
                causal = causal.tril(diagonal=past_len)
                attn_mask = key_valid & causal[None, None, :, :]
            else:
                attn_mask = key_valid
            is_causal = False
        else:
            if seq > 1 and past_len > 0:
                raise ValueError("Chunked prefill with a cache requires attention_mask")
            is_causal = seq > 1 and past_len == 0

        if _SDPA_SUPPORTS_GQA and self.n_rep > 1:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=is_causal,
                dropout_p=self.dropout if self.training else 0.0, enable_gqa=True,
            )
        else:
            k = repeat_kv(k, self.n_rep)
            v = repeat_kv(v, self.n_rep)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=is_causal,
                dropout_p=self.dropout if self.training else 0.0,
            )

        out = out.transpose(1, 2).contiguous().view(b, seq, self.d_model)
        return self.o_proj(out)


class TransformerBlock(nn.Module):
    """Pre-norm transformer block used by every architecture."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn = Attention(cfg)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff)
        self.norm1 = RMSNorm(cfg.d_model)
        self.norm2 = RMSNorm(cfg.d_model)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cache: KVCache | None = None,
        cache_key_prefix: Any = None,
        layer_idx: int = 0,
        use_cache: bool = False,
    ) -> torch.Tensor:
        key = (cache_key_prefix, layer_idx) if cache_key_prefix is not None else layer_idx
        x = x + self.resid_dropout(
            self.attn(self.norm1(x), cos, sin, attention_mask, cache, key, use_cache)
        )
        x = x + self.resid_dropout(self.ffn(self.norm2(x)))
        return x


@dataclass
class ModelOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor | None = None,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Token-level CE with an exact mask, returning ``(sum, count, per_token)``.

    ``loss_mask`` is multiplicative and should be 0 for prompt/padding tokens.
    The count is clamped to 1 to avoid division by zero; callers still skip
    fully masked batches.
    """
    vocab = logits.shape[-1]
    per_token = F.cross_entropy(
        logits.reshape(-1, vocab),
        targets.reshape(-1),
        ignore_index=ignore_index,
        reduction="none",
        label_smoothing=label_smoothing,
    ).view_as(targets)
    valid = (targets != ignore_index).to(per_token.dtype)
    if loss_mask is not None:
        valid = valid * loss_mask.to(per_token.dtype)
    loss_sum = (per_token * valid).sum()
    if z_loss > 0.0:
        log_z = torch.logsumexp(logits.float(), dim=-1)
        loss_sum = loss_sum + z_loss * ((log_z.pow(2) * valid).sum())
    return loss_sum, valid.sum().clamp(min=1.0), per_token


def deep_supervision_loss(
    step_logits: Sequence[torch.Tensor],
    targets: torch.Tensor,
    loss_mask: torch.Tensor | None,
    ignore_index: int,
    mode: str = "uniform",
    label_smoothing: float = 0.0,
    z_loss: float = 0.0,
    token_weights: Sequence[torch.Tensor] | None = None,
    ponder: torch.Tensor | None = None,
    mean_steps: float | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Combine per-depth cross-entropies into one scalar objective.

    * ``uniform``: mean of per-depth losses (deep supervision).
    * ``last``: final-depth loss only (the standard looped-model objective).
    * ``decay``: exponentially decaying weights favouring later depths.
    * ``token_weights``: per-token ACT halting weights; overrides ``mode``.

    The weights are host-side floats.  A depth whose weight is exactly zero is
    NOT part of the objective: it is scored under ``no_grad`` on detached
    logits for diagnostics only.  The earlier implementation multiplied such
    depths by a zero tensor, which (a) kept their whole graph alive and ran its
    backward pass on zero gradients, and (b) turned an inf/NaN loss at an
    ignored depth into a NaN total and NaN gradients (0 * inf = NaN).

    Diagnostics expose the unweighted per-depth *plain* NLL (no label smoothing
    or z-loss) for every depth supplied, and the final-depth NLL, which is the
    quantity used for perplexity.  ``exp(mean over depths)`` is not a
    distribution's perplexity.
    """
    if mode not in ("uniform", "last", "decay"):
        raise ValueError(f"Unknown deep-supervision mode: {mode!r}")
    depth = len(step_logits)
    if depth == 0:
        raise ValueError("deep_supervision_loss needs at least one depth")
    b, seq, vocab = step_logits[0].shape
    valid = (targets != ignore_index).to(torch.float32)
    if loss_mask is not None:
        valid = valid * loss_mask.to(torch.float32)
    n_valid = valid.sum().clamp(min=1.0)

    weights: list[float] | None
    if token_weights is not None:
        weights = None  # ACT: every depth is trained, weighted per token
    elif mode == "last":
        weights = [0.0] * (depth - 1) + [1.0]
    elif mode == "decay":
        raw = [0.5 ** (depth - 1 - i) for i in range(depth)]
        weights = [r / sum(raw) for r in raw]
    else:
        weights = [1.0 / depth] * depth
    trained = [True] * depth if weights is None else [w > 0.0 for w in weights]

    regularized = label_smoothing > 0.0 or z_loss > 0.0
    flat_targets = targets.reshape(-1)
    train_ce: dict[int, torch.Tensor] = {}
    plain_step_list: list[torch.Tensor] = []
    plain_ce = None
    for i, logits in enumerate(step_logits):
        flat_logits = logits.reshape(-1, vocab)
        if regularized or not trained[i]:
            # Plain NLL for diagnostics never needs a graph.
            with torch.no_grad():
                plain_ce = F.cross_entropy(
                    flat_logits.detach(), flat_targets, ignore_index=ignore_index,
                    reduction="none", label_smoothing=0.0,
                ).view(b, seq)
        if trained[i]:
            if regularized:
                ce = F.cross_entropy(
                    flat_logits, flat_targets, ignore_index=ignore_index,
                    reduction="none", label_smoothing=label_smoothing,
                ).view(b, seq)
                if z_loss > 0.0:
                    log_z = torch.logsumexp(logits.float(), dim=-1)
                    ce = ce + z_loss * log_z.pow(2)
            else:
                ce = F.cross_entropy(
                    flat_logits, flat_targets, ignore_index=ignore_index,
                    reduction="none", label_smoothing=0.0,
                ).view(b, seq)
                plain_ce = ce.detach()
            train_ce[i] = ce
        plain_step_list.append((plain_ce * valid).sum() / n_valid)
    plain_step_losses = torch.stack(plain_step_list).detach()

    if token_weights is not None:
        cce = sum(
            ((train_ce[i] * w * valid).sum() for i, w in enumerate(token_weights)),
            start=torch.zeros((), device=targets.device),
        ) / n_valid
        total = cce + (ponder if ponder is not None else 0.0)
    else:
        idx = [i for i in range(depth) if trained[i]]
        train_losses = torch.stack([(train_ce[i] * valid).sum() / n_valid for i in idx])
        w = torch.tensor([weights[i] for i in idx], dtype=torch.float32,
                         device=targets.device)
        cce = (w * train_losses).sum()
        total = cce

    diagnostics = {
        "cce": cce.detach(),
        # Diagnostics and validation/perplexity are always unsmoothed NLL;
        # label smoothing and z-loss only enter the training objective above.
        "final_cce": plain_step_losses[-1],
        "final_cce_sum": (plain_ce * valid).sum().detach(),
        "cce_sum": (cce * n_valid).detach(),
        "n_valid": n_valid.detach(),
        "step_losses": plain_step_losses,
        "mean_steps": float(mean_steps if mean_steps is not None else depth),
    }
    return total, diagnostics


def sample_next_token(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    min_p: float | None = None,
    repetition_penalty: float | None = None,
) -> torch.Tensor:
    """Sample one token per row with standard, documented filter order.

    Repetition penalty (Keskar et al., 2019) is applied to *all* rows; the
    old implementation only modified row 0.  Filters are applied in the order
    repetition -> temperature -> top-k -> nucleus -> min-p.  A greedy path is
    used when ``temperature <= 0``.  If filtering removes every token, the
    unfiltered argmax is returned instead of producing NaNs.
    """
    raw = logits.float().clone()
    bsz = raw.shape[0]

    if repetition_penalty is not None and repetition_penalty > 1.0:
        for i in range(bsz):
            used = torch.unique(input_ids[i])
            vals = raw[i, used]
            raw[i, used] = torch.where(
                vals < 0, vals * repetition_penalty, vals / repetition_penalty
            )

    if temperature <= 0.0:
        return raw.argmax(dim=-1, keepdim=True)

    raw = raw / temperature

    if top_k is not None and top_k > 0:
        k = min(int(top_k), raw.shape[-1])
        threshold = torch.topk(raw, k, dim=-1).values[:, -1:]
        raw = raw.masked_fill(raw < threshold, float("-inf"))

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(raw, dim=-1, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative = probs.cumsum(dim=-1)
        remove = cumulative > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        raw = torch.full_like(raw, float("-inf")).scatter(1, sorted_idx, sorted_logits)

    if min_p is not None and min_p > 0.0:
        probs = F.softmax(raw, dim=-1)
        threshold = probs.max(dim=-1, keepdim=True).values * min_p
        raw = raw.masked_fill(probs < threshold, float("-inf"))

    probs = F.softmax(raw, dim=-1)
    if not torch.isfinite(probs).all() or probs.sum(dim=-1).min() <= 0:
        return logits.float().argmax(dim=-1, keepdim=True)
    return torch.multinomial(probs, num_samples=1)


class BaseLM(nn.Module):
    """Shared embedding, RoPE, output head, loss, and generation machinery."""

    def __init__(self, cfg: ModelConfig, pad_token_id: int):
        super().__init__()
        self.config = cfg
        self.pad_token_id = int(pad_token_id)
        if not 0 <= self.pad_token_id < cfg.vocab_size:
            raise ValueError("pad_token_id must be inside the vocabulary")

        # Do not pass padding_idx here.  When the tokenizer has no pad token we
        # reuse EOS as padding; zeroing that row would also freeze the EOS
        # input/output embedding (tied weights), so the model could not learn
        # to stop.  Padding is excluded by the attention and loss masks.
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)
        cos, sin = precompute_rope(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.norm_out = RMSNorm(cfg.d_model)
        self.lm_head: nn.Linear | None = None
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.gradient_checkpointing = cfg.gradient_checkpointing

    def _cos_sin(
        self, seq_len: int, position_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids is None:
            return self.rope_cos[:seq_len].unsqueeze(0), self.rope_sin[:seq_len].unsqueeze(0)
        if int(position_ids.max()) >= self.config.max_seq_len:
            raise ValueError("position_ids exceed max_seq_len")
        return self.rope_cos[position_ids], self.rope_sin[position_ids]

    def _logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            return F.linear(hidden, self.embed.weight)
        return self.lm_head(hidden)

    def _run_block(
        self,
        block: TransformerBlock,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None,
        cache: KVCache | None,
        prefix: Any,
        layer_idx: int,
        use_cache: bool,
    ) -> torch.Tensor:
        if self.gradient_checkpointing and self.training and not use_cache:
            def fn(inp: torch.Tensor) -> torch.Tensor:
                return block(inp, cos, sin, attention_mask, None, prefix, layer_idx, False)

            return activation_checkpoint(fn, x, use_reentrant=False)
        return block(x, cos, sin, attention_mask, cache, prefix, layer_idx, use_cache)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        use_cache: bool = False,
        cache: KVCache | None = None,
    ) -> ModelOutput:  # pragma: no cover - abstract
        raise NotImplementedError

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        eos_id: int | None = None,
        pad_id: int | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        min_p: float | None = None,
        repetition_penalty: float | None = None,
        attention_mask: torch.Tensor | None = None,
        num_return_sequences: int = 1,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Autoregressive decoding with a per-step KV cache.

        The prompt is prefilled once; each new token costs one pass through the
        recurrence (or through the looped/vanilla stack).  Generation stops at
        EOS for each row and at ``max_seq_len`` globally; it never crops the
        context and restarts positions at zero (the old code did, which changes
        RoPE's absolute positions).
        """
        was_training = self.training
        self.eval()
        try:
            input_ids = input_ids.long()
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
            else:
                attention_mask = attention_mask.to(device=input_ids.device, dtype=torch.long)
            if num_return_sequences > 1:
                input_ids = input_ids.repeat_interleave(num_return_sequences, dim=0)
                attention_mask = attention_mask.repeat_interleave(num_return_sequences, dim=0)

            bsz, prompt_len = input_ids.shape
            if prompt_len >= self.config.max_seq_len:
                return input_ids
            max_length = min(
                self.config.max_seq_len, prompt_len + max(0, int(max_new_tokens))
            )
            pad_id = self.pad_token_id if pad_id is None else int(pad_id)

            cache = KVCache() if use_cache else None
            position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)

            out = self(
                input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=use_cache,
                cache=cache,
            )
            next_logits = out.logits[:, -1, :]
            finished = torch.zeros(bsz, dtype=torch.bool, device=input_ids.device)

            for _ in range(max_length - prompt_len):
                sampled = sample_next_token(
                    next_logits, input_ids, temperature, top_k, top_p, min_p,
                    repetition_penalty,
                )
                # Rows that already emitted EOS receive padding, not new
                # samples; the EOS itself is appended exactly once below.
                if finished.any():
                    sampled = torch.where(
                        finished[:, None],
                        torch.full_like(sampled, pad_id),
                        sampled,
                    )
                input_ids = torch.cat((input_ids, sampled), dim=1)
                attention_mask = torch.cat(
                    (attention_mask, torch.ones_like(sampled)), dim=1
                )
                if eos_id is not None:
                    finished = finished | (sampled.squeeze(-1) == int(eos_id))
                if finished.all() or input_ids.shape[1] >= max_length:
                    break

                if use_cache:
                    position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)[:, -1:]
                    step_input = input_ids[:, -1:]
                else:
                    # Without a cache, re-feed the whole prefix; feeding only
                    # the last token would make it attend to itself alone.
                    position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)
                    step_input = input_ids
                out = self(
                    step_input,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=use_cache,
                    cache=cache,
                )
                next_logits = out.logits[:, -1, :]
            return input_ids
        finally:
            self.train(was_training)


class VanillaLM(BaseLM):
    """Standard decoder: ``n_layer`` independently parameterized blocks."""

    def __init__(self, cfg: ModelConfig, pad_token_id: int):
        super().__init__(cfg, pad_token_id)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])

    def forward(self, input_ids, targets=None, loss_mask=None, attention_mask=None,
                position_ids=None, use_cache=False, cache=None) -> ModelOutput:
        hidden = self.dropout(self.embed(input_ids))
        cos, sin = self._cos_sin(input_ids.shape[1], position_ids)
        for idx, block in enumerate(self.blocks):
            hidden = self._run_block(
                block, hidden, cos, sin, attention_mask, cache, "vanilla", idx, use_cache
            )
        logits = self._logits(self.norm_out(hidden))
        if targets is None:
            return ModelOutput(logits=logits, loss=None, diagnostics={})
        loss, diag = deep_supervision_loss(
            [logits], targets, loss_mask, -100,
            mode="last", label_smoothing=self.config.label_smoothing,
            z_loss=self.config.z_loss,
        )
        return ModelOutput(logits=logits, loss=loss, diagnostics=diag)


class SimpleLoopedLM(BaseLM):
    """``n_layer`` unique blocks applied ``n_passes`` times (weight sharing)."""

    def __init__(self, cfg: ModelConfig, pad_token_id: int):
        super().__init__(cfg, pad_token_id)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])

    def forward(self, input_ids, targets=None, loss_mask=None, attention_mask=None,
                position_ids=None, use_cache=False, cache=None) -> ModelOutput:
        hidden = self.dropout(self.embed(input_ids))
        cos, sin = self._cos_sin(input_ids.shape[1], position_ids)
        for p in range(self.config.n_passes):
            for idx, block in enumerate(self.blocks):
                hidden = self._run_block(
                    block, hidden, cos, sin, attention_mask, cache,
                    ("pass", p), idx, use_cache,
                )
        logits = self._logits(self.norm_out(hidden))
        if targets is None:
            return ModelOutput(logits=logits, loss=None, diagnostics={})
        loss, diag = deep_supervision_loss(
            [logits], targets, loss_mask, -100,
            mode="last", label_smoothing=self.config.label_smoothing,
            z_loss=self.config.z_loss,
        )
        return ModelOutput(logits=logits, loss=loss, diagnostics=diag)


class RecursiveLM(BaseLM):
    """Two-timescale coupled recurrence with shared blocks.

    For each outer step ``t``: update ``z`` exactly ``max_z_steps`` times with
    injection ``y + x``, then update ``y`` once with injection ``z``.  All
    updates reuse the same ``n_layer`` blocks.  The model is finite-depth and
    does not solve a fixed point; see the module docstring.
    """

    # With ``deep_supervision="last"`` only the final outer step is in the loss.
    # Training then skips the LM head at earlier depths and, with
    # ``truncate_recurrence``, runs the earlier steps under no_grad (no graph, no
    # backward).  Both are exact: the loss and every parameter gradient are
    # identical to the full computation.  Set False to reproduce the full
    # compute path (used by the self-tests as the reference).
    fast_last_step: bool = True

    def __init__(self, cfg: ModelConfig, pad_token_id: int):
        super().__init__(cfg, pad_token_id)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        # Bound the residual stream.  Without these norms, repeatedly adding
        # y/z into the next block application grows RMS linearly with depth
        # (~1 -> 500 after 128 applications), so the 0.02-std embedding is
        # swamped and input conditioning is lost.
        self.input_norm = RMSNorm(cfg.d_model)
        self.state_norm = RMSNorm(cfg.d_model)
        self.halt_head: nn.Linear | None = None
        if cfg.use_act:
            self.halt_head = nn.Linear(cfg.d_model, 1, bias=True)

    # NOTE: do not name this ``_apply``: nn.Module._apply is the hook used by
    # .to(), .cuda(), .float(), and .half().  Shadowing it breaks device moves
    # with a confusing TypeError.
    def _apply_blocks(
        self, hidden: torch.Tensor, injection: torch.Tensor, cos: torch.Tensor,
        sin: torch.Tensor, attention_mask: torch.Tensor | None,
        cache: KVCache | None, prefix: Any, use_cache: bool,
    ) -> torch.Tensor:
        # Re-normalize once per block application so the recurrence is bounded
        # and the injected input remains comparable to the state.
        hidden = self.state_norm(hidden + injection)
        for idx, block in enumerate(self.blocks):
            hidden = self._run_block(
                block, hidden, cos, sin, attention_mask, cache, prefix, idx, use_cache
            )
        return hidden

    def forward(self, input_ids, targets=None, loss_mask=None, attention_mask=None,
                position_ids=None, use_cache=False, cache=None) -> ModelOutput:
        cfg = self.config
        x = self.input_norm(self.dropout(self.embed(input_ids)))
        cos, sin = self._cos_sin(input_ids.shape[1], position_ids)
        y = torch.zeros_like(x)
        z = torch.zeros_like(x)

        step_logits: list[torch.Tensor] = []
        act_weights: list[torch.Tensor] = []
        cumulative = torch.zeros(input_ids.shape, device=input_ids.device, dtype=torch.float32)
        y_rms: list[torch.Tensor] = []
        ponder: torch.Tensor | None = None

        if cfg.use_act and targets is not None:
            valid = (targets != -100).to(torch.float32)
            if loss_mask is not None:
                valid = valid * loss_mask.to(torch.float32)
            ponder = torch.zeros((), device=input_ids.device)

        steps = cfg.max_y_steps
        # A backward pass will follow only when gradients are enabled in train mode.
        # Evaluation keeps every depth so per-depth NLL diagnostics stay available.
        training_like = self.training and torch.is_grad_enabled()
        last_only = (
            self.fast_last_step and training_like and targets is not None
            and cfg.deep_supervision == "last" and not cfg.use_act
        )
        # First outer step whose computation must be recorded for backward.  With
        # last-only supervision and truncated recurrence, earlier steps cannot
        # receive gradient at all (their state is detached), so they run no_grad.
        graph_from = steps - 1 if (last_only and cfg.truncate_recurrence) else 0

        for step in range(steps):
            # Truncated BPTT: each outer step is independent in the backward
            # graph, but all forward states still propagate.  This is a
            # memory/compute trade-off, not a different forward function.
            if cfg.truncate_recurrence and self.training and step > 0:
                y = y.detach()
                z = z.detach()

            graph_ctx = contextlib.nullcontext() if step >= graph_from else torch.no_grad()
            with graph_ctx:
                for inner in range(cfg.max_z_steps):
                    z = self._apply_blocks(
                        z, y + x, cos, sin, attention_mask, cache,
                        ("y", step, "z", inner), use_cache,
                    )
                y = self._apply_blocks(
                    y, z, cos, sin, attention_mask, cache,
                    ("y", step, "z", cfg.max_z_steps), use_cache,
                )
            if targets is not None:
                y_rms.append(y.float().pow(2).mean().sqrt().detach())

            # Training needs every supervised depth; ACT inference needs them
            # all for the halting mixture.  Plain inference and last-only
            # training need just the final depth, so the (V x d) LM head and
            # the logits tensor are skipped at every other depth.
            needs_logits = (targets is not None or cfg.use_act) and (
                not last_only or step == steps - 1
            )
            normed = self.norm_out(y) if (needs_logits or self.halt_head is not None) else None
            if needs_logits:
                step_logits.append(self._logits(normed))

            if self.halt_head is not None:
                p = torch.sigmoid(self.halt_head(normed).squeeze(-1))
                remain = (1.0 - cumulative).clamp(min=0.0)
                w = remain if step == cfg.max_y_steps - 1 else torch.minimum(p, remain)
                cumulative = cumulative + w
                act_weights.append(w)
                if targets is not None:
                    # ACT ponder cost is the expected halting depth
                    # sum_t (t+1) * w_t, differentiable through w.  The old
                    # code summed raw p_t for t<T-1, which is not a depth.
                    d_t = ((step + 1) * w * valid).sum() / valid.sum().clamp(min=1.0)
                    ponder = ponder + d_t

        if targets is None:
            if cfg.use_act and act_weights:
                # ACT defines a distribution over halting steps.  Mix the
                # per-step *probabilities*, not logits: a weighted sum of
                # logits is not the distribution implied by those weights.
                stacked_logits = torch.stack(step_logits, dim=0).float()
                stacked_probs = torch.softmax(stacked_logits, dim=-1)
                weights = torch.stack(act_weights, dim=0).unsqueeze(-1)
                mixed = (weights * stacked_probs).sum(dim=0)
                logits = torch.log(mixed.clamp_min(1e-12)).to(step_logits[-1].dtype)
            else:
                logits = self._logits(self.norm_out(y))
            return ModelOutput(logits=logits, loss=None, diagnostics={})

        token_weights = act_weights if cfg.use_act else None
        if cfg.use_act and ponder is not None:
            expected_depth = float(ponder.detach().item())
            ponder_scaled = cfg.act_tau * ponder
        else:
            expected_depth = float(cfg.max_y_steps)
            ponder_scaled = None
        loss, diag = deep_supervision_loss(
            step_logits, targets, loss_mask, -100,
            mode=cfg.deep_supervision,
            label_smoothing=cfg.label_smoothing,
            z_loss=cfg.z_loss,
            token_weights=token_weights,
            ponder=ponder_scaled,
            mean_steps=expected_depth,
        )
        diag["ponder"] = float(ponder_scaled.item()) if ponder_scaled is not None else 0.0
        diag["expected_depth"] = expected_depth
        diag["y_rms"] = torch.stack(y_rms) if y_rms else torch.empty(0)
        return ModelOutput(logits=step_logits[-1], loss=loss, diagnostics=diag)


def init_model_weights(model: BaseLM, cfg: ModelConfig) -> None:
    """GPT-2-style normal init with residual-output scaling.

    The old global initializer overwrote the halting head's deliberately
    negative bias with zeros.  Here the halting head is initialized *after*
    the generic pass, and residual projections are scaled by
    ``1/sqrt(2 * n_layer)`` to keep the residual stream variance stable.
    """
    scale = cfg.residual_init_scale or (1.0 / math.sqrt(2.0 * max(1, cfg.n_layer)))
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
            if name.endswith("o_proj") or name.endswith("w3"):
                with torch.no_grad():
                    module.weight.mul_(scale)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    halt_head = getattr(model, "halt_head", None)
    if halt_head is not None:
        nn.init.zeros_(halt_head.weight)
        nn.init.constant_(halt_head.bias, -1.0)


def build_model(cfg: ModelConfig, pad_token_id: int) -> BaseLM:
    """Construct and initialize one of the three architectures."""
    if cfg.arch == "vanilla":
        model: BaseLM = VanillaLM(cfg, pad_token_id)
    elif cfg.arch == "simplelooped":
        model = SimpleLoopedLM(cfg, pad_token_id)
    elif cfg.arch == "recursive":
        model = RecursiveLM(cfg, pad_token_id)
    else:  # pragma: no cover - Literal already constrains this
        raise ValueError(f"Unknown architecture: {cfg.arch}")
    init_model_weights(model, cfg)
    total, trainable = count_parameters(model)
    LOGGER.info(
        "Built %s: %s parameters (%s trainable), %d block applications/token",
        cfg.arch, fmt_int(total), fmt_int(trainable), cfg.block_applications,
    )
    return model


# ---------------------------------------------------------------------------
# Data sources and streaming pipeline
# ---------------------------------------------------------------------------

ChatMessages = list[dict[str, str]]
SourceFactory = Callable[..., Iterator[Any]]


@dataclass(frozen=True)
class DatasetSpec:
    """A named, weighted source of text or chat messages.

    ``factory(split, revision, shard_id, num_shards, seed)`` must return an
    iterator.  Hugging Face streaming datasets are sharded with ``.shard`` so
    that DataLoader workers and DDP ranks see disjoint examples.  The old code
    replicated the entire stream in every worker, silently duplicating data.
    """

    name: str
    factory: SourceFactory
    weight: float
    kind: Literal["text", "chat"]
    revision: str | None = None


def _iter_hf_rows(dataset: Any, batch_size: int = 64) -> Iterator[dict[str, Any]]:
    """Iterate rows of a streaming HF dataset without PyTorch's worker sharding.

    ``datasets.IterableDataset.__iter__`` calls ``_iter_pytorch`` whenever it
    is consumed inside a PyTorch DataLoader worker, splitting its source shards
    *again* by worker id.  Since ``TokenMixture`` already assigned a shard via
    ``_shard``, that second split drops/duplicates shards and logs "Too many
    dataloader workers".  ``IterableDataset.iter(batch_size=...)`` walks the
    examples iterable directly and bypasses the worker split.
    """
    if not hasattr(dataset, "iter"):
        yield from dataset
        return
    for batch in dataset.iter(batch_size=batch_size):
        columns = list(batch)
        if not columns:
            continue
        n = len(batch[columns[0]])
        for i in range(n):
            yield {column: batch[column][i] for column in columns}


def _shard(
    stream: Any, shard_id: int, num_shards: int,
    iterate: Callable[[Any], Iterable[Any]] | None = None,
) -> Iterable[Any]:
    """Shard a stream across workers/ranks.

    ``IterableDataset.shard`` partitions *source shards* (usually dataset files),
    not rows, and requires ``dataset.num_shards >= num_shards``.  With fewer
    source shards it returns the whole stream for some shard indices and raises
    ``IndexError`` from ``_merge_gen_kwargs([])`` for the rest.  Use it only when
    there are enough source shards; otherwise fall back to deterministic
    element-level round-robin so every worker still gets a disjoint, balanced
    share (e.g. datasets stored as one parquet file).

    ``iterate`` lets Hugging Face factories pass :func:`_iter_hf_rows` so the
    result bypasses HF's automatic DataLoader-worker reshading.
    """
    rows = iterate or iter
    if num_shards <= 1:
        return rows(stream)
    if hasattr(stream, "shard"):
        source_shards = getattr(stream, "num_shards", None)
        if isinstance(source_shards, int) and source_shards >= num_shards:
            try:
                return rows(stream.shard(num_shards=num_shards, index=shard_id))
            except (IndexError, ValueError) as exc:
                LOGGER.debug("IterableDataset.shard failed (%s); using example-level round-robin", exc)
        else:
            LOGGER.debug(
                "Sharding at the example level: %s has %s source shard(s) < %d requested",
                type(stream).__name__, source_shards, num_shards,
            )
    return (x for i, x in enumerate(rows(stream)) if i % num_shards == shard_id)


def hf_text_factory(
    path: str, name: str | None, text_key: str, min_chars: int = 1
) -> SourceFactory:
    def factory(split: str = "train", revision: str | None = None,
                shard_id: int = 0, num_shards: int = 1, seed: int = 0) -> Iterator[str]:
        from datasets import load_dataset

        ds = load_dataset(path, name, split=split, streaming=True, revision=revision)
        for row in _shard(ds, shard_id, num_shards, iterate=_iter_hf_rows):
            text = row.get(text_key)
            if isinstance(text, str) and len(text.strip()) >= min_chars:
                yield text

    return factory


def hf_chat_factory(path: str, name: str | None, converter: Callable[[dict], ChatMessages | None]) -> SourceFactory:
    def factory(split: str = "train", revision: str | None = None,
                shard_id: int = 0, num_shards: int = 1, seed: int = 0) -> Iterator[ChatMessages]:
        from datasets import load_dataset

        ds = load_dataset(path, name, split=split, streaming=True, revision=revision)
        for row in _shard(ds, shard_id, num_shards, iterate=_iter_hf_rows):
            messages = converter(row)
            if messages:
                yield messages

    return factory


# ---- Chat converters (all assistant bodies begin with a think block) ----

# The original tokenizer was trained with this boundary token.  Keeping it
# avoids a train/eval distribution shift; parsers also accept the plain
# ``</think>`` form for checkpoints or tokenizers that use it.
THINK_START = "<think>"
THINK_END = "<｜end▁of▁thinking｜>"


def _think(reasoning: str, answer: str) -> str:
    return f"{THINK_START}\n{reasoning.strip()}\n{THINK_END}\n{answer.strip()}"


def gsm8k_messages(row: dict) -> ChatMessages | None:
    raw = str(row.get("answer", ""))
    if "####" not in raw:
        return None
    reasoning, final = raw.split("####", 1)
    reasoning = re.sub(r"<<.*?>>", "", reasoning).strip()
    return [
        {"role": "user", "content": str(row["question"]).strip()},
        {"role": "assistant", "content": _think(reasoning, f"The final answer is \\boxed{{{final.strip()}}}")},
    ]


def orca_math_messages(row: dict) -> ChatMessages | None:
    answer = str(row.get("answer", "")).strip()
    question = str(row.get("question", "")).strip()
    if not answer or not question:
        return None
    parts = answer.split(". ")
    if len(parts) > 1:
        reasoning, final = ". ".join(parts[:-1]) + ".", parts[-1]
    else:
        reasoning, final = answer, answer
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": _think(reasoning, f"The final answer is \\boxed{{{final}}}")},
    ]


def ruletaker_messages(row: dict) -> ChatMessages | None:
    context = str(row.get("context", "")).strip()
    statement = str(row.get("question", "")).strip()
    label = str(row.get("label", "")).lower()
    if not context or not statement:
        return None
    answer = "True" if label in {"entailment", "true"} else "False"
    return [
        {"role": "user", "content": f"Context: {context}\n\nStatement: {statement}\n\n"
                                    "Based on the context, is the statement True or False?"},
        {"role": "assistant", "content": _think(
            f"Evaluate whether the statement '{statement}' follows from the context.", answer)},
    ]


def copa_messages(row: dict) -> ChatMessages | None:
    premise = str(row.get("premise", "")).strip()
    q_type = str(row.get("question", "")).strip()
    c1, c2 = str(row.get("choice1", "")).strip(), str(row.get("choice2", "")).strip()
    label = int(row.get("label", 0))
    if not premise or not c1 or not c2:
        return None
    q_text = "What was the cause?" if q_type == "cause" else "What was the effect?"
    correct = c1 if label == 0 else c2
    return [
        {"role": "user", "content": f"premise: {premise}\n\n{q_text}\noption 0: {c1}\n"
                                    f"option 1: {c2}\n\nselect the correct option (0 or 1)."},
        {"role": "assistant", "content": _think(
            f"The premise is '{premise}'. Compare both options to the requested {q_type}.",
            f"Option {label}: {correct}")},
    ]


def boolq_messages(row: dict) -> ChatMessages | None:
    passage = str(row.get("passage", "")).strip()
    question = str(row.get("question", "")).strip()
    if not passage or not question:
        return None
    answer = "Yes" if bool(row.get("answer", False)) else "No"
    return [
        {"role": "user", "content": f"Passage: {passage}\n\nQuestion: {question}\n\nAnswer Yes or No."},
        {"role": "assistant", "content": _think(
            f"Scan the passage for evidence about: '{question}'.", answer)},
    ]


def magicoder_messages(row: dict) -> ChatMessages | None:
    instruction = str(row.get("instruction", "")).strip()
    response = str(row.get("response", "")).strip()
    if not instruction or not response:
        return None
    lang_match = re.search(r"```(\w+)", response)
    lang = lang_match.group(1) if lang_match else "program"
    return [
        {"role": "user", "content": instruction},
        {"role": "assistant", "content": _think(
            f"Plan the {lang} implementation and its explanation.", response)},
    ]


def openhermes_messages(row: dict) -> ChatMessages | None:
    messages: ChatMessages = []
    for turn in row.get("conversations", []):
        role = "user" if turn.get("from") == "human" else "assistant"
        value = str(turn.get("value", "")).strip()
        if value:
            messages.append({"role": role, "content": value})
    return messages or None


def smoltalk_messages(row: dict) -> ChatMessages | None:
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    return [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in messages if str(m.get("content", "")).strip()]


# ---- Text converters ----

def orca_math_text(row: dict) -> str:
    q, a = str(row.get("question", "")).strip(), str(row.get("answer", "")).strip()
    return f"Question: {q}\nAnswer: {a}" if q and a else ""


def magicoder_text(row: dict) -> str:
    i, r = str(row.get("instruction", "")).strip(), str(row.get("response", "")).strip()
    return f"Instruction: {i}\n\nResponse: {r}" if i and r else ""


def _text_converter_factory(path: str, name: str | None, converter: Callable[[dict], str]) -> SourceFactory:
    def factory(split: str = "train", revision: str | None = None,
                shard_id: int = 0, num_shards: int = 1, seed: int = 0) -> Iterator[str]:
        from datasets import load_dataset

        ds = load_dataset(path, name, split=split, streaming=True, revision=revision)
        for row in _shard(ds, shard_id, num_shards, iterate=_iter_hf_rows):
            text = converter(row)
            if text:
                yield text

    return factory


# Weighted pretraining mixture.  Weights are token-approximate because each
# packed chunk has the same length; they sum to 1 and are asserted below.
PRETRAIN_SPECS: list[DatasetSpec] = [
    DatasetSpec("smollm-cosmopedia", hf_text_factory("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "text"), 0.25, "text"),
    DatasetSpec("orca-math", _text_converter_factory("microsoft/orca-math-word-problems-200k", None, orca_math_text), 0.15, "text"),
    # The original TinyCodes/TinyTextbooks repositories are no longer publicly
    # available (HTTP 401).  These public replacements preserve code and math
    # coverage without requiring credentials.
    DatasetSpec("codeparrot-clean", hf_text_factory("codeparrot/codeparrot-clean", None, "content"), 0.05, "text"),
    DatasetSpec("magicoder", _text_converter_factory("ise-uiuc/Magicoder-Evol-Instruct-110K", None, magicoder_text), 0.15, "text"),
    DatasetSpec("tiny-stories", hf_text_factory("roneneldan/TinyStories", None, "text"), 0.05, "text"),
    DatasetSpec("fineweb-edu", hf_text_factory("HuggingFaceFW/fineweb-edu", None, "text"), 0.15, "text"),
    DatasetSpec("finemath-3plus", hf_text_factory("HuggingFaceTB/finemath", "finemath-3plus", "text"), 0.05, "text"),
    DatasetSpec("open-web-math", hf_text_factory("open-web-math/open-web-math", None, "text"), 0.15, "text"),
]

SFT_SPECS: list[DatasetSpec] = [
    DatasetSpec("gsm8k", hf_chat_factory("openai/gsm8k", "main", gsm8k_messages), 0.25, "chat"),
    DatasetSpec("orca-math-sft", hf_chat_factory("microsoft/orca-math-word-problems-200k", None, orca_math_messages), 0.15, "chat"),
    DatasetSpec("ruletaker", hf_chat_factory("tasksource/ruletaker", None, ruletaker_messages), 0.15, "chat"),
    DatasetSpec("copa", hf_chat_factory("aps/super_glue", "copa", copa_messages), 0.10, "chat"),
    DatasetSpec("boolq", hf_chat_factory("google/boolq", None, boolq_messages), 0.05, "chat"),
    DatasetSpec("magicoder-sft", hf_chat_factory("ise-uiuc/Magicoder-Evol-Instruct-110K", None, magicoder_messages), 0.20, "chat"),
    DatasetSpec("openhermes", hf_chat_factory("teknium/OpenHermes-2.5", None, openhermes_messages), 0.10, "chat"),
]


def _validate_weights(specs: Sequence[DatasetSpec], label: str) -> None:
    if not specs:
        raise ValueError(f"{label} must contain at least one source")
    total = sum(s.weight for s in specs)
    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"{label} weights must sum to 1.0, got {total}")


_validate_weights(PRETRAIN_SPECS, "PRETRAIN_SPECS")
_validate_weights(SFT_SPECS, "SFT_SPECS")


def _doc_bucket(name: str, item: Any, permille: int = 1000) -> int:
    """Hash the document content, not its stream index.

    Index-based buckets change when a dataset is reordered, when sharding
    changes (world size / workers), or when a source is restarted.  Content
    hashing keeps the same document on the same side of the split across
    those changes.
    """
    if isinstance(item, str):
        key = item
    else:
        try:
            key = json.dumps(
                item, sort_keys=True, ensure_ascii=False, separators=(",", ":")
            )
        except (TypeError, ValueError):
            key = repr(item)
    digest = hashlib.blake2b(
        f"{name}\0{key}".encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(digest, "big") % permille


def _filtered_source(
    spec: DatasetSpec, split: str, revision: str | None, shard_id: int,
    num_shards: int, seed: int, holdout: bool, holdout_permille: int,
    decontam_blocklist: frozenset[int] | None = None,
    decontam_ngram: int = 13,
) -> Iterator[Any]:
    """Deterministic content-hash holdout plus optional n-gram decontamination."""
    stream = spec.factory(
        split=split, revision=revision or spec.revision,
        shard_id=shard_id, num_shards=num_shards, seed=seed,
    )
    removed = 0
    for item in stream:
        # Check the cheap document-content holdout first: for holdout=True it
        # skips ~99% of documents without running the much more expensive
        # 13-gram decontamination hashes; for holdout=False only ~1% of the
        # hash checks are wasted on held-out documents.
        bucket = _doc_bucket(spec.name, item, 1000)
        if (bucket < holdout_permille) != holdout:
            continue
        if decontam_blocklist and _is_contaminated(
            item, decontam_ngram, decontam_blocklist
        ):
            removed += 1
            if removed == 1 or removed % 5000 == 0:
                LOGGER.info(
                    "Decontamination removed %d document(s) so far from %s",
                    removed, spec.name,
                )
            continue
        yield item
    if removed:
        LOGGER.info(
            "Decontamination removed %d document(s) total from %s on this pass",
            removed, spec.name,
        )


class PackedTokenStream:
    """Tokenize text incrementally and emit fixed-length next-token chunks.

    Documents are concatenated with EOS; a batch tokenizer call amortizes
    Python overhead.  The buffer is a deque, so draining is O(chunk), not the
    O(n^2) list slicing in the original.
    """

    def __init__(
        self, source: Iterable[str], tokenizer: Any, chunk_size: int,
        tokenizer_batch_size: int = 64, max_doc_tokens: int = 8192,
    ):
        self.source = source
        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.batch_size = tokenizer_batch_size
        self.max_doc_tokens = max_doc_tokens
        self.eos_id = int(tokenizer.eos_token_id)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        buffer: deque[int] = deque()
        need = self.chunk_size + 1
        pending: list[str] = []

        def drain() -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
            while len(buffer) >= need:
                chunk = [buffer.popleft() for _ in range(need)]
                yield (
                    torch.tensor(chunk[:-1], dtype=torch.long),
                    torch.tensor(chunk[1:], dtype=torch.long),
                )

        def flush_pending() -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
            if not pending:
                return
            enc = self.tokenizer(
                pending, add_special_tokens=False, return_attention_mask=False,
                truncation=True, max_length=self.max_doc_tokens,
            )["input_ids"]
            for ids in enc:
                if ids:
                    buffer.extend(ids)
                    buffer.append(self.eos_id)
            pending.clear()
            yield from drain()

        for text in self.source:
            pending.append(text)
            if len(pending) >= self.batch_size:
                yield from flush_pending()
        yield from flush_pending()


class TokenMixture(IterableDataset):
    """Weighted, packed token stream with a shuffle buffer and holdout split."""

    def __init__(
        self, specs: Sequence[DatasetSpec], tokenizer: Any, seq_len: int,
        shuffle_buffer: int, seed: int, split: str = "train",
        holdout: bool = False, holdout_permille: int = 10,
        rank: int = 0, world_size: int = 1, tokenizer_batch_size: int = 64,
        decontam_blocklist: frozenset[int] | None = None, decontam_ngram: int = 13,
    ):
        super().__init__()
        self.specs = list(specs)
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        self.tokenizer_batch_size = int(tokenizer_batch_size)
        self.split = split
        self.holdout = holdout
        self.holdout_permille = holdout_permille
        self.rank = rank
        self.world_size = world_size
        self.decontam_blocklist = decontam_blocklist
        self.decontam_ngram = int(decontam_ngram)
        self.weights = [s.weight for s in self.specs]

    def _streams(self) -> list[Iterator[tuple[torch.Tensor, torch.Tensor]]]:
        info = get_worker_info()
        worker_id = info.id if info is not None else 0
        num_workers = info.num_workers if info is not None else 1
        shard_id = self.rank * num_workers + worker_id
        num_shards = self.world_size * num_workers
        streams = []
        for spec in self.specs:
            source = _filtered_source(
                spec, self.split, spec.revision, shard_id, num_shards,
                self.seed, self.holdout, self.holdout_permille,
                self.decontam_blocklist, self.decontam_ngram,
            )
            streams.append(iter(PackedTokenStream(
                source, self.tokenizer, self.seq_len,
                tokenizer_batch_size=self.tokenizer_batch_size,
            )))
        return streams

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        streams = self._streams()
        rng = random.Random(self.seed + self.rank * 1009 + (get_worker_info().id if get_worker_info() else 0))

        def pull() -> tuple[torch.Tensor, torch.Tensor]:
            for _ in range(8):
                idx = rng.choices(range(len(streams)), weights=self.weights, k=1)[0]
                try:
                    return next(streams[idx])
                except StopIteration:
                    # Restart the exhausted source.  Streaming datasets are
                    # finite; restarting preserves the mixture indefinitely.
                    spec = self.specs[idx]
                    info = get_worker_info()
                    worker_id = info.id if info is not None else 0
                    num_workers = info.num_workers if info is not None else 1
                    shard_id = self.rank * num_workers + worker_id
                    num_shards = self.world_size * num_workers
                    source = _filtered_source(
                        spec, self.split, spec.revision, shard_id, num_shards,
                        self.seed, self.holdout, self.holdout_permille,
                        self.decontam_blocklist, self.decontam_ngram,
                    )
                    streams[idx] = iter(PackedTokenStream(
                        source, self.tokenizer, self.seq_len,
                        tokenizer_batch_size=self.tokenizer_batch_size,
                    ))
            raise RuntimeError("All data sources are exhausted; check network/dataset access")

        buffer = [pull() for _ in range(self.shuffle_buffer)]
        while True:
            idx = rng.randrange(len(buffer))
            item = buffer[idx]
            buffer[idx] = pull()
            yield item


class ChatSFTMixture(IterableDataset):
    """Weighted conversational SFT stream with exact assistant masks.

    Each example is padded by the collator to a fixed ``seq_len``; packing is
    deliberately *not* used because cross-conversation attention would leak
    tokens between unrelated users.  If throughput matters more than strict
    isolation, implement document-block masks before enabling packing.
    """

    def __init__(
        self, specs: Sequence[DatasetSpec], tokenizer: Any, seq_len: int,
        shuffle_buffer: int, seed: int, template: ChatTemplate = ChatTemplate(),
        split: str = "train", holdout: bool = False, holdout_permille: int = 10,
        rank: int = 0, world_size: int = 1,
        decontam_blocklist: frozenset[int] | None = None, decontam_ngram: int = 13,
    ):
        super().__init__()
        self.specs = list(specs)
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        self.template = template
        self.split = split
        self.holdout = holdout
        self.holdout_permille = holdout_permille
        self.rank = rank
        self.world_size = world_size
        self.decontam_blocklist = decontam_blocklist
        self.decontam_ngram = int(decontam_ngram)
        self.weights = [s.weight for s in self.specs]

    def _iter_source(self, spec: DatasetSpec, shard_id: int, num_shards: int) -> Iterator[ChatMessages]:
        yield from _filtered_source(
            spec, self.split, spec.revision, shard_id, num_shards,
            self.seed, self.holdout, self.holdout_permille,
            self.decontam_blocklist, self.decontam_ngram,
        )

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        info = get_worker_info()
        worker_id = info.id if info is not None else 0
        num_workers = info.num_workers if info is not None else 1
        shard_id = self.rank * num_workers + worker_id
        num_shards = self.world_size * num_workers
        streams = [iter(self._iter_source(s, shard_id, num_shards)) for s in self.specs]
        rng = random.Random(self.seed + self.rank * 1009 + worker_id)

        def pull() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            for _ in range(64):
                idx = rng.choices(range(len(streams)), weights=self.weights, k=1)[0]
                try:
                    messages = next(streams[idx])
                except StopIteration:
                    streams[idx] = iter(self._iter_source(self.specs[idx], shard_id, num_shards))
                    continue
                try:
                    ids, mask = encode_chat(messages, self.tokenizer, self.template)
                except Exception as exc:
                    LOGGER.warning("Skipping malformed chat example from %s: %s", self.specs[idx].name, exc)
                    continue
                if len(ids) < 3 or len(ids) > self.seq_len + 1:
                    continue
                if sum(mask[1:]) == 0:
                    continue
                return (
                    torch.tensor(ids[:-1], dtype=torch.long),
                    torch.tensor(ids[1:], dtype=torch.long),
                    torch.tensor(mask[1:], dtype=torch.float32),
                )
            raise RuntimeError("Could not obtain a valid SFT example; check the source schema")

        buffer = [pull() for _ in range(self.shuffle_buffer)]
        while True:
            idx = rng.randrange(len(buffer))
            item = buffer[idx]
            buffer[idx] = pull()
            yield item


def collate_pretrain(batch: Sequence[tuple[torch.Tensor, torch.Tensor]]):
    inputs = torch.stack([b[0] for b in batch])
    targets = torch.stack([b[1] for b in batch])
    # No mask: all packed positions are valid, so Attention can use SDPA's
    # fast is_causal path instead of materializing a boolean causal mask.
    return {"input_ids": inputs, "targets": targets}


def collate_sft(batch: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], seq_len: int, pad_id: int):
    bsz = len(batch)
    inputs = torch.full((bsz, seq_len), pad_id, dtype=torch.long)
    # Cross-entropy ignore index; padding is additionally masked by loss_mask.
    targets = torch.full((bsz, seq_len), -100, dtype=torch.long)
    loss_mask = torch.zeros((bsz, seq_len), dtype=torch.float32)
    attention = torch.zeros((bsz, seq_len), dtype=torch.long)
    for i, (x, y, m) in enumerate(batch):
        n = min(len(x), seq_len)
        inputs[i, :n] = x[:n]
        targets[i, :n] = y[:n]
        loss_mask[i, :n] = m[:n]
        attention[i, :n] = 1
    return {
        "input_ids": inputs, "targets": targets,
        "loss_mask": loss_mask, "attention_mask": attention,
    }


def _worker_init(worker_id: int, seed: int) -> None:
    seed = seed + worker_id
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)


def make_loader(
    dataset: IterableDataset, data: DataConfig, collate_fn: Callable,
    seed: int, training: bool, pin_memory: bool,
) -> DataLoader:
    """Create a correctly configured IterableDataset DataLoader.

    ``prefetch_factor`` is only passed when workers exist; ``pin_memory`` is
    only enabled on CUDA; workers are seeded; and persistent workers are used
    for training streams so that network iterators are not rebuilt each epoch.
    """
    num_workers = data.num_workers
    if os.name == "nt" and num_workers > 0:
        # Windows uses spawn: the streaming dataset holds closure-based
        # factories and Hugging Face iterators that cannot be pickled.  Forked
        # workers on Linux/macOS do not have this limitation.
        LOGGER.warning("num_workers=%d is not supported on Windows spawn; using 0", num_workers)
        num_workers = 0
    kwargs: dict[str, Any] = {
        "batch_size": data.batch_size,
        "num_workers": num_workers,
        "collate_fn": collate_fn,
        "pin_memory": pin_memory,
        "drop_last": training and data.drop_last,
        "worker_init_fn": functools.partial(_worker_init, seed=seed),
        "generator": torch.Generator().manual_seed(seed),
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = data.prefetch_factor or 2
        kwargs["persistent_workers"] = training
    return DataLoader(dataset, **kwargs)


def build_val_batches(loader: DataLoader, n_batches: int) -> list[dict[str, torch.Tensor]]:
    batches: list[dict[str, torch.Tensor]] = []
    iterator = iter(loader)
    for _ in range(n_batches):
        try:
            batches.append(next(iterator))
        except StopIteration:
            break
    if not batches:
        raise RuntimeError("Validation stream produced no batches")
    if len(batches) < n_batches:
        LOGGER.warning("Only %d/%d validation batches were available", len(batches), n_batches)
    return batches


# ---- Synthetic sources and a tiny tokenizer for offline smoke tests ----

class SyntheticTextStream:
    """Deterministic synthetic text; no network, no tokenizer dependency."""

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def __iter__(self) -> Iterator[str]:
        templates = [
            "def add(a, b):\n    return a + b\n",
            "Question: What is {a} + {b}?\nAnswer: {c}\n",
            "The quick brown fox jumps over the lazy dog. " * 4,
            "Theorem: if a = {a} and b = {b}, then a + b = {c}.\n",
        ]
        while True:
            a, b = self.rng.randint(0, 99), self.rng.randint(0, 99)
            yield self.rng.choice(templates).format(a=a, b=b, c=a + b)


class SyntheticChatStream:
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def __iter__(self) -> Iterator[ChatMessages]:
        while True:
            a, b = self.rng.randint(0, 20), self.rng.randint(0, 20)
            yield [
                {"role": "user", "content": f"What is {a} + {b}?"},
                {"role": "assistant", "content": _think(
                    f"{a} + {b} = {a + b}", f"The final answer is \\boxed{{{a + b}}}")},
            ]


class CharTokenizer:
    """Minimal tokenizer implementing the subset used by this module.

    Vocabulary: 0=pad, 1=eos, 2=bos, 3=unk, 4..255=characters.  It is only for
    ``smoke-test`` and unit tests; real runs must use a trained fast tokenizer.
    """

    pad_token_id = 0
    eos_token_id = 1
    bos_token_id = 2
    unk_token_id = 3
    vocab_size = 256

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [4 + (ord(ch) % 252) for ch in str(text)]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i < 4:
                continue
            out.append(chr((i - 4) % 128) if (i - 4) % 128 >= 32 else " ")
        return "".join(out)

    def __call__(self, texts, add_special_tokens: bool = False,
                 return_attention_mask: bool = False, truncation: bool = False,
                 max_length: int | None = None, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        encoded = []
        for text in texts:
            ids = self.encode(text, add_special_tokens=add_special_tokens)
            if truncation and max_length is not None:
                ids = ids[:max_length]
            encoded.append(ids)
        return {"input_ids": encoded}

    def add_special_tokens(self, *args, **kwargs) -> None:
        return None

    def __len__(self) -> int:
        return self.vocab_size


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------


def mined_chat_factory(path: str) -> SourceFactory:
    """Read rejection-sampled trajectories from JSONL, repeating indefinitely."""
    def factory(split: str = "train", revision: str | None = None,
                shard_id: int = 0, num_shards: int = 1, seed: int = 0) -> Iterator[ChatMessages]:
        file = Path(path)
        if not file.exists():
            raise FileNotFoundError(
                f"Mined data not found: {file}. Run the `mine` command first."
            )
        while True:
            with file.open("r", encoding="utf-8") as fh:
                for line_index, line in enumerate(fh):
                    if line_index % max(1, num_shards) != shard_id:
                        continue
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    messages = record.get("messages")
                    if messages:
                        yield messages

    return factory


def _with_mined_specs(base: Sequence[DatasetSpec], mined_path: str, mined_weight: float) -> list[DatasetSpec]:
    """Blend original SFT data with mined trajectories; weights are renormalized."""
    mined = Path(mined_path)
    if not mined.exists() or mined.stat().st_size == 0:
        raise FileNotFoundError(
            f"Mined data not found or empty: {mined_path}. Run `mine` before phase='rl'."
        )
    if not 0.0 < mined_weight < 1.0:
        raise ValueError("mined_weight must be in (0, 1) for phase='rl'")
    scale = 1.0 - mined_weight
    specs = [
        DatasetSpec(s.name, s.factory, s.weight * scale, s.kind, s.revision)
        for s in base
    ]
    specs.append(DatasetSpec("mined", mined_chat_factory(mined_path), mined_weight, "chat"))
    _validate_weights(specs, "RL mixture")
    return specs


def _synthetic_text_factory(seed: int) -> SourceFactory:
    def factory(split: str = "train", revision: str | None = None,
                shard_id: int = 0, num_shards: int = 1, seed: int = 0) -> Iterator[str]:
        yield from iter(SyntheticTextStream(seed=seed + shard_id))

    return factory


def _synthetic_chat_factory(seed: int) -> SourceFactory:
    def factory(split: str = "train", revision: str | None = None,
                shard_id: int = 0, num_shards: int = 1, seed: int = 0) -> Iterator[ChatMessages]:
        yield from iter(SyntheticChatStream(seed=seed + shard_id))

    return factory


def build_dataloaders(
    cfg: ExperimentConfig, tokenizer: Any, rank: int = 0, world_size: int = 1,
    smoke: bool = False,
) -> tuple[DataLoader, list[dict[str, torch.Tensor]]]:
    """Build training and fixed validation streams.

    Validation is a deterministic document-level holdout (same sources,
    disjoint hash bucket), not the first N training batches.  For final
    paper numbers, also evaluate on the official benchmark splits via
    ``evaluate_benchmark``; the holdout is for checkpoint selection.
    """
    data = cfg.data
    pin = torch.cuda.is_available()
    if smoke:
        text_specs = [DatasetSpec("synthetic-text", _synthetic_text_factory(0), 1.0, "text")]
        chat_specs = [DatasetSpec("synthetic-chat", _synthetic_chat_factory(0), 1.0, "chat")]
        data = data.model_copy(update={"holdout_permille": 200})
    else:
        text_specs = list(PRETRAIN_SPECS)
        chat_specs = list(SFT_SPECS)
        if cfg.train.phase == "rl":
            chat_specs = _with_mined_specs(chat_specs, cfg.mined_data_path, cfg.mined_weight)

    if data.holdout_permille <= 0:
        raise ValueError("holdout_permille must be > 0 to build a validation split")

    decontam_blocklist: frozenset[int] | None = None
    if smoke:
        if data.decontaminate:
            LOGGER.info("Smoke test: benchmark decontamination disabled (offline)")
    elif data.decontaminate:
        decontam_blocklist = build_benchmark_ngram_blocklist(
            data.decontaminate_benchmarks, data.decontaminate_ngram
        )

    # Validation is a fixed set of `val_batches` built once at startup, so a
    # large shuffle buffer only makes each holdout worker scan (buffer_size /
    # val_batches) times more of the stream before producing the first batch.
    val_shuffle_buffer = 1
    val_seed = cfg.train.seed if data.val_seed is None else data.val_seed

    if cfg.train.phase == "pretrain":
        train_ds = TokenMixture(
            text_specs, tokenizer, data.seq_len, data.shuffle_buffer, cfg.train.seed,
            split="train", holdout=False, holdout_permille=data.holdout_permille,
            rank=rank, world_size=world_size,
            tokenizer_batch_size=data.tokenizer_batch_size,
            decontam_blocklist=decontam_blocklist,
            decontam_ngram=data.decontaminate_ngram,
        )
        val_ds = TokenMixture(
            text_specs, tokenizer, data.seq_len, val_shuffle_buffer, val_seed,
            split="train", holdout=True, holdout_permille=data.holdout_permille,
            rank=rank, world_size=world_size,
            tokenizer_batch_size=data.tokenizer_batch_size,
            decontam_blocklist=decontam_blocklist,
            decontam_ngram=data.decontaminate_ngram,
        )
        collate = collate_pretrain
    else:
        train_ds = ChatSFTMixture(
            chat_specs, tokenizer, data.seq_len, data.shuffle_buffer, cfg.train.seed,
            split="train", holdout=False, holdout_permille=data.holdout_permille,
            rank=rank, world_size=world_size,
            decontam_blocklist=decontam_blocklist,
            decontam_ngram=data.decontaminate_ngram,
        )
        val_ds = ChatSFTMixture(
            chat_specs, tokenizer, data.seq_len, val_shuffle_buffer, val_seed,
            split="train", holdout=True, holdout_permille=data.holdout_permille,
            rank=rank, world_size=world_size,
            decontam_blocklist=decontam_blocklist,
            decontam_ngram=data.decontaminate_ngram,
        )
        collate = functools.partial(
            collate_sft, seq_len=data.seq_len, pad_id=int(tokenizer.pad_token_id)
        )

    train_loader = make_loader(train_ds, data, collate, cfg.train.seed, True, pin)
    # Build validation batches in-process.  Forking DataLoader workers for a
    # short one-time holdout scan multiplies memory, duplicates scans of
    # single-shard sources, and has no throughput benefit.
    val_data = data.model_copy(update={"num_workers": 0, "prefetch_factor": None})
    val_loader = make_loader(val_ds, val_data, collate, val_seed + 17, False, pin)
    val_batches = build_val_batches(val_loader, data.val_batches)
    LOGGER.info(
        "Data ready: seq_len=%d, batch=%d, grad_accum=%d, train_workers=%d, "
        "val_workers=0, val_batches=%d",
        data.seq_len, data.batch_size, data.grad_accum, data.num_workers, len(val_batches),
    )
    return train_loader, val_batches


# ---------------------------------------------------------------------------
# Benchmark registry (official splits only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Benchmark:
    name: str
    spec: DatasetSpec
    split: str
    task_type: Literal["math", "bool", "copa", "lm"]
    max_new_tokens: int = 256


# Rejection sampling must use the *training* split.  Using
# BENCHMARKS["gsm8k"] here would mine the test set and leak every evaluation
# question into fine-tuning, so it has a separate spec.
GSM8K_TRAIN_SPEC = DatasetSpec(
    "gsm8k-train", hf_chat_factory("openai/gsm8k", "main", gsm8k_messages),
    1.0, "chat",
)

BENCHMARKS: dict[str, Benchmark] = {
    "gsm8k": Benchmark(
        "gsm8k",
        DatasetSpec("gsm8k", hf_chat_factory("openai/gsm8k", "main", gsm8k_messages), 1.0, "chat"),
        "test", "math", 256,
    ),
    "copa": Benchmark(
        "copa",
        # SuperGLUE's official COPA validation split (the test labels are
        # hidden).  ``balanced-copa`` used by the old script is not the
        # canonical benchmark and should not be reported as COPA test.
        DatasetSpec("copa", hf_chat_factory("aps/super_glue", "copa", copa_messages), 1.0, "chat"),
        "validation", "copa", 32,
    ),
    "ruletaker": Benchmark(
        "ruletaker",
        DatasetSpec("ruletaker", hf_chat_factory("tasksource/ruletaker", None, ruletaker_messages), 1.0, "chat"),
        "test", "bool", 32,
    ),
    "boolq": Benchmark(
        "boolq",
        DatasetSpec("boolq", hf_chat_factory("google/boolq", None, boolq_messages), 1.0, "chat"),
        "validation", "bool", 16,
    ),
    "smoltalk": Benchmark(
        "smoltalk",
        DatasetSpec("smoltalk", hf_chat_factory("HuggingFaceTB/smoltalk", "all", smoltalk_messages), 1.0, "chat"),
        "test", "lm", 0,
    ),
    "wikitext": Benchmark(
        "wikitext",
        DatasetSpec("wikitext", hf_text_factory("Salesforce/wikitext", "wikitext-103-raw-v1", "text"), 1.0, "text"),
        "test", "lm", 0,
    ),
}


def load_benchmark(bench: Benchmark, seed: int = 0) -> Iterator[Any]:
    """Load the official split with no training/validation overlap.

    Magicoder is intentionally absent: it is used in pretraining, so its
    "test" rows are contaminated.  Never report it as a held-out benchmark.
    """
    return bench.spec.factory(
        split=bench.split, revision=bench.spec.revision,
        shard_id=0, num_shards=1, seed=seed,
    )


_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def _item_text(item: Any) -> str:
    """Extract searchable text from a text row or a chat-message list."""
    if isinstance(item, str):
        return item
    if isinstance(item, list):
        parts = []
        for message in item:
            if isinstance(message, dict):
                parts.append(str(message.get("content", "")))
            else:
                parts.append(str(message))
        return "\n".join(parts)
    if isinstance(item, dict):
        if "text" in item:
            return str(item["text"])
        return "\n".join(str(value) for value in item.values())
    return str(item)


def _ngram_hash(gram: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(),
        "big",
    )


def _ngram_hashes(text: str, n: int) -> set[int]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < n:
        return set()
    return {
        _ngram_hash(" ".join(words[i:i + n]))
        for i in range(len(words) - n + 1)
    }


def _is_contaminated(
    item: Any, n: int, blocklist: frozenset[int] | set[int]
) -> bool:
    words = _WORD_RE.findall(_item_text(item).lower())
    if len(words) < n:
        return False
    for i in range(len(words) - n + 1):
        if _ngram_hash(" ".join(words[i:i + n])) in blocklist:
            return True
    return False


def build_benchmark_ngram_blocklist(
    benchmark_names: Sequence[str], n: int = 13
) -> frozenset[int]:
    """Build a word-n-gram hash blocklist from official benchmark splits.

    A training document containing any matching n-gram is removed.  The
    default is 13 words, which is long enough to avoid removing ordinary
    domain phrases while catching copied questions, passages, and solutions.
    The function performs network I/O and is therefore never called by the
    offline self-tests or smoke tests.
    """
    if not benchmark_names:
        raise ValueError("decontaminate_benchmarks must not be empty")
    if n < 5:
        raise ValueError("decontaminate_ngram must be >= 5")
    block: set[int] = set()
    source_rows: dict[str, int] = {}
    for name in benchmark_names:
        if name not in BENCHMARKS:
            raise ValueError(f"Unknown benchmark for decontamination: {name}")
        bench = BENCHMARKS[name]
        if bench.task_type == "lm":
            raise ValueError(
                f"Decontamination of LM benchmark {name!r} requires a "
                "document-level corpus; remove it from decontaminate_benchmarks"
            )
        rows = 0
        try:
            for row in load_benchmark(bench):
                block.update(_ngram_hashes(_item_text(row), n))
                rows += 1
        except Exception as exc:
            raise RuntimeError(
                f"Failed to build decontamination blocklist for {name!r}: {exc}"
            ) from exc
        source_rows[name] = rows
    LOGGER.info(
        "Decontamination blocklist: %d %d-gram hashes from %s",
        len(block), n, source_rows,
    )
    return frozenset(block)


# ---------------------------------------------------------------------------
# Answer extraction and statistics
# ---------------------------------------------------------------------------


def extract_after_think(text: str) -> str:
    """Return the final answer segment after the last closing think tag.

    Both the trained boundary token and the plain ``</think>`` spelling are
    accepted; otherwise a checkpoint trained on one form would be scored as
    invalid on the other.
    """
    best_pos = -1
    best_len = 0
    for marker in (THINK_END, "</think>"):
        pos = text.rfind(marker)
        if pos > best_pos:
            best_pos, best_len = pos, len(marker)
    if best_pos >= 0:
        return text[best_pos + best_len:].strip()
    return text.strip()


def extract_boxed(text: str) -> str | None:
    """Extract the last \\boxed{...} content, tolerating nested braces poorly.

    GSM8K answers are simple arithmetic, so a non-nested regex is sufficient.
    For arbitrary LaTeX, use a balanced-brace parser.
    """
    matches = re.findall(r"\\boxed\{([^{}]+)\}", text)
    return matches[-1].strip() if matches else None


def parse_number(text: str | None) -> Fraction | None:
    """Parse an integer, decimal, signed number, or simple fraction exactly.

    ``Fraction`` avoids the float round-off that makes ``0.1 + 0.2`` compare
    unequal to ``0.3``.  Percent signs and units are stripped; if the result
    is not numeric, ``None`` is returned (and counted as invalid).
    """
    if text is None:
        return None
    s = clean_text(text).strip()
    s = s.strip("$").replace(",", "").replace("%", "").strip()
    s = s.rstrip(".")
    if not s:
        return None
    def _decimal(token: str) -> Decimal | None:
        try:
            d = Decimal(token)
        except (InvalidOperation, ValueError, OverflowError):
            return None
        # Decimal("Infinity")/("NaN") parse successfully but are not finite;
        # Fraction(Decimal("Infinity")) raises OverflowError.  Bound the
        # base-10 exponent so an answer like "1e999999999" cannot allocate a
        # gigantic integer.
        if not d.is_finite() or abs(d.adjusted()) > 30:
            return None
        return d

    try:
        if "/" in s and s.count("/") == 1:
            num_s, den_s = s.split("/")
            num, den = _decimal(num_s.strip()), _decimal(den_s.strip())
            if num is None or den is None or den == 0:
                return None
            return Fraction(num) / Fraction(den)
        d = _decimal(s)
        return Fraction(d) if d is not None else None
    except (InvalidOperation, ValueError, ZeroDivisionError, OverflowError):
        return None


def math_equal(prediction: str | None, target: str | None) -> bool:
    p, t = parse_number(prediction), parse_number(target)
    if p is not None and t is not None:
        return p == t
    if prediction is None or target is None:
        return False
    norm = lambda x: re.sub(r"\s+", "", x).lower()
    return norm(prediction) == norm(target)


def extract_choice(text: str) -> int | None:
    segment = extract_after_think(text)
    # Require an explicit option/choice label; a bare 0/1 inside reasoning
    # (or arithmetic) is not a COPA answer.
    matches = re.findall(r"\b(?:option|choice)\s*([01])\b", segment, flags=re.IGNORECASE)
    if matches:
        return int(matches[-1])
    # Fallback: a line that is only "0", "1", "(0)", "1.", etc.
    matches = re.findall(
        r"^\s*\(?([01])\)?\s*\.?\s*$", segment, flags=re.IGNORECASE | re.MULTILINE
    )
    if matches:
        return int(matches[-1])
    matches = re.findall(r"\b(?:option|choice)\s*([01])\b", text, flags=re.IGNORECASE)
    return int(matches[-1]) if matches else None


def extract_bool(text: str) -> bool | None:
    segment = extract_after_think(text)
    matches = re.findall(r"\b(true|false|yes|no)\b", segment, flags=re.IGNORECASE)
    if matches:
        return matches[-1].lower() in {"true", "yes"}
    return None


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (Wilson, 1927).

    Preferred to the normal approximation when accuracy is near 0 or 1 or n is
    small, both of which are common for reasoning benchmarks.
    """
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_test(pred_a: str | Path, pred_b: str | Path) -> dict[str, Any]:
    """Paired McNemar test between two prediction JSONL files.

    Rows are aligned by ``id``.  ``b`` is A-correct/B-wrong; ``c`` is
    A-wrong/B-correct.  For >= 25 discordant pairs the continuity-corrected
    chi-square statistic (with the correction floored at zero) is used; for
    fewer pairs an exact two-sided binomial test is more reliable.
    """
    def load(path: str | Path) -> dict[str, bool]:
        out = {}
        with Path(path).open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    out[str(row["id"])] = bool(row.get("correct", False))
        return out

    a, b = load(pred_a), load(pred_b)
    ids = sorted(set(a) & set(b))
    n01 = sum(1 for i in ids if a[i] and not b[i])
    n10 = sum(1 for i in ids if not a[i] and b[i])
    discordant = n01 + n10
    if discordant == 0:
        return {
            "n": len(ids), "b": n01, "c": n10, "statistic": 0.0,
            "p_value": 1.0, "method": "none",
        }
    statistic = max(abs(n01 - n10) - 1.0, 0.0) ** 2 / discordant
    if discordant < 25:
        tail = sum(math.comb(discordant, k) for k in range(min(n01, n10) + 1))
        p_value = min(1.0, 2.0 * tail / (2 ** discordant))
        method = "exact_binomial"
    else:
        p_value = math.erfc(math.sqrt(max(0.0, statistic) / 2.0))
        method = "chi2_continuity_corrected"
    return {
        "n": float(len(ids)), "b": float(n01), "c": float(n10),
        "statistic": float(statistic), "p_value": float(p_value),
        "method": method,
    }


# ---------------------------------------------------------------------------
# Benchmark evaluation
# ---------------------------------------------------------------------------


def _render_chat_text(messages: ChatMessages, template: ChatTemplate = ChatTemplate()) -> str:
    """Render chat messages with the same role prefixes used in training."""
    parts: list[str] = []
    for msg in messages:
        role, content = msg["role"], str(msg["content"])
        if role == "system":
            parts.append(template.system_prefix + content)
        elif role == "user":
            parts.append(template.user_prefix + content)
        elif role == "assistant":
            parts.append(template.assistant_prefix + content)
        else:
            raise ValueError(f"Unknown role: {role}")
    return template.turn_sep.join(parts)


def _lm_loss_from_ids(
    raw: nn.Module, ids: Sequence[int], cfg: ExperimentConfig, device: torch.device
) -> tuple[float, float, int]:
    """Sum NLL and supervised token count over strided, non-overlapping windows."""
    if len(ids) < 2:
        return 0.0, 0.0, 0
    window = max(1, int(cfg.model.max_seq_len))
    total_nll = 0.0
    total_tokens = 0.0
    windows = 0
    for start in range(0, len(ids) - 1, window):
        chunk = list(ids[start:start + window + 1])
        if len(chunk) < 2:
            break
        inputs = torch.tensor(chunk[:-1], dtype=torch.long, device=device)
        targets = torch.tensor(chunk[1:], dtype=torch.long, device=device)
        with autocast_context(device, cfg.train.precision):
            out = raw(inputs[None], targets=targets[None], attention_mask=None)
        total_nll += float(out.diagnostics["final_cce_sum"].item())
        total_tokens += float(out.diagnostics["n_valid"].item())
        windows += 1
    return total_nll, total_tokens, windows


def _target_from_messages(messages: ChatMessages, task_type: str) -> Any:
    answer = str(messages[-1]["content"])
    if task_type == "math":
        return extract_boxed(answer)
    if task_type == "copa":
        match = re.search(r"Option\s+([01])", answer)
        return int(match.group(1)) if match else None
    if task_type == "bool":
        return extract_bool(answer)
    return None


def _prediction_from_text(text: str, task_type: str) -> Any:
    if task_type == "math":
        boxed = extract_boxed(text)
        if boxed is not None:
            return boxed
        segment = extract_after_think(text)
        numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?", segment)
        return numbers[-1].replace(",", "") if numbers else None
    if task_type == "copa":
        return extract_choice(text)
    if task_type == "bool":
        return extract_bool(text)
    return None


def _is_correct(prediction: Any, target: Any, task_type: str) -> bool:
    if prediction is None or target is None:
        return False
    if task_type == "math":
        return math_equal(str(prediction), str(target))
    return prediction == target


@torch.no_grad()
def evaluate_benchmark(
    model: nn.Module, tokenizer: Any, cfg: ExperimentConfig, benchmark: Benchmark,
    device: torch.device, limit: int | None = None,
    output_jsonl: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate one benchmark on its official split.

    Every row of the official split counts in the accuracy denominator:
    prompt-too-long or unparseable rows are wrong, not silently skipped.
    Generation runs whenever the prompt fits; teacher-forced answer loss is
    reported only when prompt + gold answer + EOS fits.  WikiText-103 test is
    scored with strided windows over the concatenated split, reporting both
    token-level loss/PPL and bits-per-byte.
    """
    raw = unwrap_model(model)
    was_training = raw.training
    raw.eval()
    rows: list[dict[str, Any]] = []
    skipped = 0
    n_total = 0
    limit = cfg.eval_limit if limit is None else limit
    stream = load_benchmark(benchmark, seed=cfg.train.seed)
    try:
        if benchmark.task_type == "lm" and benchmark.name == "wikitext":
            texts: list[str] = []
            for index, row in enumerate(stream):
                if limit is not None and index >= limit:
                    break
                n_total += 1
                if isinstance(row, str):
                    texts.append(row)
                elif isinstance(row, dict):
                    texts.append(str(row.get("text", "")))
                else:
                    texts.append(_render_chat_text(row))
            text = "\n".join(texts)
            ids = _encode(tokenizer, text)
            total_nll, total_tokens, windows = _lm_loss_from_ids(raw, ids, cfg, device)
            mean_loss = total_nll / max(total_tokens, 1.0)
            n_bytes = len(text.encode("utf-8"))
            bpb = total_nll / (math.log(2.0) * n_bytes) if n_bytes else None
            result = {
                "benchmark": benchmark.name, "n": windows, "n_total": n_total,
                "skipped": 0, "coverage": 1.0 if n_total else 0.0,
                "tokens": total_tokens, "bytes": n_bytes,
                "loss": mean_loss, "ppl": math.exp(min(mean_loss, 20.0)),
                "bpb": bpb, "accuracy": None, "ci_low": None, "ci_high": None,
                "invalid_rate": None,
                "predictions": str(output_jsonl) if output_jsonl else None,
            }
            if output_jsonl is not None:
                path = Path(output_jsonl)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8"
                )
            return result

        for index, row in enumerate(stream):
            if limit is not None and index >= limit:
                break
            n_total += 1
            record: dict[str, Any] = {"id": f"{benchmark.name}-{index}"}
            if benchmark.task_type == "lm":
                if isinstance(row, str):
                    text = row
                    ids = _encode(tokenizer, text)
                elif isinstance(row, dict):
                    text = str(row.get("text", ""))
                    ids = _encode(tokenizer, text)
                else:
                    messages = row
                    text = _render_chat_text(messages)
                    ids = _encode(tokenizer, text)
                total_nll, total_tokens, windows = _lm_loss_from_ids(raw, ids, cfg, device)
                if total_tokens <= 0:
                    skipped += 1
                    continue
                record.update({
                    "loss": total_nll / total_tokens, "nll": total_nll,
                    "tokens": total_tokens, "windows": windows,
                    "bytes": len(text.encode("utf-8")),
                    "correct": None, "prediction": None, "target": None,
                    "invalid": None, "error": None,
                })
                rows.append(record)
                continue

            messages = row
            target = _target_from_messages(messages, benchmark.task_type)
            prompt_ids_list = encode_prompt(messages[:-1], tokenizer)
            prompt_len = len(prompt_ids_list)
            if prompt_len == 0 or prompt_len >= cfg.model.max_seq_len:
                skipped += 1
                record.update({
                    "loss": None, "nll": None, "tokens": 0.0,
                    "prompt": decode_tokens(tokenizer, prompt_ids_list),
                    "prediction": None, "target": target, "correct": False,
                    "invalid": True,
                    "error": "prompt_too_long" if prompt_len else "empty_prompt",
                })
                rows.append(record)
                continue

            # Loss is teacher-forced over the answer only, and only when the
            # complete prompt + answer + EOS fits.  Generation still proceeds
            # whenever the prompt itself fits.
            answer_ids = _encode(tokenizer, str(messages[-1]["content"]))
            full = prompt_ids_list + list(answer_ids) + [int(tokenizer.eos_token_id)]
            loss_sum: float | None = None
            n = 0.0
            if 2 <= len(full) <= cfg.model.max_seq_len + 1:
                input_ids = torch.tensor(full[:-1], dtype=torch.long)
                targets = torch.tensor(full[1:], dtype=torch.long)
                mask = torch.tensor(
                    [0] * prompt_len + [1] * (len(answer_ids) + 1),
                    dtype=torch.float32,
                )[1:]
                with autocast_context(device, cfg.train.precision):
                    out = raw(
                        input_ids[None].to(device), targets=targets[None].to(device),
                        loss_mask=mask[None].to(device),
                        attention_mask=torch.ones_like(input_ids)[None].to(device),
                    )
                n = float(out.diagnostics["n_valid"].item())
                loss_sum = float(out.diagnostics["final_cce_sum"].item())

            max_new = min(benchmark.max_new_tokens, cfg.model.max_seq_len - prompt_len)
            prediction = None
            continuation = ""
            error: str | None = None
            if max_new <= 0:
                error = "no_generation_budget"
            else:
                prompt_tensor = torch.tensor(
                    prompt_ids_list, dtype=torch.long, device=device
                )[None]
                generated = raw.generate(
                    prompt_tensor, max_new_tokens=max_new,
                    eos_id=int(tokenizer.eos_token_id),
                    temperature=cfg.eval_temperature,
                    top_k=None if cfg.eval_temperature <= 0 else 50,
                    top_p=None if cfg.eval_temperature <= 0 else 0.9,
                )
                continuation = decode_tokens(tokenizer, generated[0, prompt_len:].tolist())
                prediction = _prediction_from_text(continuation, benchmark.task_type)
            if target is None and error is None:
                error = "missing_target"
            correct = (
                _is_correct(prediction, target, benchmark.task_type)
                if error is None else False
            )
            record.update({
                "loss": (loss_sum / n) if loss_sum is not None and n > 0 else None,
                "nll": loss_sum, "tokens": n,
                "prompt": decode_tokens(tokenizer, prompt_ids_list),
                "prediction": prediction, "target": target,
                "raw_prediction": continuation, "correct": correct,
                "invalid": prediction is None or target is None,
                "error": error,
            })
            rows.append(record)
    finally:
        raw.train(was_training)

    if output_jsonl is not None:
        path = Path(output_jsonl)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for record in rows:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    total_tokens = sum(r.get("tokens") or 0.0 for r in rows)
    total_nll = sum(r.get("nll") or 0.0 for r in rows)
    mean_loss = total_nll / max(total_tokens, 1.0)

    if benchmark.task_type == "lm":
        total_bytes = sum(r.get("bytes") or 0 for r in rows)
        bpb = total_nll / (math.log(2.0) * total_bytes) if total_bytes else None
        return {
            "benchmark": benchmark.name, "n": len(rows), "n_total": n_total,
            "skipped": skipped, "coverage": len(rows) / max(n_total, 1),
            "loss": mean_loss, "ppl": math.exp(min(mean_loss, 20.0)), "bpb": bpb,
            "accuracy": None, "ci_low": None, "ci_high": None,
            "invalid_rate": None,
            "predictions": str(output_jsonl) if output_jsonl else None,
        }

    correct = sum(1 for r in rows if r.get("correct") is True)
    n = len(rows)
    accuracy = correct / n if n else 0.0
    low, high = wilson_interval(correct, n)
    invalid = sum(1 for r in rows if r.get("invalid"))
    errors = sum(1 for r in rows if r.get("error") is not None)
    prompt_too_long = sum(1 for r in rows if r.get("error") == "prompt_too_long")
    return {
        "benchmark": benchmark.name, "n": n, "n_total": n_total,
        "skipped": errors, "coverage": (n - errors) / n if n else 0.0,
        "prompt_too_long": prompt_too_long,
        "accuracy": accuracy, "ci_low": low, "ci_high": high,
        "invalid_rate": invalid / n if n else 0.0,
        "loss": mean_loss, "ppl": math.exp(min(mean_loss, 20.0)),
        "predictions": str(output_jsonl) if output_jsonl else None,
    }


def run_evaluation(
    cfg: ExperimentConfig, model: nn.Module, tokenizer: Any, device: torch.device,
    names: Sequence[str] | None = None, output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a list of benchmarks and return a JSON-serializable summary."""
    names = list(names) if names else list(BENCHMARKS)
    unknown = [n for n in names if n not in BENCHMARKS]
    if unknown:
        raise ValueError(f"Unknown benchmarks: {unknown}; choose from {list(BENCHMARKS)}")
    out_dir = Path(output_dir or (Path(cfg.output_dir) / cfg.run_name))
    results: dict[str, Any] = {}
    for name in names:
        pred_path = out_dir / f"eval_{name}.jsonl" if cfg.save_predictions else None
        LOGGER.info("Evaluating %s on official split '%s'", name, BENCHMARKS[name].split)
        result = evaluate_benchmark(
            model, tokenizer, cfg, BENCHMARKS[name], device, output_jsonl=pred_path
        )
        results[name] = result
        if result["accuracy"] is not None:
            LOGGER.info(
                "%s: acc %.4f [%.4f, %.4f], invalid %.3f, n=%d/%d, coverage=%.3f, skipped=%d",
                name, result["accuracy"], result["ci_low"], result["ci_high"],
                result["invalid_rate"], result["n"], result["n_total"],
                result["coverage"], result["skipped"],
            )
        else:
            LOGGER.info(
                "%s: loss %.4f, ppl %.2f, bpb=%s, n=%d/%d, skipped=%d",
                name, result["loss"], result["ppl"],
                f"{result['bpb']:.4f}" if result.get("bpb") is not None else "n/a",
                result["n"], result["n_total"], result["skipped"],
            )
    summary_path = out_dir / "eval_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    LOGGER.info("Wrote evaluation summary to %s", summary_path)
    return results


# ---------------------------------------------------------------------------
# Rejection-sampling fine-tuning (STaR / RFT / ReST family)
# ---------------------------------------------------------------------------


@torch.no_grad()
def mine_rejection_samples(
    model: nn.Module, tokenizer: Any, cfg: ExperimentConfig, device: torch.device,
    limit: int | None = None, output_path: str | Path | None = None,
) -> dict[str, int]:
    """Sample GSM8K solutions, keep trajectories whose boxed answer is right.

    This is expert iteration/rejection-sampling fine-tuning, not policy-gradient
    RL: there is no reward model, no value function, and no policy gradient.
    The kept trajectories are later used as ordinary supervised targets.
    """
    raw = unwrap_model(model)
    was_training = raw.training
    raw.eval()
    out_path = Path(output_path or cfg.mined_data_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Train split only: mining the test set would leak GSM8K evaluation rows.
    stream = GSM8K_TRAIN_SPEC.factory(
        split="train", revision=None, shard_id=0, num_shards=1, seed=cfg.train.seed,
    )
    limit = cfg.mine_limit if limit is None else limit
    attempted = kept = invalid = 0
    seen: set[str] = set()

    try:
        with out_path.open("w", encoding="utf-8") as fh:
            for index, row in enumerate(stream):
                if index >= limit:
                    break
                messages = row
                target_text = _target_from_messages(messages, "math")
                target = parse_number(target_text)
                if target is None:
                    continue
                prompt_ids = encode_prompt(messages[:-1], tokenizer)
                if not prompt_ids or len(prompt_ids) >= cfg.model.max_seq_len:
                    continue
                prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                outputs = raw.generate(
                    prompt,
                    max_new_tokens=min(256, cfg.model.max_seq_len - len(prompt_ids)),
                    eos_id=int(tokenizer.eos_token_id),
                    temperature=cfg.mine_temperature,
                    top_k=50,
                    top_p=cfg.mine_top_p,
                    num_return_sequences=cfg.mine_samples_per_prompt,
                )
                for row_idx in range(outputs.shape[0]):
                    attempted += 1
                    text = decode_tokens(tokenizer, outputs[row_idx, len(prompt_ids):].tolist())
                    prediction_text = _prediction_from_text(text, "math")
                    prediction = parse_number(prediction_text)
                    if prediction is None:
                        invalid += 1
                        continue
                    if prediction != target:
                        continue
                    key = f"{index}:{prediction}"
                    if key in seen:
                        continue
                    seen.add(key)
                    kept += 1
                    record = {
                        "messages": messages[:-1] + [{"role": "assistant", "content": text}],
                        "meta": {
                            "source": "gsm8k-train", "split": "train",
                            "index": index,
                            "target": str(target), "prediction": str(prediction),
                        },
                    }
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                if (index + 1) % 50 == 0:
                    LOGGER.info(
                        "mined %d/%d questions | kept %d | invalid %d",
                        index + 1, limit, kept, invalid,
                    )
    finally:
        raw.train(was_training)
    LOGGER.info(
        "Rejection sampling: attempted=%d kept=%d invalid=%d -> %s",
        attempted, kept, invalid, out_path,
    )
    return {"attempted": attempted, "kept": kept, "invalid": invalid}


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


def unwrap_model(model: nn.Module) -> nn.Module:
    """Strip DDP and torch.compile wrappers for state_dict and generation."""
    raw = model
    if hasattr(raw, "module"):
        raw = raw.module
    if hasattr(raw, "_orig_mod"):
        raw = raw._orig_mod
    return raw


def upload_checkpoints_to_hf(
    repo_id: str,
    run_name: str,
    folder: str | Path,
    filenames: Sequence[str],
    step: int,
    *,
    repo_type: str = "model",
    api: Any | None = None,
) -> bool:
    """Best-effort upload of just-written checkpoint files to a Hub repo.

    ``repo_type`` is ``"dataset"`` (default) or ``"model"``.  Only the named
    files are included in the commit, under ``<repo_id>/<run_name>/``.  Any
    import, auth, or network error is logged as a warning and returns ``False``
    so a storage failure cannot abort training.  ``api`` is injectable for the
    offline self-tests.
    """
    files = list(filenames)
    if not files:
        return False
    if repo_type not in ("dataset", "model"):
        LOGGER.warning("HF checkpoint upload skipped: invalid repo_type %r", repo_type)
        return False
    if api is None:
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            LOGGER.warning(
                "HF checkpoint upload skipped: huggingface_hub is not installed (%s)",
                exc,
            )
            return False
        try:
            api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        except Exception as exc:
            LOGGER.warning("HF checkpoint upload skipped: %s", exc)
            return False
    try:
        api.upload_folder(
            folder_path=str(folder),
            repo_id=repo_id,
            repo_type=repo_type,
            path_in_repo=run_name,
            allow_patterns=files,
            commit_message=f"Checkpoint {run_name} step {step}",
        )
    except Exception as exc:
        LOGGER.warning(
            "HF checkpoint upload failed at step %d (training continues): %s",
            step,
            exc,
        )
        return False
    LOGGER.info(
        "Uploaded %s to Hugging Face %s %s/%s",
        ", ".join(files), repo_type, repo_id, run_name,
    )
    return True


def _reduce_sum_scalar(value: float, device: torch.device, world_size: int) -> float:
    """All-reduce a Python scalar sum when running under torch.distributed."""
    if (
        world_size <= 1
        or not torch.distributed.is_available()
        or not torch.distributed.is_initialized()
    ):
        return float(value)
    tensor = torch.tensor([float(value)], dtype=torch.float64, device=device)
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
    return float(tensor.item())


def _reduce_max_flag(flag: bool, device: torch.device, world_size: int) -> bool:
    """All-reduce a boolean OR as MAX so every rank makes the same skip decision."""
    if (
        world_size <= 1
        or not torch.distributed.is_available()
        or not torch.distributed.is_initialized()
    ):
        return bool(flag)
    tensor = torch.tensor([1.0 if flag else 0.0], dtype=torch.float32, device=device)
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.MAX)
    return bool(tensor.item())


def _to_python_scalar(value: Any) -> Any:
    """Convert tensor/NumPy scalars to plain Python values for logging."""
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _json_safe(value: Any) -> Any:
    """Recursively make a value strict-JSON serializable (non-finite -> null)."""
    value = _to_python_scalar(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _peak_rss_bytes() -> float | None:
    """Best-effort process peak resident set size in bytes."""
    try:
        import resource
    except ImportError:
        pass
    else:
        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # Linux reports KiB; macOS reports bytes.
        return rss if sys.platform == "darwin" else rss * 1024.0
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            process = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                process, ctypes.byref(counters), counters.cb
            ):
                return float(counters.PeakWorkingSetSize)
        except Exception:
            return None
    return None


def _memory_metrics(device: torch.device) -> dict[str, float]:
    """Peak/current accelerator and host memory readings for metrics logs."""
    metrics: dict[str, float] = {}
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            metrics["perf/gpu_memory_allocated_bytes"] = float(
                torch.cuda.memory_allocated(device)
            )
            metrics["perf/gpu_memory_reserved_bytes"] = float(
                torch.cuda.memory_reserved(device)
            )
            metrics["perf/peak_gpu_memory_allocated_bytes"] = float(
                torch.cuda.max_memory_allocated(device)
            )
            metrics["perf/peak_gpu_memory_reserved_bytes"] = float(
                torch.cuda.max_memory_reserved(device)
            )
        except Exception:
            pass
    elif device.type == "mps" and hasattr(torch, "mps"):
        try:
            current = getattr(torch.mps, "current_allocated_memory", None)
            if current is not None:
                metrics["perf/mps_memory_allocated_bytes"] = float(current())
            driver = getattr(torch.mps, "driver_allocated_memory", None)
            if driver is not None:
                metrics["perf/mps_memory_driver_allocated_bytes"] = float(driver())
        except Exception:
            pass
    rss = _peak_rss_bytes()
    if rss is not None:
        metrics["perf/peak_rss_bytes"] = rss
    return metrics


class Logger:
    """Durable JSONL metrics + optional W&B wrapper.

    Every record is appended to ``metrics.jsonl`` (when ``metrics_path`` is
    supplied) even if W&B is disabled, unavailable, or fails.  W&B receives
    the same scalar metrics live; at finish the JSONL file is also attached
    as a W&B artifact when W&B is active.
    """

    def __init__(self, project: str, run_name: str, mode: str, config: dict,
                 job_type: str = "train", run_id: str | None = None,
                 resume: bool | str | None = None,
                 metrics_path: str | Path | None = None,
                 group: str | None = None):
        self.run = None
        self._wandb = None
        self._run_name = run_name
        self._started = time.perf_counter()
        self._wandb_error_logged = False
        self._metrics_path = Path(metrics_path) if metrics_path is not None else None
        self._metrics_fp = None
        if self._metrics_path is not None:
            try:
                self._metrics_path.parent.mkdir(parents=True, exist_ok=True)
                self._metrics_fp = self._metrics_path.open(
                    "a", encoding="utf-8"
                )
            except OSError as exc:
                LOGGER.warning(
                    "Could not open metrics log %s: %s", self._metrics_path, exc
                )
                self._metrics_path = None
        if mode == "disabled":
            return
        try:
            import wandb
        except ImportError:
            LOGGER.warning("wandb is not installed; W&B logging disabled")
            return
        if os.environ.get("WANDB_DISABLED", "").lower() in {"1", "true", "yes"}:
            LOGGER.warning("WANDB_DISABLED is set; W&B logging disabled")
            return
        self._wandb = wandb
        init_kwargs: dict[str, Any] = dict(
            project=project, name=run_name, mode=mode, config=config, job_type=job_type,
        )
        if run_id:
            init_kwargs["id"] = run_id
        if resume:
            init_kwargs["resume"] = "allow" if resume is True else resume
        if group:
            init_kwargs["group"] = group
        try:
            self.run = wandb.init(**init_kwargs)
        except Exception as exc:
            self.run = None
            self._wandb = None
            LOGGER.warning(
                "W&B initialization failed (%s); continuing with local metrics only",
                exc,
            )

    @property
    def metrics_path(self) -> Path | None:
        return self._metrics_path

    def _write_record(self, record: dict[str, Any]) -> None:
        if self._metrics_fp is None:
            return
        try:
            line = json.dumps(
                _json_safe(record), ensure_ascii=False, allow_nan=False,
                separators=(",", ":"),
            )
            self._metrics_fp.write(line + "\n")
            self._metrics_fp.flush()
        except Exception as exc:
            LOGGER.warning("Could not write metrics.jsonl record: %s", exc)

    def _warn_wandb(self, exc: Exception) -> None:
        if not self._wandb_error_logged:
            LOGGER.warning("W&B logging error (local metrics continue): %s", exc)
            self._wandb_error_logged = True

    def _base_record(self, step: int, kind: str) -> dict[str, Any]:
        return {
            "step": int(step),
            "type": kind,
            "timestamp": _utc_timestamp(),
            "session_time_sec": float(time.perf_counter() - self._started),
        }

    def log(self, metrics: dict[str, Any], step: int, *, kind: str = "metrics") -> None:
        """Append a scalar metric record locally and send it to W&B."""
        plain = {str(k): _to_python_scalar(v) for k, v in metrics.items()}
        record = self._base_record(step, kind)
        nonfinite = [
            key for key, value in plain.items()
            if isinstance(value, float) and not math.isfinite(value)
        ]
        record.update(plain)
        if nonfinite:
            record["nonfinite_metrics"] = nonfinite
        self._write_record(record)
        if self.run is not None:
            try:
                self.run.log(plain, step=int(step))
            except Exception as exc:
                self._warn_wandb(exc)

    def log_event(self, event: str, payload: dict[str, Any] | None = None,
                  step: int = 0) -> None:
        """Record a lifecycle/warning event in JSONL and numeric fields to W&B."""
        record = self._base_record(step, "event")
        record["event"] = event
        data = dict(payload or {})
        for reserved in ("step", "type", "event", "timestamp", "session_time_sec"):
            data.pop(reserved, None)
        record.update(data)
        self._write_record(record)
        if self.run is not None:
            numeric = {
                f"event/{event}/{key}": float(value)
                for key, value in data.items()
                if isinstance(value, (bool, int, float))
                and (not isinstance(value, float) or math.isfinite(value))
            }
            if numeric:
                try:
                    self.run.log(numeric, step=int(step))
                except Exception as exc:
                    self._warn_wandb(exc)

    def log_text(self, key: str, text: str, step: int) -> None:
        record = self._base_record(step, "text")
        record["key"] = key
        record["text"] = text
        self._write_record(record)
        if self.run is not None:
            try:
                import html

                self.run.log(
                    {key: self._wandb.Html(f"<pre>{html.escape(text)}</pre>")},
                    step=int(step),
                )
            except Exception as exc:
                self._warn_wandb(exc)

    def flush(self) -> None:
        if self._metrics_fp is not None:
            try:
                self._metrics_fp.flush()
            except OSError:
                pass

    def _artifact_name(self) -> str:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "-", self._run_name).strip("-_")
        return f"{safe or 'run'}-metrics"

    def finish(self) -> None:
        if self.run is not None:
            if self._metrics_path is not None and self._metrics_path.exists():
                try:
                    artifact = self._wandb.Artifact(
                        name=self._artifact_name(), type="metrics"
                    )
                    artifact.add_file(str(self._metrics_path))
                    self.run.log_artifact(artifact)
                except Exception as exc:
                    LOGGER.warning("W&B metrics artifact upload failed: %s", exc)
            try:
                self.run.finish()
            except Exception as exc:
                LOGGER.warning("W&B finish failed: %s", exc)
            self.run = None
        self.flush()
        if self._metrics_fp is not None:
            try:
                self._metrics_fp.close()
            except OSError:
                pass
            self._metrics_fp = None


def lr_scale(train: TrainConfig, step: int) -> float:
    """LR multiplier for the update that follows ``step`` completed updates.

    This is the ``LambdaLR`` convention: ``step`` is 0 for the first update.
    See the module docstring for the formulas in 1-based update indices.
    """
    if step < train.warmup_steps:
        return (step + 1) / train.warmup_steps
    floor = train.min_lr_ratio
    if train.schedule == "wsd":
        if step < train.decay_start:
            return 1.0
        p = min(1.0, (step + 1 - train.decay_start) / (train.steps - train.decay_start))
        if train.decay_shape == "linear":
            shape = 1.0 - p
        elif train.decay_shape == "cosine":
            shape = 0.5 * (1.0 + math.cos(math.pi * p))
        else:  # "1-sqrt"
            shape = 1.0 - math.sqrt(p)
    else:
        progress = min(1.0, (step - train.warmup_steps) / max(1, train.steps - train.warmup_steps))
        shape = 0.5 * (1.0 + math.cos(math.pi * progress))
    return floor + (1.0 - floor) * shape


class WeightEMA:
    """Debiased exponential moving average of a model's parameters.

    ``weight_sum`` (``Z_t``) is stored rather than recomputed as
    ``(1 - beta**t) / (1 - beta)``, so the average stays correctly normalized
    if ``decay`` is changed on resume.  ``model`` must be unwrapped.  Every
    DDP rank holds an identical copy because the parameters are identical.
    """

    def __init__(self, model: nn.Module, decay: float):
        if not 0.0 <= decay < 1.0:
            raise ValueError("EMA decay must be in [0, 1)")
        self.decay = float(decay)
        self.weight_sum = 0.0
        self.num_updates = 0
        # Placeholder values: the first update has weight 1 and replaces them.
        self.shadow = {name: p.detach().clone() for name, p in model.named_parameters()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.weight_sum = self.decay * self.weight_sum + 1.0
        self.num_updates += 1
        weight = 1.0 / self.weight_sum
        for name, param in model.named_parameters():
            self.shadow[name].lerp_(param.detach(), weight)

    @contextlib.contextmanager
    def applied_to(self, model: nn.Module) -> Iterator[None]:
        """Temporarily load the average into ``model``; always restores."""
        if self.num_updates == 0:
            raise RuntimeError("EMA has no updates yet")
        params = dict(model.named_parameters())
        backup = {name: p.detach().clone() for name, p in params.items()}
        try:
            with torch.no_grad():
                for name, param in params.items():
                    param.copy_(self.shadow[name])
            yield
        finally:
            with torch.no_grad():
                for name, param in params.items():
                    param.copy_(backup[name])

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay, "weight_sum": self.weight_sum,
            "num_updates": self.num_updates, "shadow": self.shadow,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        shadow = state["shadow"]
        if set(shadow) != set(self.shadow) or any(
            shadow[name].shape != value.shape for name, value in self.shadow.items()
        ):
            raise ValueError("EMA parameter names or shapes do not match the model")
        for name, value in self.shadow.items():
            value.copy_(shadow[name])
        if float(state["decay"]) != self.decay:
            LOGGER.warning("EMA decay changed from %g to %g", state["decay"], self.decay)
        self.weight_sum = float(state["weight_sum"])
        self.num_updates = int(state["num_updates"])


def select_checkpoint_weights(
    payload: dict[str, Any], state: dict[str, torch.Tensor], choice: str
) -> dict[str, torch.Tensor]:
    """Return ``state``, with EMA parameters substituted when selected."""
    if choice == "auto":
        choice = payload.get("selected_weights", "raw")
    if choice == "raw":
        return state
    ema = payload.get("ema")
    if not ema or int(ema.get("num_updates", 0)) == 0:
        raise ValueError("EMA weights requested but the checkpoint has none")
    unknown = set(ema["shadow"]) - set(state)
    if unknown:
        raise ValueError(f"EMA entries missing from the model state: {sorted(unknown)[:4]}")
    LOGGER.info("Using EMA weights (decay %g, %d updates)", ema["decay"], ema["num_updates"])
    return {**state, **ema["shadow"]}


def best_validation_score(metrics: dict[str, float]) -> tuple[float, str]:
    """Lower of the raw and EMA validation losses; ties and NaN EMA go to raw."""
    raw = metrics["val_loss"]
    ema = metrics.get("val_ema_loss", float("nan"))
    if math.isfinite(ema) and not raw <= ema:
        return ema, "ema"
    return raw, "raw"


class MuonAdamW(torch.optim.Optimizer):
    """``torch.optim.Muon`` and AdamW behind one Optimizer.

    The LR scheduler, GradScaler and checkpoint code see a single set of
    ``param_groups`` and ``state``.  ``step`` lends each inner optimizer its own
    groups; re-linking every call keeps this valid after ``load_state_dict``.
    """

    def __init__(self, muon: torch.optim.Optimizer, adamw: torch.optim.Optimizer):
        groups = [{**g, "kind": "muon"} for g in muon.param_groups]
        groups += [{**g, "kind": "adamw"} for g in adamw.param_groups]
        super().__init__(groups, {})
        self._inner = {"muon": muon, "adamw": adamw}

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for kind, inner in self._inner.items():
            inner.param_groups = [g for g in self.param_groups if g["kind"] == kind]
            inner.state = self.state
            inner.step()
        return loss


# PyTorch < 2.9 has no torch.optim.Muon.  Guard the subclass so importing
# this module still works there and _build_optimizer can raise its clear
# version error when --optimizer muon is requested.
if getattr(torch.optim, "Muon", None) is not None:
    class Float32Muon(torch.optim.Muon):
        """``torch.optim.Muon`` with Newton-Schulz in float32 instead of bfloat16.

        For GPUs limited to fp16.  Hyperparameters, update rule and state keys match
        the parent, so checkpoints are interchangeable.  float32 is used rather than
        fp16 because small unscaled gradients can flush to zero in half precision.
        """

        @torch.no_grad()
        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                mu = group["momentum"]
                a, b, c = group["ns_coefficients"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p.grad)
                    buf = state["momentum_buffer"]
                    buf.lerp_(p.grad, 1 - mu)
                    x = (p.grad.lerp(buf, mu) if group["nesterov"] else buf).float()
                    rows, cols = p.shape
                    if rows > cols:
                        x = x.T
                    x = x / x.norm().clamp(min=group["eps"])
                    for _ in range(group["ns_steps"]):
                        gram = x @ x.T
                        x = a * x + (b * gram + c * gram @ gram) @ x
                    if rows > cols:
                        x = x.T
                    kind = group["adjust_lr_fn"]
                    if kind == "match_rms_adamw":
                        scale = 0.2 * math.sqrt(max(rows, cols))
                    elif kind == "spectral_unclamped":
                        scale = math.sqrt(rows / cols)
                    else:  # "original"
                        scale = math.sqrt(max(1.0, rows / cols))
                    lr = float(group["lr"])
                    p.mul_(1 - lr * group["weight_decay"])
                    p.add_(x, alpha=-lr * scale)
            return loss
else:  # pragma: no cover - exercised only on PyTorch < 2.9
    Float32Muon = None  # type: ignore[assignment,misc]


def is_muon_param(name: str, param: torch.Tensor) -> bool:
    """Hidden-layer matrices only: no embeddings, output or halting heads."""
    excluded = ("embed", "norm", "bias", "lm_head", "halt_head")
    return param.ndim == 2 and not any(tag in name for tag in excluded)


class Trainer:
    """One training loop for all phases and architectures.

    The loop is step-based (not epoch-based), which matches how modern LM
    training budgets are specified.  ``grad_accum`` microbatches produce one
    optimizer step; the loss is divided by ``grad_accum`` before backward.
    """

    ema: WeightEMA | None = None

    def __init__(
        self, model: nn.Module, tokenizer: Any, cfg: ExperimentConfig,
        train_loader: DataLoader, val_batches: list[dict[str, torch.Tensor]],
        device: torch.device, logger: Logger, rank: int = 0, world_size: int = 1,
    ):
        self.model = model
        self.raw_model = unwrap_model(model)
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.train_loader = train_loader
        self.val_batches = val_batches
        self.device = device
        self.logger = logger
        self.rank = rank
        self.world_size = world_size
        self.step = 0
        self.best_val = float("inf")
        self.bad_steps = 0
        self.history: list[dict[str, float]] = []

        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        self.scaler = make_grad_scaler(device, cfg.train.precision)
        if cfg.train.ema:
            self.ema = WeightEMA(self.raw_model, cfg.train.ema_decay)
        self._log_schedule()

    def _log_schedule(self) -> None:
        train = self.cfg.train
        if train.schedule == "wsd":
            LOGGER.info(
                "WSD: warmup 1-%d, full LR through step %d, %s cooldown %d-%d "
                "to %g x lr",
                train.warmup_steps, train.decay_start, train.decay_shape,
                train.decay_start + 1, train.steps, train.min_lr_ratio,
            )
            if train.min_lr_ratio > 0.1:
                LOGGER.warning(
                    "WSD cooldown stops at %g x lr; cooldowns normally end near 0 "
                    "(e.g. --min-lr-ratio 0.01)", train.min_lr_ratio,
                )
        if not train.ema:
            return
        window = 1.0 / (1.0 - train.ema_decay)
        start = max(train.ema_start_step, train.decay_start if train.schedule == "wsd" else 0)
        if train.ema_start_step >= train.steps:
            LOGGER.warning("ema_start_step >= steps: the EMA will never be updated")
        elif window > train.steps - start:
            LOGGER.warning(
                "EMA time constant 1/(1-decay)=%.0f exceeds the %d-step %s; the "
                "average will retain much older, noisier weights",
                window, train.steps - start,
                "cooldown" if train.schedule == "wsd" else "averaging span",
            )

    # ---- construction ----

    def _build_optimizer(self) -> torch.optim.Optimizer:
        train = self.cfg.train
        use_muon = train.optimizer == "muon"
        if use_muon and getattr(torch.optim, "Muon", None) is None:
            raise RuntimeError(
                f"--optimizer muon needs torch.optim.Muon; torch {torch.__version__} "
                "does not provide it. Upgrade PyTorch."
            )
        muon: list[nn.Parameter] = []
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if use_muon and is_muon_param(name, param):
                muon.append(param)
            # Decay matrix weights only; never embeddings, norms, or biases.
            elif param.ndim >= 2 and not any(tag in name for tag in ("embed", "norm", "bias")):
                decay.append(param)
            else:
                no_decay.append(param)
        groups = [
            {"params": params, "weight_decay": wd}
            for params, wd in ((decay, train.weight_decay), (no_decay, 0.0))
            if params
        ]
        kwargs = dict(
            lr=train.lr,
            betas=(train.beta1, train.beta2),
            eps=train.adam_eps,
        )
        adamw = None
        if self.device.type == "cuda":
            try:
                adamw = torch.optim.AdamW(groups, fused=True, **kwargs)
            except (RuntimeError, TypeError):
                LOGGER.warning("fused AdamW unavailable; using the standard kernel")
        if adamw is None:
            adamw = torch.optim.AdamW(groups, **kwargs)
        if not use_muon:
            return adamw
        if not muon:
            raise ValueError("--optimizer muon found no hidden-layer matrices")
        LOGGER.info(
            "Muon: %d matrices (%d params); AdamW: %d tensors (%d params) | "
            "lr=%g wd=%g momentum=%g nesterov=%s ns_steps=%d "
            "adjust_lr_fn=%s",
            len(muon), sum(p.numel() for p in muon),
            len(decay) + len(no_decay), sum(p.numel() for p in decay + no_decay),
            train.lr, train.weight_decay, train.muon_momentum,
            train.muon_nesterov, train.muon_ns_steps, train.muon_adjust_lr_fn,
        )
        # Stock Muon hard-codes bfloat16; avoid it unless training in bf16.
        muon_cls = torch.optim.Muon if train.precision == "bf16" else Float32Muon
        return MuonAdamW(
            muon_cls(
                muon,
                lr=train.lr,
                weight_decay=train.weight_decay,
                momentum=train.muon_momentum,
                nesterov=train.muon_nesterov,
                ns_coefficients=train.muon_ns_coefficients,
                eps=train.muon_eps,
                ns_steps=train.muon_ns_steps,
                adjust_lr_fn=train.muon_adjust_lr_fn,
            ),
            adamw,
        )

    def _build_scheduler(self) -> torch.optim.lr_scheduler.LambdaLR:
        return torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, functools.partial(lr_scale, self.cfg.train)
        )

    def _sync_lr_to_schedule(self) -> None:
        """Recompute the next LR from the current config after a resume.

        The optimizer and scheduler states carry the LR computed by the run
        that saved them.  If the decay point or horizon changed (branching a
        WSD cooldown), that value would be used for one update.  With an
        unchanged config this is a no-op.
        """
        scale = lr_scale(self.cfg.train, self.scheduler.last_epoch)
        lrs = [base * scale for base in self.scheduler.base_lrs]
        for group, lr in zip(self.optimizer.param_groups, lrs):
            group["lr"] = lr
        self.scheduler._last_lr = lrs

    def _check_resume_schedule(self, saved: dict[str, Any], step: int) -> None:
        """Reject resume settings that would make the LR jump unintentionally."""
        train = self.cfg.train
        if saved.get("schedule", "cosine") != train.schedule:
            LOGGER.warning(
                "Resuming with schedule=%s but the checkpoint used %s",
                train.schedule, saved.get("schedule", "cosine"),
            )
        if saved.get("ema") and not train.ema:
            LOGGER.warning(
                "The checkpoint has an EMA but train.ema=false; it will be dropped "
                "from new checkpoints (pass --ema to keep it)"
            )
        if train.schedule != "wsd":
            return
        old_warmup = saved.get("warmup_steps")
        if old_warmup not in (None, train.warmup_steps) and step < train.warmup_steps:
            raise ValueError(
                f"Resuming at step {step} would (re-)enter a {train.warmup_steps}-step "
                f"warmup; the checkpoint used {old_warmup}. Pass "
                f"--warmup-steps-override {old_warmup}."
            )
        if (saved.get("schedule") == "wsd"
                and saved.get("decay_start") != train.decay_start
                and train.decay_start < step):
            raise ValueError(
                f"decay_start={train.decay_start} is before the resumed step {step}, "
                "which would jump into the middle of a cooldown. Pass "
                f"--decay-start-step {step} or later."
            )

    # ---- checkpointing ----

    @staticmethod
    def _strip_prefixes(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in state.items()
        }

    def _resize_embeddings(self, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Resize embedding/head rows when the tokenizer vocabulary changed."""
        key = "embed.weight"
        if key not in state:
            return state
        old_rows, new_rows = state[key].shape[0], self.raw_model.embed.weight.shape[0]
        if old_rows == new_rows:
            return state
        LOGGER.warning("Resizing embeddings from %d to %d rows", old_rows, new_rows)
        kept = min(old_rows, new_rows)
        with torch.no_grad():
            self.raw_model.embed.weight[:kept].copy_(state[key][:kept])
            if self.raw_model.embed.padding_idx is not None:
                self.raw_model.embed.weight[self.raw_model.embed.padding_idx].zero_()
        # Keep correctly shaped entries so load_state_dict does not report the
        # already-copied parameters as missing.
        state[key] = self.raw_model.embed.weight.detach().cpu()
        head = getattr(self.raw_model, "lm_head", None)
        if head is not None and "lm_head.weight" in state:
            with torch.no_grad():
                head.weight[:kept].copy_(state["lm_head.weight"][:kept])
            state["lm_head.weight"] = head.weight.detach().cpu()
        return state

    def _upload_checkpoint(self, out: Path, filenames: list[str], step: int) -> None:
        train = self.cfg.train
        if self.rank != 0 or not train.hf_upload:
            return
        if not train.hf_repo_id:
            LOGGER.warning(
                "train.hf_upload=true but train.hf_repo_id is empty; skipping upload at step %d",
                step,
            )
            return
        ok = upload_checkpoints_to_hf(
            repo_id=train.hf_repo_id,
            run_name=self.cfg.run_name,
            folder=out,
            filenames=filenames,
            step=step,
            repo_type=train.hf_repo_type,
        )
        self.logger.log_event(
            "hf_upload",
            {
                "ok": bool(ok),
                "file_count": len(filenames),
                "files": list(filenames),
                "repo_type": train.hf_repo_type,
            },
            step=step,
        )

    def save(
        self, step: int, epoch: int = 0, is_best: bool = False,
        best_weights: str = "raw",
    ) -> None:
        if self.rank != 0:
            return
        out = Path(self.cfg.output_dir) / self.cfg.run_name
        out.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.raw_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "step": step,
            "epoch": epoch,
            "best_val": self.best_val,
            "config": self.cfg.to_dict(),
            "rng": get_rng_state(),
            "tokenizer_sha256": sha256_file(self.cfg.tokenizer_path),
            # "model" is always the raw training weights, so resume is exact.
            "selected_weights": "raw",
        }
        if self.ema is not None:
            payload["ema"] = self.ema.state_dict()
        written = ["last.pt", "config.json"]
        atomic_torch_save(payload, out / "last.pt")
        if is_best:
            atomic_torch_save({**payload, "selected_weights": best_weights}, out / "best.pt")
            written.append("best.pt")
        train = self.cfg.train
        if train.schedule == "wsd" and step == train.decay_start:
            # Branch point for other horizons; exempt from step_*.pt rotation.
            atomic_torch_save(payload, out / "stable_end.pt")
            written.append("stable_end.pt")
        if step % self.cfg.train.checkpoint_every == 0:
            step_file = f"step_{step:07d}.pt"
            atomic_torch_save(payload, out / step_file)
            written.append(step_file)
            checkpoints = sorted(out.glob("step_*.pt"))
            for old in checkpoints[: max(0, len(checkpoints) - self.cfg.train.keep_last_n)]:
                old.unlink(missing_ok=True)
        logger = getattr(self, "logger", None)
        if logger is not None:
            logger.log_event(
                "checkpoint",
                {
                    "files": list(written),
                    "is_best": bool(is_best),
                    "best_val": float(self.best_val),
                    "selected_weights": "raw",
                },
                step=step,
            )
            logger.flush()
        if (out / "metrics.jsonl").exists():
            written.append("metrics.jsonl")
        self._upload_checkpoint(out, written, step)

    def load(self, path: str | Path, reset_optimizer: bool = False) -> int:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:  # PyTorch < 2.6
            ckpt = torch.load(path, map_location="cpu")
        except Exception as exc:
            raise RuntimeError(
                f"Could not load checkpoint safely ({exc}); only load trusted files"
            ) from exc

        state = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
        if reset_optimizer:  # weight initialization, not continuation
            state = select_checkpoint_weights(ckpt, state, self.cfg.checkpoint_weights)
        else:
            saved_train = ckpt.get("config", {}).get("train", {})
            self._check_resume_schedule(saved_train, int(ckpt.get("step", 0)))
            saved_optimizer = saved_train.get("optimizer", "adamw")
            if saved_optimizer != self.cfg.train.optimizer:
                raise ValueError(
                    f"Cannot resume a {saved_optimizer} checkpoint with "
                    f"--optimizer {self.cfg.train.optimizer}: optimizer states are "
                    f"incompatible. Resume with --optimizer {saved_optimizer}, or "
                    "start a new run with --init-checkpoint."
                )
        state = self._strip_prefixes(dict(state))
        state = self._resize_embeddings(state)
        load_state_strict(self.raw_model, state, path)

        if not reset_optimizer and "optimizer" in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt["optimizer"])
            except ValueError as exc:
                LOGGER.warning("Optimizer state mismatch (%s); starting fresh", exc)
        if not reset_optimizer and "scheduler" in ckpt:
            try:
                self.scheduler.load_state_dict(ckpt["scheduler"])
            except ValueError as exc:
                LOGGER.warning("Scheduler state mismatch (%s); starting fresh", exc)
            else:
                self._sync_lr_to_schedule()
        if not reset_optimizer and self.ema is not None:
            if "ema" in ckpt:
                try:
                    self.ema.load_state_dict(ckpt["ema"])
                except ValueError as exc:
                    LOGGER.warning("EMA state mismatch (%s); starting fresh", exc)
            else:
                LOGGER.warning("Checkpoint has no EMA state; starting the average now")
        if not reset_optimizer and "scaler" in ckpt:
            try:
                self.scaler.load_state_dict(ckpt["scaler"])
            except (ValueError, KeyError) as exc:
                LOGGER.warning("Scaler state mismatch (%s); starting fresh", exc)
        if not reset_optimizer and "rng" in ckpt:
            set_rng_state(ckpt["rng"])
        # A phase transition starts a new best-checkpoint track; inheriting the
        # pretraining best_val can suppress every SFT "best" save.
        self.best_val = (
            float(ckpt.get("best_val", float("inf")))
            if not reset_optimizer else float("inf")
        )
        step = int(ckpt.get("step", 0)) if not reset_optimizer else 0
        LOGGER.info("Loaded %s at step %d", path, step)
        return step

    # ---- training and evaluation ----

    def _move(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            k: v.to(self.device, non_blocking=True)
            for k, v in batch.items() if isinstance(v, torch.Tensor)
        }

    def evaluate(self) -> dict[str, float]:
        """Validate the raw weights and, once it exists, the EMA."""
        metrics = self._evaluate_current_weights()
        if self.ema is not None and self.ema.num_updates > 0:
            with self.ema.applied_to(self.raw_model):
                averaged = self._evaluate_current_weights()
            for key, value in averaged.items():
                if key in ("val_tokens", "val_batches"):
                    continue
                suffix = key[len("val_"):] if key.startswith("val_") else key
                metrics[f"val_ema_{suffix}"] = value
        return metrics

    def _evaluate_and_checkpoint(self, epoch: int) -> None:
        started = time.perf_counter()
        metrics = self.evaluate()
        eval_seconds = max(time.perf_counter() - started, 1e-9)
        metrics["perf/eval_seconds"] = eval_seconds
        if metrics.get("val_tokens", 0.0) > 0:
            metrics["perf/eval_tokens_per_sec"] = (
                metrics["val_tokens"] / eval_seconds
            )
        metrics.update(_memory_metrics(self.device))
        self.history.append(metrics)
        self.logger.log(metrics, self.step, kind="eval")
        LOGGER.info(
            "eval %d | val_loss %.4f | val_ppl %.1f | tokens %.0f",
            self.step, metrics["val_loss"], metrics["val_ppl"], metrics["val_tokens"],
        )
        if "val_ema_loss" in metrics:
            LOGGER.info(
                "eval %d | ema val_loss %.4f | ema val_ppl %.1f",
                self.step, metrics["val_ema_loss"], metrics["val_ema_ppl"],
            )
        score, weights = best_validation_score(metrics)
        if score < self.best_val:
            self.best_val = score
            self.logger.log_event(
                "best_checkpoint",
                {
                    "best_val": float(score),
                    "selected_weights": weights,
                    "val_loss": float(metrics["val_loss"]),
                    "val_ema_loss": float(metrics.get("val_ema_loss", float("nan"))),
                },
                step=self.step,
            )
            self.save(self.step, epoch, is_best=True, best_weights=weights)

    @torch.no_grad()
    def _evaluate_current_weights(self) -> dict[str, float]:
        was_training = self.model.training
        self.model.eval()
        final_sum = 0.0
        final_n = 0.0
        deep_sum = 0.0
        count = 0
        depth_sums: list[float] = []
        y_rms_sums: list[float] = []
        ponder_sum = 0.0
        expected_depth_sum = 0.0
        mean_steps_sum = 0.0
        has_ponder = has_expected_depth = has_mean_steps = False
        try:
            for batch in self.val_batches:
                batch = self._move(batch)
                with autocast_context(self.device, self.cfg.train.precision):
                    out = self.model(
                        batch["input_ids"], targets=batch["targets"],
                        loss_mask=batch.get("loss_mask"),
                        attention_mask=batch.get("attention_mask"),
                    )
                if out.loss is None:
                    continue
                diag = out.diagnostics
                n = float(diag["n_valid"].item())
                final_sum += float(diag["final_cce_sum"].item())
                deep_sum += float(out.loss.item()) * n
                final_n += n
                count += 1

                step_losses = diag.get("step_losses")
                if step_losses is not None:
                    values = step_losses.detach().float().reshape(-1).cpu().tolist()
                    if len(depth_sums) < len(values):
                        depth_sums.extend([0.0] * (len(values) - len(depth_sums)))
                    for i, value in enumerate(values):
                        depth_sums[i] += float(value) * n
                y_rms = diag.get("y_rms")
                if y_rms is not None and y_rms.numel():
                    values = y_rms.detach().float().reshape(-1).cpu().tolist()
                    if len(y_rms_sums) < len(values):
                        y_rms_sums.extend([0.0] * (len(values) - len(y_rms_sums)))
                    for i, value in enumerate(values):
                        y_rms_sums[i] += float(value) * n
                if "ponder" in diag:
                    ponder_sum += float(diag["ponder"]) * n
                    has_ponder = True
                if "expected_depth" in diag:
                    expected_depth_sum += float(diag["expected_depth"]) * n
                    has_expected_depth = True
                if "mean_steps" in diag:
                    mean_steps_sum += float(diag["mean_steps"]) * n
                    has_mean_steps = True
            # DDP validation shards must be summed before computing metrics;
            # otherwise each rank reports a different 1/world subset.
            if self.world_size > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
                packed = torch.tensor(
                    [
                        final_sum, deep_sum, final_n, float(count),
                        ponder_sum, expected_depth_sum, mean_steps_sum,
                        float(has_ponder), float(has_expected_depth),
                        float(has_mean_steps),
                    ],
                    dtype=torch.float64, device=self.device,
                )
                torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)
                (
                    final_sum, deep_sum, final_n, count,
                    ponder_sum, expected_depth_sum, mean_steps_sum,
                    has_ponder_f, has_expected_f, has_mean_f,
                ) = packed.tolist()
                count = int(count)
                has_ponder = has_ponder_f > 0
                has_expected_depth = has_expected_f > 0
                has_mean_steps = has_mean_f > 0
                if depth_sums:
                    depths = torch.tensor(depth_sums, dtype=torch.float64, device=self.device)
                    torch.distributed.all_reduce(depths, op=torch.distributed.ReduceOp.SUM)
                    depth_sums = depths.tolist()
                if y_rms_sums:
                    rms = torch.tensor(y_rms_sums, dtype=torch.float64, device=self.device)
                    torch.distributed.all_reduce(rms, op=torch.distributed.ReduceOp.SUM)
                    y_rms_sums = rms.tolist()
            if final_n == 0 or count == 0:
                raise RuntimeError("Validation produced no valid tokens")
            final_cce = final_sum / final_n
            deep_cce = deep_sum / final_n
            metrics = {
                "val_loss": final_cce,
                "val_deep_cce": deep_cce,
                "val_ppl": math.exp(min(final_cce, 20.0)),
                "val_tokens": final_n,
                "val_batches": float(count),
            }
            for i, total in enumerate(depth_sums):
                loss = total / final_n
                metrics[f"val_step_losses/{i}"] = loss
                metrics[f"val_step_ppl/{i}"] = math.exp(min(loss, 20.0))
            for i, total in enumerate(y_rms_sums):
                metrics[f"val_y_rms/{i}"] = total / final_n
            if has_ponder:
                metrics["val_ponder"] = ponder_sum / final_n
            if has_expected_depth:
                metrics["val_expected_depth"] = expected_depth_sum / final_n
            if has_mean_steps:
                metrics["val_mean_steps"] = mean_steps_sum / final_n
            return metrics
        finally:
            self.model.train(was_training)

    def _log_generation(self, step: int) -> None:
        if self.rank != 0:
            return
        try:
            prompt = "User: What is 2 + 2?\n\nAssistant: "
            ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            tensor = torch.tensor([ids], dtype=torch.long, device=self.device)
            out = self.raw_model.generate(
                tensor, max_new_tokens=40, eos_id=self.tokenizer.eos_token_id,
                temperature=0.7, top_k=50, repetition_penalty=1.1,
            )
            text = decode_tokens(self.tokenizer, out[0].tolist())
            self.logger.log_text("generation/sample", text, step)
            LOGGER.info("sample@%d: %s", step, text.replace("\n", " ")[:200])
        except Exception as exc:  # generation is diagnostic only
            LOGGER.warning("Generation sample failed: %s", exc)
            self.logger.log_event("generation_failed", {"error": str(exc)}, step=step)

    def fit(self) -> dict[str, float]:
        train = self.cfg.train
        accum = self.cfg.data.grad_accum
        self.model.train()

        resume_info: dict[str, Any] = {}
        if train.resume:
            last = Path(self.cfg.output_dir) / self.cfg.run_name / "last.pt"
            if last.exists():
                self.step = self.load(last, reset_optimizer=train.reset_optimizer)
                skip = self.step * accum
                resume_info = {
                    "path": str(last),
                    "resumed_step": int(self.step),
                    "skip_microbatches": int(skip),
                }
                # Streaming sources have no cheap seek.  Replaying hundreds of
                # thousands of batches can take longer than the remaining run.
                replay_cap = 2_000
                if 0 < skip <= replay_cap:
                    data_iter = iter(self.train_loader)
                    LOGGER.info("Fast-forwarding the stream by %d microbatches", skip)
                    for _ in range(skip):
                        try:
                            next(data_iter)
                        except StopIteration:
                            data_iter = iter(self.train_loader)
                    resume_info["replay"] = "exact_replay"
                else:
                    if skip:
                        # Re-seed the shuffle order with the restored step so a
                        # multi-session run does not replay the first documents
                        # every time.  Holdout is content-hashed, so changing
                        # the shuffle seed does not move validation documents.
                        dataset = getattr(self.train_loader, "dataset", None)
                        if dataset is not None and hasattr(dataset, "seed"):
                            dataset.seed = int(train.seed) + int(self.step) * 1009
                        LOGGER.warning(
                            "Resuming at step %d: replaying %d microbatches is too "
                            "expensive for streaming data; restarting the stream "
                            "with a step-derived shuffle seed (weights, optimizer, "
                            "scheduler, scaler, and RNG were restored, but exact "
                            "data order is not preserved).",
                            self.step, skip,
                        )
                    resume_info["replay"] = (
                        "restart_stream" if skip else "no_skip"
                    )
                    data_iter = iter(self.train_loader)
            else:
                LOGGER.warning("resume=True but %s does not exist; starting fresh", last)
                resume_info = {"path": str(last), "missing": True, "resumed_step": 0}
                data_iter = iter(self.train_loader)
        elif self.cfg.init_checkpoint:
            # Phase transition: weights only, fresh optimizer/scheduler/step.
            self.load(self.cfg.init_checkpoint, reset_optimizer=True)
            self.step = 0
            LOGGER.info("Initialized weights from %s (fresh optimizer)", self.cfg.init_checkpoint)
            resume_info = {
                "path": str(self.cfg.init_checkpoint),
                "init_checkpoint": True,
                "resumed_step": 0,
            }
            data_iter = iter(self.train_loader)
        else:
            data_iter = iter(self.train_loader)
        if resume_info:
            self.logger.log_event("resume", resume_info, step=self.step)

        attempts = 0
        run_loss = run_cce = run_final = 0.0
        run_loss_n = run_final_n = 0.0
        run_step_loss_sums: list[float] = []
        run_y_rms_sums: list[float] = []
        run_ponder_sum = 0.0
        run_expected_depth_sum = 0.0
        run_mean_steps_sum = 0.0
        grad_norm = 0.0
        epoch = 0
        flops_per_token = float(estimate_training_flops(self.cfg.model, 1))
        params_total, params_trainable = count_parameters(self.raw_model)
        tokens_per_step = float(
            accum * self.cfg.data.batch_size * self.cfg.data.seq_len * self.world_size
        )
        last_logged_step = self.step
        last_logged_tokens = float(self.step) * tokens_per_step
        train_seconds = 0.0
        window_train_seconds = 0.0
        run_start_wall = time.perf_counter()
        last_lr = float(train.lr)
        last_layer_gnorms: dict[str, float] = {}
        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.reset_peak_memory_stats(self.device)
            except Exception:
                pass
        raw_cfg = getattr(self.raw_model, "config", None)
        is_recursive = bool(
            raw_cfg is not None and getattr(raw_cfg, "arch", "") == "recursive"
        )
        is_fast_last = bool(
            is_recursive
            and getattr(self.raw_model, "fast_last_step", False)
            and getattr(raw_cfg, "deep_supervision", "") == "last"
            and not getattr(raw_cfg, "use_act", False)
        )
        device_name = ""
        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                device_name = torch.cuda.get_device_name(self.device)
            except Exception:
                device_name = ""
        self.logger.log_event(
            "run_start",
            {
                "run_name": self.cfg.run_name,
                "phase": train.phase,
                "arch": self.cfg.model.arch,
                "seed": train.seed,
                "device": str(self.device),
                "device_name": device_name,
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda or "",
                "world_size": self.world_size,
                "rank": self.rank,
                "start_step": self.step,
                "steps": train.steps,
                "resume_requested": bool(train.resume),
                "tokens_per_step": tokens_per_step,
                "tokens_total_estimate": float(train.steps) * tokens_per_step,
                "flops_per_token_estimate": flops_per_token,
                "parameters_total": params_total,
                "parameters_trainable": params_trainable,
                "param_estimate": self.cfg.model.param_estimate,
                "block_applications": self.cfg.model.block_applications,
                "unique_blocks": self.cfg.model.unique_blocks,
                "schedule": train.schedule,
                "lr": train.lr,
                "precision": train.precision,
                "compile": bool(train.compile),
                "deterministic": bool(train.deterministic),
                "tf32": bool(train.tf32),
                "ema": bool(train.ema),
                "ema_decay": train.ema_decay,
                "deep_supervision": self.cfg.model.deep_supervision,
                "truncate_recurrence": bool(self.cfg.model.truncate_recurrence),
                "qk_norm": bool(self.cfg.model.qk_norm),
                "tokenizer_path": str(self.cfg.tokenizer_path),
                "tokenizer_sha256": sha256_file(self.cfg.tokenizer_path) or "",
                "config": self.cfg.to_dict(),
            },
            step=self.step,
        )

        def _add_window_time(started: float) -> None:
            nonlocal train_seconds, window_train_seconds
            elapsed = max(time.perf_counter() - started, 0.0)
            train_seconds += elapsed
            window_train_seconds += elapsed

        def _emit_train_metrics(
            lr_value: float, grad_value: float, layer_gnorms: dict[str, float],
        ) -> None:
            nonlocal run_loss, run_cce, run_final, run_loss_n, run_final_n
            nonlocal run_ponder_sum, run_expected_depth_sum, run_mean_steps_sum
            nonlocal window_train_seconds, last_logged_step, last_logged_tokens
            nonlocal last_lr, last_layer_gnorms
            n_loss = max(run_loss_n, 1.0)
            n_final = max(run_final_n, 1.0)
            tokens = self.step * tokens_per_step
            delta_tokens = max(tokens - last_logged_tokens, 0.0)
            delta_steps = max(self.step - last_logged_step, 1)
            elapsed = max(window_train_seconds, 0.0)
            tokens_per_sec = delta_tokens / elapsed if elapsed > 0.0 else 0.0
            now_wall = max(time.perf_counter() - run_start_wall, 1e-9)
            metrics: dict[str, Any] = {
                "train/loss": run_loss / n_loss,
                "train/cce": run_cce / n_loss,
                "train/final_cce": run_final / n_final,
                "train/ppl": math.exp(min(run_final / n_final, 20.0)),
                "train/mean_steps": run_mean_steps_sum / n_loss,
                "train/lr": lr_value,
                "train/lr_scale": lr_value / train.lr if train.lr else 0.0,
                "train/grad_norm": grad_value,
                "train/tokens_seen": float(tokens),
                "train/supervised_tokens": run_loss_n,
                "train/step": float(self.step),
                "perf/window_train_seconds": elapsed,
                "perf/train_seconds": train_seconds,
                "perf/window_tokens": float(delta_tokens),
                "perf/window_steps": float(delta_steps),
                "perf/tokens_per_sec": tokens_per_sec,
                "perf/step_time_sec": elapsed / delta_steps if elapsed > 0.0 else 0.0,
                "perf/flops_per_sec": tokens_per_sec * flops_per_token,
                "perf/tflops": tokens_per_sec * flops_per_token / 1e12,
                "perf/elapsed_wall_seconds": now_wall,
                "perf/overall_tokens_per_sec": tokens / now_wall,
            }
            if is_recursive:
                metrics["train/ponder"] = run_ponder_sum / n_loss
                metrics["train/expected_depth"] = run_expected_depth_sum / n_loss
            if self.ema is not None:
                metrics["train/ema_num_updates"] = float(self.ema.num_updates)
                metrics["train/ema_weight_sum"] = float(self.ema.weight_sum)
            for i, total in enumerate(run_step_loss_sums):
                depth_idx = i
                if is_fast_last and len(run_step_loss_sums) == 1:
                    depth_idx = int(getattr(raw_cfg, "max_y_steps", 1)) - 1
                metrics[f"train/step_losses/{depth_idx}"] = total / n_loss
            for i, total in enumerate(run_y_rms_sums):
                metrics[f"train/y_rms/{i}"] = total / n_loss
            for name, value in layer_gnorms.items():
                metrics[f"grad/{name}"] = value
            metrics.update(_memory_metrics(self.device))
            self.logger.log(metrics, self.step, kind="train")
            LOGGER.info(
                "step %d/%d | loss %.4f | final_ce %.4f | ppl %.1f | lr %.2e | "
                "gnorm %.3f | tok/s %.0f | tokens %s",
                self.step, train.steps, metrics["train/loss"],
                metrics["train/final_cce"], metrics["train/ppl"], lr_value,
                grad_value, tokens_per_sec, fmt_int(tokens),
            )
            run_loss = run_cce = run_final = 0.0
            run_loss_n = run_final_n = 0.0
            run_step_loss_sums.clear()
            run_y_rms_sums.clear()
            run_ponder_sum = run_expected_depth_sum = run_mean_steps_sum = 0.0
            window_train_seconds = 0.0
            last_logged_step = self.step
            last_logged_tokens = float(tokens)
            last_lr = lr_value
            last_layer_gnorms = dict(layer_gnorms)

        pbar = tqdm_range(train.steps - self.step, "train", initial=self.step, total=train.steps)
        while self.step < train.steps:
            step_started = time.perf_counter()
            # Prefetch one accumulation window.  SFT microbatches can have very
            # different supervised-token counts, so the window is weighted by
            # the global token count rather than by microbatch.
            micro_batches: list[tuple[dict[str, torch.Tensor], float]] = []
            while len(micro_batches) < accum:
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(self.train_loader)
                    batch = next(data_iter)
                attempts += 1
                if attempts > accum * 20:
                    raise RuntimeError("Too many consecutive unusable batches")
                batch = self._move(batch)
                valid = batch["targets"] != -100
                loss_mask = batch.get("loss_mask")
                if loss_mask is not None:
                    valid = valid & (loss_mask > 0)
                micro_batches.append((batch, float(valid.sum().item())))

            local_n = sum(n for _, n in micro_batches)
            global_n = _reduce_sum_scalar(local_n, self.device, self.world_size)
            if global_n <= 0.0:
                self.bad_steps += 1
                self.optimizer.zero_grad(set_to_none=True)
                attempts = 0
                LOGGER.warning("Accumulation window has no supervised tokens; skipping")
                self.logger.log_event(
                    "skipped_step",
                    {"reason": "no_supervised_tokens", "bad_steps": self.bad_steps},
                    step=self.step,
                )
                if self.bad_steps >= 10:
                    raise RuntimeError("Ten empty/non-finite windows; aborting")
                continue

            any_bad = False
            for mi, (batch, n_local) in enumerate(micro_batches):
                sync_context = (
                    self.model.no_sync()
                    if mi < accum - 1 and hasattr(self.model, "no_sync")
                    else contextlib.nullcontext()
                )
                with sync_context:
                    with autocast_context(self.device, train.precision):
                        out = self.model(
                            batch["input_ids"], targets=batch["targets"],
                            loss_mask=batch.get("loss_mask"),
                            attention_mask=batch.get("attention_mask"),
                        )
                        loss = out.loss
                    bad_local = loss is None or not bool(torch.isfinite(loss).all())
                    loss_scaled = None
                    if not bad_local:
                        # Global token mean: local CE sum / all-reduced token
                        # count, times world_size because DDP averages grads.
                        loss_scaled = loss * (n_local / global_n) * self.world_size
                    if _reduce_max_flag(bad_local, self.device, self.world_size):
                        any_bad = True
                        break
                    self.scaler.scale(loss_scaled).backward()

                with torch.no_grad():
                    diag = out.diagnostics
                    n = float(diag["n_valid"].item())
                    run_loss += float(loss.item()) * n
                    run_cce += float(diag["cce"].item()) * n
                    run_final += float(diag["final_cce"].item()) * n
                    run_loss_n += n
                    run_final_n += n
                    step_losses = diag.get("step_losses")
                    if step_losses is not None:
                        values = step_losses.detach().float().reshape(-1).cpu().tolist()
                        if len(run_step_loss_sums) < len(values):
                            run_step_loss_sums.extend(
                                [0.0] * (len(values) - len(run_step_loss_sums))
                            )
                        for i, value in enumerate(values):
                            run_step_loss_sums[i] += float(value) * n
                    y_rms = diag.get("y_rms")
                    if y_rms is not None and y_rms.numel():
                        values = y_rms.detach().float().reshape(-1).cpu().tolist()
                        if len(run_y_rms_sums) < len(values):
                            run_y_rms_sums.extend(
                                [0.0] * (len(values) - len(run_y_rms_sums))
                            )
                        for i, value in enumerate(values):
                            run_y_rms_sums[i] += float(value) * n
                    if "ponder" in diag:
                        run_ponder_sum += float(diag["ponder"]) * n
                    if "expected_depth" in diag:
                        run_expected_depth_sum += float(diag["expected_depth"]) * n
                    if "mean_steps" in diag:
                        run_mean_steps_sum += float(diag["mean_steps"]) * n
            if any_bad:
                self.bad_steps += 1
                self.optimizer.zero_grad(set_to_none=True)
                attempts = 0
                LOGGER.warning(
                    "Non-finite loss in accumulation window at step %d; skipping window on all ranks",
                    self.step,
                )
                self.logger.log_event(
                    "skipped_step",
                    {"reason": "nonfinite_loss", "bad_steps": self.bad_steps},
                    step=self.step,
                )
                if self.bad_steps >= 10:
                    raise RuntimeError("Ten non-finite accumulation windows; aborting")
                continue

            # ---- optimizer step ----
            self.scaler.unscale_(self.optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=train.grad_clip or float("inf")
            ).item())
            grad_bad = _reduce_max_flag(
                not math.isfinite(grad_norm), self.device, self.world_size
            )
            layer_gnorms: dict[str, float] = {}
            if not grad_bad and train.log_layer_gnorms:
                # Capture before zero_grad(set_to_none=True) clears the grads.
                for name, param in self.raw_model.named_parameters():
                    if param.grad is not None and param.ndim >= 2 and name.endswith("weight"):
                        layer_gnorms[name] = float(param.grad.norm())
            if grad_bad:
                self.bad_steps += 1
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.update()
                attempts = 0
                LOGGER.warning(
                    "Non-finite grad norm at step %d; skipping update on all ranks", self.step
                )
                self.logger.log_event(
                    "skipped_step",
                    {"reason": "nonfinite_grad", "bad_steps": self.bad_steps},
                    step=self.step,
                )
                if self.bad_steps >= 10:
                    raise RuntimeError("Ten non-finite updates; aborting")
                continue

            lr_used = self.optimizer.param_groups[0]["lr"]
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            self.scheduler.step()
            self.step += 1
            if self.ema is not None and self.step > train.ema_start_step:
                self.ema.update(self.raw_model)
            self.bad_steps = 0
            attempts = 0
            pbar.update(1)
            _add_window_time(step_started)

            if self.step % train.log_every == 0 or self.step == 1:
                _emit_train_metrics(lr_used, grad_norm, layer_gnorms)

            if self.step % train.eval_every == 0:
                self._evaluate_and_checkpoint(epoch)
                self._log_generation(self.step)

            at_branch_point = train.schedule == "wsd" and self.step == train.decay_start
            if self.step % train.checkpoint_every == 0 or at_branch_point:
                self.save(self.step, epoch)

            if train.early_stop_patience > 0 and self.history:
                recent = [
                    best_validation_score(m)[0]
                    for m in self.history[-train.early_stop_patience:]
                ]
                if len(recent) >= train.early_stop_patience and all(
                    v > self.best_val for v in recent
                ):
                    LOGGER.info("Early stopping at step %d", self.step)
                    break

        pbar.close()
        if run_loss_n > 0.0:
            _emit_train_metrics(last_lr, grad_norm, last_layer_gnorms)
        # The fully cooled-down (or averaged) final weights must be scored even
        # when the last step is not a multiple of eval_every.
        if ((train.ema or train.schedule == "wsd") and self.step > 0
                and self.step % train.eval_every != 0):
            self._evaluate_and_checkpoint(epoch)
        self.logger.log_event(
            "run_end",
            {
                "steps": int(self.step),
                "best_val": float(self.best_val),
                "bad_steps": int(self.bad_steps),
                "elapsed_wall_seconds": float(time.perf_counter() - run_start_wall),
                "train_seconds": float(train_seconds),
                "tokens_seen": float(self.step * tokens_per_step),
                "eval_count": len(self.history),
            },
            step=self.step,
        )
        self.save(self.step, epoch)
        return {"best_val": self.best_val, "steps": float(self.step)}


class _DummyProgress:
    """Minimal tqdm-compatible fallback (update/close/set_postfix)."""

    def update(self, n: int = 1) -> None:
        return None

    def close(self) -> None:
        return None

    def set_postfix(self, *args, **kwargs) -> None:
        return None

    def __iter__(self):
        return iter(())


def tqdm_range(n: int, desc: str, **kwargs):
    """tqdm with a safe fallback if tqdm is unavailable."""
    try:
        from tqdm.auto import tqdm
        return tqdm(range(n), desc=desc, **kwargs)
    except ImportError:  # pragma: no cover
        return _DummyProgress()


def run_training(
    cfg: ExperimentConfig, tokenizer: Any, model: nn.Module,
    train_loader: DataLoader, val_batches: list[dict[str, torch.Tensor]],
    device: torch.device, logger: Logger, rank: int = 0, world_size: int = 1,
) -> dict[str, float]:
    trainer = Trainer(
        model, tokenizer, cfg, train_loader, val_batches, device, logger, rank, world_size
    )
    return trainer.fit()


# ---------------------------------------------------------------------------
# Self-tests (no network, CPU, tiny tensors)
# ---------------------------------------------------------------------------


def _tiny_config(arch: str) -> ModelConfig:
    return ModelConfig(
        arch=arch, vocab_size=128, d_model=64, n_head=4, n_kv_head=2,
        n_layer=2, max_seq_len=32, multiple_of=64, dropout=0.0,
        attention_dropout=0.0, n_passes=2, max_y_steps=2, max_z_steps=1,
        tie_embeddings=True,
    )


def run_self_tests() -> int:
    """Check the invariants that are easiest to break silently.

    Tests are intentionally small and deterministic: RoPE norm preservation,
    causal future-token invariance, KV-cache/full-forward equivalence, loss
    mask invariance, left-padding correctness, gradient flow, generation
    shape, chat-mask construction, and answer parsing.
    """
    torch.manual_seed(0)
    failures: list[str] = []

    def check(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
            LOGGER.info("PASS  %s", name)
        except Exception as exc:  # noqa: BLE001 - a test runner reports all
            LOGGER.exception("FAIL  %s: %s", name, exc)
            failures.append(name)

    def test_rope() -> None:
        x = torch.randn(2, 5, 4, 8)
        cos, sin = precompute_rope(8, 16, 10000.0)
        y = apply_rope(x, cos[:5].unsqueeze(0), sin[:5].unsqueeze(0))
        assert torch.allclose(
            x.norm(dim=-1), y.norm(dim=-1), atol=1e-5
        ), "RoPE changed the head-vector norm"

    def test_causal() -> None:
        for arch in ("vanilla", "simplelooped", "recursive"):
            model = build_model(_tiny_config(arch), pad_token_id=0).eval()
            x = torch.randint(1, 128, (1, 12))
            changed = x.clone()
            changed[:, 8:] = torch.randint(1, 128, (1, 4))
            with torch.no_grad():
                a = model(x).logits
                b = model(changed).logits
            assert torch.allclose(a[:, :8], b[:, :8], atol=1e-5), (
                f"{arch}: future tokens changed past logits"
            )

    def test_cache() -> None:
        for arch in ("vanilla", "simplelooped", "recursive"):
            model = build_model(_tiny_config(arch), pad_token_id=0).eval()
            x = torch.randint(1, 128, (1, 20))
            with torch.no_grad():
                full = model(x).logits
                cache = KVCache()
                _ = model(
                    x[:, :19], attention_mask=torch.ones(1, 19),
                    use_cache=True, cache=cache,
                )
                decoded = model(
                    x[:, 19:20], attention_mask=torch.ones(1, 20),
                    position_ids=torch.tensor([[19]]), use_cache=True, cache=cache,
                ).logits
            diff = (full[:, -1] - decoded[:, -1]).abs().max().item()
            assert diff < 1e-4, f"{arch}: cache/full mismatch {diff}"

    def test_loss_mask() -> None:
        for arch in ("vanilla", "recursive"):
            model = build_model(_tiny_config(arch), pad_token_id=0).eval()
            x = torch.randint(1, 128, (2, 12))
            targets = torch.randint(1, 128, (2, 12))
            mask = torch.ones_like(targets, dtype=torch.float32)
            mask[:, -3:] = 0.0
            changed = targets.clone()
            changed[:, -3:] = torch.randint(1, 128, (2, 3))
            with torch.no_grad():
                a = model(x, targets=targets, loss_mask=mask).loss
                b = model(x, targets=changed, loss_mask=mask).loss
            assert torch.allclose(a, b, atol=1e-6), (
                f"{arch}: masked targets influenced the loss"
            )

    def test_left_padding() -> None:
        for arch in ("vanilla", "simplelooped", "recursive"):
            model = build_model(_tiny_config(arch), pad_token_id=0).eval()
            x = torch.randint(1, 128, (1, 6))
            padded = torch.cat((torch.randint(1, 128, (1, 2)), x), dim=1)
            mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1]])
            positions = torch.tensor([[0, 0, 0, 1, 2, 3, 4, 5]])
            with torch.no_grad():
                plain = model(x).logits
                with_pad = model(padded, attention_mask=mask, position_ids=positions).logits
            assert torch.allclose(plain, with_pad[:, 2:], atol=1e-4), (
                f"{arch}: left-padding mask is incorrect"
            )

    def test_gradients() -> None:
        model = build_model(_tiny_config("recursive"), pad_token_id=0).train()
        x = torch.randint(1, 128, (2, 8))
        targets = torch.randint(1, 128, (2, 8))
        out = model(x, targets=targets)
        assert out.loss is not None and torch.isfinite(out.loss)
        out.loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads, "no gradients were produced"
        assert all(torch.isfinite(g).all() for g in grads), "non-finite gradient"

    def test_generation() -> None:
        model = build_model(_tiny_config("recursive"), pad_token_id=0).eval()
        prompt = torch.tensor([[5, 6, 7, 8]])
        out = model.generate(prompt, max_new_tokens=5, eos_id=None, temperature=0.0)
        assert out.shape == (1, 9), f"unexpected generation shape {out.shape}"
        no_cache = model.generate(
            prompt, max_new_tokens=5, eos_id=None, temperature=0.0, use_cache=False,
        )
        assert torch.equal(out, no_cache), "cached and uncached decoding diverged"
        out2 = model.generate(
            prompt, max_new_tokens=3, eos_id=None, temperature=0.0,
            num_return_sequences=2,
        )
        assert out2.shape == (2, 7), f"unexpected batched shape {out2.shape}"
        with_eos = model.generate(prompt, max_new_tokens=5, eos_id=1, temperature=0.0)
        assert with_eos.shape[0] == 1 and 4 <= with_eos.shape[1] <= 9

    def test_chat_mask() -> None:
        tokenizer = CharTokenizer()
        messages: ChatMessages = [
            {"role": "user", "content": "What is 2 + 2?"},
            {"role": "assistant", "content": "The answer is 4."},
        ]
        ids, mask = encode_chat(messages, tokenizer)
        assert len(ids) == len(mask)
        assert mask[-1] == 1, "EOS must be supervised"
        assert mask[0] == 0, "user tokens must not be supervised"
        assert sum(mask) == len(tokenizer.encode(messages[-1]["content"])) + 1
        batch = collate_sft([
            (torch.tensor(ids[:-1]), torch.tensor(ids[1:]), torch.tensor(mask[1:], dtype=torch.float32)),
        ], seq_len=len(ids) + 3, pad_id=0)
        assert batch["targets"][0, -1].item() == -100
        assert batch["attention_mask"][0, -1].item() == 0

    def test_parsing() -> None:
        assert math_equal("1,000", "1000")
        assert math_equal("0.5", "1/2")
        assert math_equal("42.", "42")
        assert parse_number("Infinity") is None
        assert parse_number("NaN") is None
        assert parse_number("1e999999999") is None
        assert parse_number("1/0") is None
        assert parse_number("1/3") is not None
        assert extract_choice("reasoning\n</think>\nOption 1") == 1
        assert extract_choice("1 + 0 = 1\n</think>\nThe answer is 1") is None
        assert extract_choice("reasoning\n</think>\n0") == 0
        assert extract_choice("reasoning\n</think>\nOption 0") == 0
        assert extract_bool("reasoning\n</think>\nNo") is False
        low, high = wilson_interval(9, 10)
        assert 0.0 <= low < high <= 1.0

    def test_mcnemar() -> None:
        with tempfile.TemporaryDirectory(prefix="mcnemar-") as tmp:
            pa, pb = Path(tmp) / "a.jsonl", Path(tmp) / "b.jsonl"

            def write(paths: tuple[Path, Path], n01: int, n10: int) -> None:
                with paths[0].open("w", encoding="utf-8") as fa, paths[1].open("w", encoding="utf-8") as fb:
                    idx = 0
                    for _ in range(n01):
                        fa.write(json.dumps({"id": idx, "correct": True}) + "\n")
                        fb.write(json.dumps({"id": idx, "correct": False}) + "\n")
                        idx += 1
                    for _ in range(n10):
                        fa.write(json.dumps({"id": idx, "correct": False}) + "\n")
                        fb.write(json.dumps({"id": idx, "correct": True}) + "\n")
                        idx += 1

            write((pa, pb), 5, 0)
            small = mcnemar_test(pa, pb)
            assert small["method"] == "exact_binomial"
            assert abs(small["p_value"] - 0.0625) < 1e-12
            write((pa, pb), 5, 5)
            tie = mcnemar_test(pa, pb)
            assert tie["statistic"] == 0.0 and tie["p_value"] == 1.0
            write((pa, pb), 20, 10)
            large = mcnemar_test(pa, pb)
            assert large["method"] == "chi2_continuity_corrected"
            assert abs(large["statistic"] - 2.7) < 1e-12

    def test_recursion_stability() -> None:
        cfg = _tiny_config("recursive").model_copy(
            update={"max_y_steps": 16, "max_z_steps": 3}
        )
        model = build_model(cfg, pad_token_id=0).eval()
        x = torch.randint(1, 128, (2, 8))
        targets = torch.randint(1, 128, (2, 8))
        with torch.no_grad():
            out = model(x, targets=targets)
        rms = out.diagnostics["y_rms"]
        assert rms.numel() == 16 and torch.isfinite(rms).all()
        assert float(rms.min()) > 0.1
        assert float(rms.max()) < 5.0, f"recursive state RMS grew to {float(rms.max()):.2f}"

    def test_pure_nll_diagnostics() -> None:
        torch.manual_seed(0)
        logits = torch.randn(2, 4, 11, requires_grad=True)
        targets = torch.randint(0, 11, (2, 4))
        loss0, d0 = deep_supervision_loss(
            [logits], targets, None, -100, label_smoothing=0.0, z_loss=0.0
        )
        loss1, d1 = deep_supervision_loss(
            [logits], targets, None, -100, label_smoothing=0.1, z_loss=0.05
        )
        assert torch.allclose(d0["final_cce"], d1["final_cce"], atol=1e-6)
        assert not torch.allclose(loss0, loss1)

    def _last_step_pair(truncate: bool, **update: Any) -> tuple[RecursiveLM, RecursiveLM]:
        """A last-only-supervised recursive model and an identical reference
        that runs the full computation (all heads, all graphs)."""
        cfg = _tiny_config("recursive").model_copy(update={
            "vocab_size": 512, "max_seq_len": 64, "max_y_steps": 3, "max_z_steps": 2,
            "deep_supervision": "last", "truncate_recurrence": truncate, **update,
        })
        torch.manual_seed(0)
        fast = build_model(cfg, pad_token_id=0).train()
        ref = build_model(cfg, pad_token_id=0).train()
        ref.load_state_dict(fast.state_dict())
        ref.fast_last_step = False
        return fast, ref

    def _loss_and_grads(model: RecursiveLM, x: torch.Tensor, targets: torch.Tensor,
                        mask: torch.Tensor) -> tuple[ModelOutput, dict[str, torch.Tensor]]:
        model.zero_grad(set_to_none=True)
        out = model(x, targets=targets, loss_mask=mask)
        out.loss.backward()
        grads = {k: p.grad.detach().clone()
                 for k, p in model.named_parameters() if p.grad is not None}
        return out, grads

    def test_last_step_matches_full_compute() -> None:
        torch.manual_seed(1)
        x = torch.randint(1, 512, (3, 16))
        targets = torch.randint(1, 512, (3, 16))
        mask = (torch.rand(3, 16) > 0.3).float()
        for truncate in (False, True):
            for ls, z in ((0.0, 0.0), (0.1, 1e-3)):
                fast, ref = _last_step_pair(truncate, label_smoothing=ls, z_loss=z)
                out_f, grads_f = _loss_and_grads(fast, x, targets, mask)
                out_r, grads_r = _loss_and_grads(ref, x, targets, mask)
                tag = f"truncate={truncate} ls={ls} z={z}"
                assert torch.allclose(out_f.loss, out_r.loss, atol=1e-6), tag
                assert torch.allclose(out_f.diagnostics["final_cce"],
                                      out_r.diagnostics["final_cce"], atol=1e-6), tag
                assert grads_f.keys() == grads_r.keys(), tag
                for name in grads_f:
                    assert torch.allclose(grads_f[name], grads_r[name], atol=1e-6, rtol=1e-4), \
                        f"{tag}: gradient mismatch in {name}"
                assert out_f.diagnostics["step_losses"].numel() == 1, tag
                assert out_r.diagnostics["step_losses"].numel() == 3, tag
        # The loss itself equals the masked mean CE of the final depth alone.
        torch.manual_seed(2)
        logits = [torch.randn(2, 5, 11, requires_grad=True) for _ in range(3)]
        tgt = torch.randint(0, 11, (2, 5))
        loss, _ = deep_supervision_loss(logits, tgt, None, -100, mode="last")
        expected = F.cross_entropy(logits[-1].detach().reshape(-1, 11), tgt.reshape(-1))
        assert torch.allclose(loss.detach(), expected, atol=1e-6)
        loss.backward()
        assert logits[0].grad is None and logits[1].grad is None

    def test_last_step_saves_compute() -> None:
        """Compare against supervising every depth, which has the cost profile
        the original "last" mode actually had (all heads, all backward passes)."""
        from torch.utils.flop_counter import FlopCounterMode

        torch.manual_seed(1)
        x = torch.randint(1, 512, (3, 16))
        targets = torch.randint(1, 512, (3, 16))
        for truncate in (False, True):
            last, _ = _last_step_pair(truncate)
            full_cfg = last.config.model_copy(update={"deep_supervision": "uniform"})
            full = build_model(full_cfg, pad_token_id=0).train()
            full.load_state_dict(last.state_dict())
            calls = {"last": 0, "full": 0}
            flops: dict[str, float] = {}
            saved: dict[str, int] = {}
            for key, model in (("full", full), ("last", last)):
                inner = model._logits

                def counted(h: torch.Tensor, inner: Any = inner, key: str = key) -> torch.Tensor:
                    calls[key] += 1
                    return inner(h)

                model._logits = counted  # type: ignore[method-assign]
                model.zero_grad(set_to_none=True)
                total = [0]

                def pack(t: torch.Tensor, total: list[int] = total) -> torch.Tensor:
                    total[0] += t.numel() * t.element_size()
                    return t

                with FlopCounterMode(display=False) as counter:
                    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                        out = model(x, targets=targets)
                    out.loss.backward()
                flops[key] = float(counter.get_total_flops())
                saved[key] = total[0]
            tag = f"truncate={truncate}"
            assert calls["last"] == 1 and calls["full"] == 3, f"{tag}: head calls {calls}"
            assert flops["last"] < flops["full"], tag
            # The analytic plan (training_pass_plan) must predict the measured saving.
            predicted = estimate_training_flops(last.config, 1) / estimate_training_flops(
                full_cfg, 1
            )
            measured = flops["last"] / flops["full"]
            assert abs(measured - predicted) < 0.03, \
                f"{tag}: measured {measured:.3f} vs plan {predicted:.3f}"
            if truncate:
                assert measured < 0.7, f"{tag}: expected a large saving, got {measured:.3f}"
                assert saved["last"] < 0.5 * saved["full"], f"{tag}: activations {saved}"

    def test_zero_weight_depth_cannot_poison() -> None:
        good = torch.randn(2, 4, 11, requires_grad=True)
        bad = torch.randn(2, 4, 11)
        bad[0, 0, 0] = float("inf")  # e.g. an fp16 overflow at an unsupervised depth
        bad.requires_grad_(True)
        tgt = torch.randint(0, 11, (2, 4))
        loss, _ = deep_supervision_loss([bad, good], tgt, None, -100, mode="last")
        assert torch.isfinite(loss), "an ignored depth must not affect the objective"
        loss.backward()
        assert torch.isfinite(good.grad).all() and bad.grad is None

    def test_eval_keeps_depth_diagnostics() -> None:
        torch.manual_seed(1)
        x = torch.randint(1, 512, (2, 16))
        targets = torch.randint(1, 512, (2, 16))
        fast, ref = _last_step_pair(True)
        fast.eval()
        ref.eval()
        with torch.no_grad():
            out = fast(x, targets=targets)
            assert out.diagnostics["step_losses"].numel() == 3  # all depths scored in eval
            assert torch.allclose(out.diagnostics["step_losses"][-1], out.diagnostics["final_cce"])
            assert torch.equal(fast(x).logits, ref(x).logits)  # inference path unchanged
        fast.train()
        assert fast(x, targets=targets).diagnostics["step_losses"].numel() == 1

    def test_doc_bucket_and_decontam() -> None:
        a = {"role": "user", "content": "hello world", "x": 1}
        b = {"x": 1, "content": "hello world", "role": "user"}
        assert _doc_bucket("src", a) == _doc_bucket("src", b)
        assert 0 <= _doc_bucket("src", a, 1000) < 1000
        text = (
            "one two three four five six seven eight nine ten eleven twelve "
            "thirteen fourteen"
        )
        block = frozenset(_ngram_hashes(text, 13))
        assert len(block) == 2
        assert _is_contaminated(text.upper() + "!!", 13, block)
        assert _is_contaminated([{"role": "user", "content": text}], 13, block)
        assert not _is_contaminated(
            "one two three four five six seven eight nine ten eleven twelve", 13, block
        )
        assert not _is_contaminated("completely unrelated words here", 13, block)

    def test_eval_accounting() -> None:
        tokenizer = CharTokenizer()
        cfg = _smoke_config("pretrain", ".")
        tiny = _tiny_config("recursive").model_copy(
            update={"vocab_size": 256, "max_seq_len": 64}
        )
        cfg = cfg.model_copy(update={"model": tiny, "eval_limit": None})
        model = build_model(tiny, pad_token_id=0).eval()
        rows: list[ChatMessages] = [
            [
                {"role": "user", "content": "x" * 300},
                {"role": "assistant", "content": "Yes"},
            ],
            [
                {"role": "user", "content": "Hi?"},
                {"role": "assistant", "content": "Yes"},
            ],
        ]

        def factory(split: str = "train", revision: str | None = None,
                    shard_id: int = 0, num_shards: int = 1, seed: int = 0) -> Iterator[ChatMessages]:
            yield from rows

        bench = Benchmark(
            "tiny-bool", DatasetSpec("tiny-bool", factory, 1.0, "chat"),
            "test", "bool", 2,
        )
        result = evaluate_benchmark(
            model, tokenizer, cfg, bench, torch.device("cpu")
        )
        assert result["n_total"] == 2 and result["n"] == 2
        assert result["prompt_too_long"] == 1
        assert result["coverage"] == 0.5

    def test_repetition_penalty_rows() -> None:
        logits = torch.tensor([[0.0, 0.0, 5.0, 4.0, 0.0], [0.0, 0.0, 5.0, 4.0, 0.0]])
        used = torch.tensor([[0, 2], [0, 3]])
        out = sample_next_token(logits, used, temperature=0.0, repetition_penalty=2.0)
        assert out.squeeze(-1).tolist() == [3, 2], "repetition penalty is not row-wise"

    def test_muon_math() -> None:
        if not hasattr(torch.optim, "Muon"):
            return
        gen = torch.Generator().manual_seed(0)
        for shape in ((8, 16), (16, 8)):
            start = torch.randn(shape, generator=gen)
            grad = torch.randn(shape, generator=gen)
            param = nn.Parameter(start.clone())
            param.grad = grad.clone()
            lr, wd, mu = 0.1, 0.1, 0.95
            torch.optim.Muon(
                [param], lr=lr, weight_decay=wd, momentum=mu, nesterov=True,
                adjust_lr_fn="match_rms_adamw",
            ).step()
            # Independent reference: the quintic acts on the singular values.
            buf = (1 - mu) * grad.double()
            look = (1 - mu) * grad.double() + mu * buf
            u, sv, vh = torch.linalg.svd(look / look.norm(), full_matrices=False)
            for _ in range(5):
                sv = 3.4445 * sv - 4.7750 * sv**3 + 2.0315 * sv**5
            expected = (1 - lr * wd) * start.double() - (
                lr * 0.2 * math.sqrt(max(shape))) * (u * sv) @ vh
            # Tolerance covers the bfloat16 Newton-Schulz arithmetic.
            error = (param.detach().double() - expected).norm()
            moved = (expected - start.double()).norm()
            assert error / moved < 0.05, float(error / moved)

    def test_float32_muon_matches_torch() -> None:
        if not hasattr(torch.optim, "Muon"):
            return
        gen = torch.Generator().manual_seed(1)
        for kind in ("match_rms_adamw", "original", "spectral_unclamped"):
            start = torch.randn(16, 8, generator=gen)
            stock, ours = nn.Parameter(start.clone()), nn.Parameter(start.clone())
            opts = [cls([p], lr=0.01, adjust_lr_fn=kind) for cls, p in
                    ((torch.optim.Muon, stock), (Float32Muon, ours))]
            for _ in range(3):
                stock.grad = torch.randn(16, 8, generator=gen)
                ours.grad = stock.grad.clone()
                for opt in opts:
                    opt.step()
            error = (stock - ours).norm() / (stock - start).norm()
            assert error < 0.05, float(error)

    def test_phase_presets() -> None:
        # A phase preset must not make --resume reset the optimizer and step.
        assert TrainConfig.for_phase("pretrain").reset_optimizer is False
        assert TrainConfig.for_phase("sft").reset_optimizer is False
        assert TrainConfig.for_phase("sft").lr < TrainConfig.for_phase("pretrain").lr

    def test_shard_fallback() -> None:
        class OneSourceHFDataset:
            num_shards = 1

            def shard(self, num_shards: int, index: int) -> Any:
                raise IndexError("list index out of range")

            def __iter__(self) -> Iterator[int]:
                return iter(range(10))

        shards = [list(_shard(OneSourceHFDataset(), i, 3)) for i in range(3)]
        assert shards == [[0, 3, 6, 9], [1, 4, 7], [2, 5, 8]], shards

        class MultiSourceHFDataset:
            num_shards = 4

            def __init__(self) -> None:
                self.called: tuple[int, int] | None = None

            def shard(self, num_shards: int, index: int) -> Iterator[str]:
                self.called = (num_shards, index)
                return iter([f"src-{index}"])

        ds = MultiSourceHFDataset()
        assert list(_shard(ds, 2, 4)) == ["src-2"]
        assert ds.called == (4, 2)

        class AutoShardingHFDataset:
            """Fake HF IterableDataset that fails if __iter__ is used in a worker."""

            num_shards = 1

            def __iter__(self) -> Iterator[dict[str, str]]:
                raise AssertionError("HF worker auto-sharding path was used")

            def iter(self, batch_size: int = 1) -> Iterator[dict[str, list[str]]]:
                rows = [{"text": f"row{i}"} for i in range(6)]
                for start in range(0, len(rows), batch_size):
                    chunk = rows[start:start + batch_size]
                    yield {key: [r[key] for r in chunk] for key in chunk[0]}

        hf_shards = [
            list(_shard(AutoShardingHFDataset(), i, 2, iterate=_iter_hf_rows))
            for i in range(2)
        ]
        assert hf_shards == [
            [{"text": "row0"}, {"text": "row2"}, {"text": "row4"}],
            [{"text": "row1"}, {"text": "row3"}, {"text": "row5"}],
        ], hf_shards

    def test_num_workers_cli_override() -> None:
        parser = build_arg_parser()
        cfg = load_experiment(parser.parse_args(["train", "--num-workers", "2"]))
        assert cfg.data.num_workers == 2
        assert cfg.data.prefetch_factor == 2  # DataConfig fills the default
        with tempfile.TemporaryDirectory(prefix="workers-cfg-") as tmp:
            path = Path(tmp) / "cfg.json"
            path.write_text(json.dumps({
                "data": {"num_workers": 2, "prefetch_factor": 2},
            }), encoding="utf-8")
            cfg = load_experiment(parser.parse_args([
                "train", "--config", str(path), "--num-workers", "0",
            ]))
            assert cfg.data.num_workers == 0
            assert cfg.data.prefetch_factor is None

    def test_all_config_fields_have_cli_flags() -> None:
        parser = build_arg_parser()
        options = {opt for action in parser._actions for opt in action.option_strings}
        for path, annotation in _config_field_paths():
            if path in _MIRRORED_CONFIG_PATHS:
                continue
            namespaced = "--" + "-".join(path.split(".")).replace("_", "-")
            flat = "--" + path.split(".")[-1].replace("_", "-")
            assert namespaced in options or flat in options, path
            if annotation is bool:
                negative = ("--no-" + namespaced[2:], "--no-" + flat[2:])
                assert negative[0] in options or negative[1] in options, path

        def yaml_keys(value: dict[str, Any], prefix: str = "") -> list[str]:
            keys: list[str] = []
            for key, item in value.items():
                dotted = f"{prefix}{key}"
                if isinstance(item, dict):
                    keys.extend(yaml_keys(item, dotted + "."))
                else:
                    keys.append(dotted)
            return keys

        configs_dir = Path(__file__).parent / "configs"
        if yaml is not None and configs_dir.is_dir():
            # Only the training script's configs; tokenizer.yaml belongs to
            # train_tokenizer.py and is audited in that script's self-tests.
            for config_file in configs_dir.glob("*.yaml"):
                data = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
                for key in yaml_keys(data):
                    if key in _MIRRORED_CONFIG_PATHS:
                        continue
                    flag = "--" + key.replace(".", "-").replace("_", "-")
                    assert flag in options, (config_file.name, key)

        cfg = load_experiment(parser.parse_args([
            "train", "--data-shuffle-buffer", "7", "--train-lr", "0.000123",
            "--no-tf32", "--no-save-predictions",
        ]))
        assert cfg.data.shuffle_buffer == 7
        assert math.isclose(cfg.train.lr, 0.000123)
        assert cfg.train.tf32 is False
        assert cfg.save_predictions is False

        muon_cfg = load_experiment(parser.parse_args([
            "train", "--optimizer", "muon", "--lr", "0.0004",
            "--muon-momentum", "0.9", "--no-muon-nesterov",
            "--muon-ns-steps", "4",
            "--muon-ns-coefficients", "3.1", "-4.0", "1.5",
            "--muon-eps", "0.000001",
            "--muon-adjust-lr-fn", "match_rms_adamw",
        ]))
        assert muon_cfg.train.optimizer == "muon"
        assert math.isclose(muon_cfg.train.lr, 0.0004)
        assert math.isclose(muon_cfg.train.muon_momentum, 0.9)
        assert muon_cfg.train.muon_nesterov is False
        assert muon_cfg.train.muon_ns_steps == 4
        assert muon_cfg.train.muon_ns_coefficients == (3.1, -4.0, 1.5)
        assert math.isclose(muon_cfg.train.muon_eps, 1e-6)
        assert muon_cfg.train.muon_adjust_lr_fn == "match_rms_adamw"

    def test_wandb_resume_config() -> None:
        parser = build_arg_parser()
        cfg = load_experiment(parser.parse_args([
            "train", "--wandb-mode", "online", "--wandb-run-id", "run-42",
            "--wandb-resume", "--wandb-group", "sweep-lr",
        ]))
        assert cfg.wandb_run_id == "run-42"
        assert cfg.wandb_resume == "allow"
        assert cfg.wandb_group == "sweep-lr"
        cfg = load_experiment(parser.parse_args([
            "train", "--wandb-run-id", "run-42", "--wandb-resume", "must",
        ]))
        assert cfg.wandb_resume == "must"
        cfg = load_experiment(parser.parse_args(["train"]))
        assert cfg.wandb_run_id is None and cfg.wandb_resume is False
        assert cfg.wandb_group is None
        with tempfile.TemporaryDirectory(prefix="wandb-cfg-") as tmp:
            path = Path(tmp) / "cfg.json"
            path.write_text(json.dumps({
                "wandb_mode": "online", "wandb_run_id": "run-7",
                "wandb_resume": True,
            }), encoding="utf-8")
            cfg = load_experiment(parser.parse_args(["train", "--config", str(path)]))
            assert cfg.wandb_run_id == "run-7" and cfg.wandb_resume is True

    def test_hf_upload() -> None:
        parser = build_arg_parser()
        cfg = load_experiment(parser.parse_args(
            ["train", "--hf-upload", "--hf-repo", "user/thesis-runs"]
        ))
        assert cfg.train.hf_upload is True
        assert cfg.train.hf_repo_id == "user/thesis-runs"
        cfg = load_experiment(parser.parse_args([
            "train", "--hf-upload", "--hf-repo", "lgputs/RIAYN",
            "--hf-repo-type", "dataset",
        ]))
        assert cfg.train.hf_repo_type == "dataset"
        cfg = load_experiment(parser.parse_args(["train"]))
        assert cfg.train.hf_upload is False
        assert cfg.train.hf_repo_type == "model"
        with tempfile.TemporaryDirectory(prefix="hf-cfg-") as tmp:
            base = ExperimentConfig(
                output_dir=tmp,
                train=TrainConfig(hf_upload=True, hf_repo_id="user/thesis-runs"),
            )
            path = Path(tmp) / "cfg.json"
            path.write_text(json.dumps(base.to_dict()), encoding="utf-8")
            cfg = load_experiment(parser.parse_args(["train", "--config", str(path)]))
            assert cfg.train.hf_upload is True
            cfg = load_experiment(parser.parse_args([
                "train", "--config", str(path), "--no-hf-upload",
            ]))
            assert cfg.train.hf_upload is False
            # A config that enables uploads can get its destination from the CLI.
            no_repo = ExperimentConfig(
                output_dir=tmp, train=TrainConfig(hf_upload=True),
            )
            path2 = Path(tmp) / "cfg_norepo.json"
            path2.write_text(json.dumps(no_repo.to_dict()), encoding="utf-8")
            cfg = load_experiment(parser.parse_args([
                "train", "--config", str(path2), "--hf-repo", "user/thesis-runs",
            ]))
            assert cfg.train.hf_upload is True
            assert cfg.train.hf_repo_id == "user/thesis-runs"
        try:
            load_experiment(parser.parse_args(["train", "--hf-upload"]))
        except ValueError:
            pass
        else:
            raise AssertionError("hf_upload without hf_repo_id should be rejected")

        class FakeApi:
            def __init__(self) -> None:
                self.kwargs: dict[str, Any] | None = None

            def upload_folder(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        api = FakeApi()
        assert upload_checkpoints_to_hf(
            "user/thesis-runs", "main", "runs/main",
            ["last.pt", "step_0000001.pt", "config.json"], 1, api=api,
        )
        assert api.kwargs is not None
        assert api.kwargs["repo_type"] == "model"
        assert api.kwargs["path_in_repo"] == "main"
        assert api.kwargs["allow_patterns"] == [
            "last.pt", "step_0000001.pt", "config.json",
        ]
        api2 = FakeApi()
        assert upload_checkpoints_to_hf(
            "lgputs/RIAYN", "main", "runs/main", ["last.pt"], 1,
            repo_type="model", api=api2,
        )
        assert api2.kwargs is not None
        assert api2.kwargs["repo_type"] == "model"
        assert api2.kwargs["repo_id"] == "lgputs/RIAYN"

        class BadApi:
            def upload_folder(self, **kwargs: Any) -> None:
                raise RuntimeError("offline")

        assert upload_checkpoints_to_hf(
            "user/thesis-runs", "main", "runs/main", ["last.pt"], 1, api=BadApi(),
        ) is False

        # save() must upload exactly the files it wrote for this save call.
        class StubModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = nn.Parameter(torch.zeros(1))

        class StubState:
            def state_dict(self) -> dict[str, Any]:
                return {}

        with tempfile.TemporaryDirectory(prefix="hf-save-") as tmp:
            tok = Path(tmp) / "tok.json"
            tok.write_text("{}", encoding="utf-8")
            save_cfg = ExperimentConfig(
                run_name="r", output_dir=tmp, tokenizer_path=str(tok),
                train=TrainConfig(
                    hf_upload=True, hf_repo_id="user/thesis-runs",
                    checkpoint_every=2, keep_last_n=1, steps=2,
                ),
            )
            trainer = object.__new__(Trainer)
            trainer.rank = 0
            trainer.cfg = save_cfg
            trainer.raw_model = StubModel()
            trainer.optimizer = StubState()
            trainer.scheduler = StubState()
            trainer.scaler = StubState()
            trainer.best_val = float("inf")
            seen: list[tuple[int, list[str]]] = []
            trainer._upload_checkpoint = (
                lambda out, files, step: seen.append((step, list(files)))
            )
            trainer.save(2)
            assert seen[-1][0] == 2
            assert "last.pt" in seen[-1][1]
            assert "step_0000002.pt" in seen[-1][1]
            assert "best.pt" not in seen[-1][1]
            assert (Path(tmp) / "r" / "step_0000002.pt").exists()
            assert "metrics.jsonl" not in seen[-1][1]
            (Path(tmp) / "r" / "metrics.jsonl").write_text(
                '{"step":2}\n', encoding="utf-8"
            )
            trainer.save(3, is_best=True)
            assert "best.pt" in seen[-1][1]
            assert "step_0000003.pt" not in seen[-1][1]
            assert "metrics.jsonl" in seen[-1][1]

    def test_metrics_logging() -> None:
        class FakeArtifact:
            def __init__(self, name: str, type: str) -> None:
                self.name = name
                self.type = type
                self.files: list[str] = []

            def add_file(self, path: str) -> None:
                self.files.append(path)

        class FakeRun:
            def __init__(self) -> None:
                self.logged: list[tuple[dict[str, Any], int | None]] = []
                self.artifacts: list[FakeArtifact] = []
                self.finished = False

            def log(self, data: dict[str, Any], step: int | None = None) -> None:
                if "boom" in data:
                    raise RuntimeError("log failed")
                self.logged.append((data, step))

            def log_artifact(self, artifact: FakeArtifact) -> None:
                self.artifacts.append(artifact)

            def finish(self) -> None:
                self.finished = True

        with tempfile.TemporaryDirectory(prefix="metrics-log-") as tmp:
            path = Path(tmp) / "metrics.jsonl"
            logger = Logger(
                "proj", "run", "disabled", {"a": 1}, metrics_path=path
            )
            logger.log(
                {
                    "train/loss": torch.tensor(1.5),
                    "train/ppl": 2.0,
                    "bad": float("nan"),
                    "vec": torch.tensor([1.0, 2.0]),
                },
                step=3,
                kind="train",
            )
            logger.log_event("resumed", {"step_count": 3, "note": "x"}, step=3)
            logger.log_text("sample", "hello", step=3)
            logger.finish()
            lines = path.read_text(encoding="utf-8").splitlines()
            assert len(lines) == 3
            recs = [json.loads(line) for line in lines]
            assert recs[0]["type"] == "train" and recs[0]["step"] == 3
            assert recs[0]["train/loss"] == 1.5
            assert recs[0]["bad"] is None
            assert "bad" in recs[0]["nonfinite_metrics"]
            assert recs[0]["vec"] == [1.0, 2.0]
            assert "timestamp" in recs[0] and "session_time_sec" in recs[0]
            assert recs[1]["type"] == "event" and recs[1]["event"] == "resumed"
            assert recs[1]["step_count"] == 3
            assert recs[2]["type"] == "text" and recs[2]["text"] == "hello"
            # A resumed run appends and preserves old records.
            logger2 = Logger(
                "proj", "run", "disabled", {"a": 1}, metrics_path=path
            )
            logger2.log({"train/loss": 1.25}, step=4)
            logger2.finish()
            lines2 = path.read_text(encoding="utf-8").splitlines()
            assert len(lines2) == 4 and lines2[0] == lines[0]
            assert json.loads(lines2[-1])["step"] == 4

            fake_run = FakeRun()
            init_calls: dict[str, Any] = {}

            def fake_init(**kwargs: Any) -> FakeRun:
                init_calls.update(kwargs)
                return fake_run

            fake_wandb = types.SimpleNamespace(
                init=fake_init,
                Html=lambda text: text,
                Artifact=FakeArtifact,
            )
            old_wandb = sys.modules.get("wandb")
            old_disabled = os.environ.pop("WANDB_DISABLED", None)
            sys.modules["wandb"] = fake_wandb
            try:
                wpath = Path(tmp) / "wandb-metrics.jsonl"
                wlogger = Logger(
                    "proj2", "run-2", "online", {"seed": 1}, metrics_path=wpath
                )
                wlogger.log(
                    {"train/loss": torch.tensor(0.5), "train/step": 1},
                    step=1, kind="train",
                )
                wlogger.log_event(
                    "note", {"count": 2, "text": "ignored"}, step=1
                )
                wlogger.log_text("generation/sample", "<hi>", step=1)
                wlogger.log({"boom": 1}, step=2)
                wlogger.finish()
                assert init_calls["project"] == "proj2"
                assert init_calls["config"] == {"seed": 1}
                assert fake_run.finished
                assert len(fake_run.logged) == 3
                assert fake_run.logged[0] == (
                    {"train/loss": 0.5, "train/step": 1}, 1
                )
                assert fake_run.logged[1] == ({"event/note/count": 2.0}, 1)
                assert fake_run.logged[2] == (
                    {"generation/sample": "<pre>&lt;hi&gt;</pre>"}, 1
                )
                assert len(fake_run.artifacts) == 1
                artifact = fake_run.artifacts[0]
                assert artifact.name == "run-2-metrics"
                assert artifact.files == [str(wpath)]
                assert len(wpath.read_text(encoding="utf-8").splitlines()) == 4

                def failing_init(**kwargs: Any) -> Any:
                    raise RuntimeError("offline")

                sys.modules["wandb"] = types.SimpleNamespace(init=failing_init)
                fpath = Path(tmp) / "failed-init.jsonl"
                flogger = Logger(
                    "proj3", "run-3", "online", {}, metrics_path=fpath
                )
                flogger.log({"train/loss": 9.0}, step=1)
                flogger.finish()
                assert json.loads(fpath.read_text(encoding="utf-8"))[
                    "train/loss"
                ] == 9.0
            finally:
                sys.modules.pop("wandb", None)
                if old_wandb is not None:
                    sys.modules["wandb"] = old_wandb
                if old_disabled is not None:
                    os.environ["WANDB_DISABLED"] = old_disabled

    def test_wsd_schedule() -> None:
        base = dict(steps=100, warmup_ratio=0.1, min_lr_ratio=0.01, schedule="wsd")
        for shape, mid in (("linear", 0.5), ("cosine", 0.5), ("1-sqrt", 1 - math.sqrt(0.5))):
            t = TrainConfig(decay_shape=shape, **base)
            assert t.warmup_steps == 10 and t.decay_start == 80
            lrs = [lr_scale(t, k - 1) for k in range(1, 101)]  # update k = 1..N
            assert lrs[0] == 0.1 and all(v == 1.0 for v in lrs[9:80])
            assert lrs[80] < 1.0 and all(a > b for a, b in zip(lrs[80:], lrs[81:]))
            assert math.isclose(lrs[89], 0.01 + 0.99 * mid, rel_tol=1e-12)  # p = 1/2
            assert math.isclose(lrs[99], 0.01, rel_tol=1e-12)
            assert math.isclose(lr_scale(t, 100), 0.01, rel_tol=1e-12)  # clamped
        # Cosine must be unchanged by this feature.
        c = TrainConfig(steps=100, warmup_ratio=0.1, min_lr_ratio=0.2)
        for k in range(10, 101):
            want = 0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * (k - 10) / 90))
            assert math.isclose(lr_scale(c, k), want, rel_tol=1e-12)
        assert TrainConfig.model_validate(t.model_dump()) == t  # derived keys reload
        for bad in (dict(decay_ratio=0.95), dict(decay_start_step=100),
                    dict(early_stop_patience=2)):
            try:
                TrainConfig(**base, **bad)
            except ValueError:
                continue
            raise AssertionError(f"invalid WSD config accepted: {bad}")

    def test_ema_closed_form() -> None:
        for beta in (0.0, 0.5, 0.999):
            model = nn.Linear(3, 2).double()
            ema = WeightEMA(model, beta)
            history: list[torch.Tensor] = []
            for _ in range(20):
                with torch.no_grad():
                    model.weight.copy_(torch.randn(2, 3))
                ema.update(model)
                history.append(model.weight.detach().clone())
            coeffs = [beta ** (len(history) - 1 - i) for i in range(len(history))]
            want = sum(c * h for c, h in zip(coeffs, history)) / sum(coeffs)
            assert torch.allclose(ema.shadow["weight"], want, rtol=0, atol=1e-12)
        live = model.weight.detach().clone()
        try:
            with ema.applied_to(model):
                assert torch.equal(model.weight, ema.shadow["weight"])
                raise KeyError("simulated evaluation failure")
        except KeyError:
            pass
        assert torch.equal(model.weight, live), "raw weights were not restored"

    def test_ema_checkpoint_selection() -> None:
        raw = {"w": torch.zeros(2)}
        payload = {"selected_weights": "ema", "ema": {
            "decay": 0.9, "num_updates": 3, "shadow": {"w": torch.ones(2)}}}
        assert torch.equal(select_checkpoint_weights(payload, raw, "auto")["w"], torch.ones(2))
        assert select_checkpoint_weights(payload, raw, "raw") is raw
        assert select_checkpoint_weights({}, raw, "auto") is raw  # old checkpoints
        try:
            select_checkpoint_weights({}, raw, "ema")
        except ValueError:
            pass
        else:
            raise AssertionError("missing EMA was not reported")
        nan = float("nan")
        assert best_validation_score({"val_loss": 2.0, "val_ema_loss": 1.0}) == (1.0, "ema")
        assert best_validation_score({"val_loss": 1.0, "val_ema_loss": 1.0}) == (1.0, "raw")
        assert best_validation_score({"val_loss": 1.0, "val_ema_loss": nan}) == (1.0, "raw")
        assert best_validation_score({"val_loss": nan, "val_ema_loss": 1.0}) == (1.0, "ema")

    def _qk_model(arch: str) -> BaseLM:
        model = build_model(
            _tiny_config(arch).model_copy(update={"qk_norm": True}), pad_token_id=0
        )
        # Non-uniform gains: with all-ones gains several ordering bugs are invisible.
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "q_norm" in name or "k_norm" in name:
                    param.uniform_(0.5, 2.0)
        return model

    def test_qk_norm_math() -> None:
        torch.manual_seed(1)
        cfg = _tiny_config("vanilla").model_copy(update={"qk_norm": True})
        attn = _qk_model("vanilla").blocks[0].attn.eval()
        b, seq, dh, h = 2, 7, cfg.head_dim, cfg.n_head
        x = 50.0 * torch.randn(b, seq, cfg.d_model)
        cos, sin = precompute_rope(dh, 64, cfg.rope_theta)
        c, s = cos[:seq].unsqueeze(0), sin[:seq].unsqueeze(0)

        # Independent reference: explicit normalization, softmax, and GQA.
        def norm(u: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
            return gain * u / (u.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()

        with torch.no_grad():
            q = attn.q_proj(x).view(b, seq, h, dh)
            k = attn.k_proj(x).view(b, seq, cfg.n_kv_head, dh)
            v = attn.v_proj(x).view(b, seq, cfg.n_kv_head, dh).transpose(1, 2)
            q = apply_rope(norm(q, attn.q_norm.weight), c, s).transpose(1, 2)
            k = apply_rope(norm(k, attn.k_norm.weight), c, s).transpose(1, 2)
            k, v = repeat_kv(k, attn.n_rep), repeat_kv(v, attn.n_rep)
            scores = q @ k.transpose(-1, -2) / math.sqrt(dh)
            bound = (attn.q_norm.weight * attn.k_norm.weight).abs().max() * math.sqrt(dh)
            assert scores.abs().max() <= bound * (1 + 1e-5), "logit bound violated"
            future = torch.ones(seq, seq, dtype=torch.bool).triu(1)
            probs = scores.masked_fill(future, float("-inf")).softmax(-1)
            expected = attn.o_proj((probs @ v).transpose(1, 2).reshape(b, seq, -1))
            got = attn(x, c, s)
            assert torch.allclose(got, expected, atol=1e-5), "attention != reference"

            # Scale invariance (exact up to eps).
            u = torch.randn(3, dh)
            assert torch.allclose(attn.q_norm(u), attn.q_norm(37.0 * u), atol=1e-4)

            # Shifting both positions equally must leave q'.k' unchanged.
            u, w = torch.randn(1, 1, 1, dh), torch.randn(1, 1, 1, dh)

            def score(m: int, n: int) -> torch.Tensor:
                a = apply_rope(attn.q_norm(u), cos[m][None, None], sin[m][None, None])
                z = apply_rope(attn.k_norm(w), cos[n][None, None], sin[n][None, None])
                return (a * z).sum()

            assert torch.allclose(score(9, 4), score(29, 24), atol=1e-4), (
                "QK norm broke the relative-position property of RoPE"
            )

    def test_qk_norm_models() -> None:
        for arch in ("vanilla", "simplelooped", "recursive"):
            torch.manual_seed(2)
            model = _qk_model(arch).eval()
            x = torch.randint(1, 128, (1, 12))
            changed = x.clone()
            changed[:, 8:] = torch.randint(1, 128, (1, 4))
            with torch.no_grad():
                full = model(x).logits
                other = model(changed).logits
                assert torch.allclose(full[:, :8], other[:, :8], atol=1e-5), (
                    f"{arch}: future tokens changed past logits"
                )
                cache = KVCache()
                model(x[:, :8], attention_mask=torch.ones(1, 8),
                      use_cache=True, cache=cache)
                for t in range(8, 12):
                    step = model(
                        x[:, t:t + 1], attention_mask=torch.ones(1, t + 1),
                        position_ids=torch.tensor([[t]]), use_cache=True, cache=cache,
                    ).logits
                    assert torch.allclose(step[:, -1], full[:, t], atol=1e-4), (
                        f"{arch}: cache/full mismatch at position {t}"
                    )
            model.train()
            model(x, targets=torch.randint(1, 128, (1, 12))).loss.backward()
            gains = [p for n, p in model.named_parameters()
                     if "q_norm" in n or "k_norm" in n]
            assert len(gains) == 2 * model.config.n_layer
            for p in gains:
                assert p.grad is not None and torch.isfinite(p.grad).all()
                assert p.grad.abs().sum() > 0, f"{arch}: dead QK gain"

    def test_qk_norm_config() -> None:
        for arch in ("vanilla", "simplelooped", "recursive"):
            cfg = _tiny_config(arch)
            on = cfg.model_copy(update={"qk_norm": True})
            torch.manual_seed(3)
            plain = build_model(cfg, pad_token_id=0)
            torch.manual_seed(3)
            normed = build_model(on, pad_token_id=0)
            a, b = plain.state_dict(), normed.state_dict()
            extra = set(b) - set(a)
            assert set(a) <= set(b) and len(extra) == 2 * cfg.n_layer
            assert all(b[n].shape == (cfg.head_dim,) for n in extra)
            # Same seed gives identical shared weights: a paired ablation.
            assert all(torch.equal(a[n], b[n]) for n in a)
            for c, m in ((cfg, plain), (on, normed)):
                assert c.param_estimate == count_parameters(m)[0], f"{arch}: count"
            for target, state in ((plain, b), (normed, a)):
                try:
                    load_state_strict(target, state, "qk-norm mismatch")
                except RuntimeError:
                    pass
                else:
                    raise AssertionError(f"{arch}: mismatched qk_norm loaded")

    check("RoPE preserves norms", test_rope)
    check("causal attention ignores the future", test_causal)
    check("KV cache equals full forward", test_cache)
    check("loss mask excludes ignored targets", test_loss_mask)
    check("left padding does not leak", test_left_padding)
    check("gradients flow and are finite", test_gradients)
    check("generation shapes", test_generation)
    check("chat loss mask includes EOS", test_chat_mask)
    check("answer parsing and statistics", test_parsing)
    check("McNemar exact and continuity-corrected tests", test_mcnemar)
    check("recursive state RMS stays bounded", test_recursion_stability)
    check("NLL diagnostics ignore smoothing/z-loss", test_pure_nll_diagnostics)
    check("last-step supervision equals full compute (loss, gradients)", test_last_step_matches_full_compute)
    check("last-step supervision saves FLOPs and activations", test_last_step_saves_compute)
    check("an ignored depth cannot poison the loss", test_zero_weight_depth_cannot_poison)
    check("eval keeps per-depth diagnostics", test_eval_keeps_depth_diagnostics)
    check("content holdout and n-gram decontamination", test_doc_bucket_and_decontam)
    check("evaluation coverage accounting", test_eval_accounting)
    check("repetition penalty is per-row", test_repetition_penalty_rows)
    check("torch Muon step matches an SVD reference", test_muon_math)
    check("float32 Muon matches torch Muon", test_float32_muon_matches_torch)
    check("phase presets preserve SFT resume state", test_phase_presets)
    check("sharding falls back on single-source datasets", test_shard_fallback)
    check("num_workers CLI override", test_num_workers_cli_override)
    check("every config field and YAML key has a CLI flag", test_all_config_fields_have_cli_flags)
    check("W&B run id and resume config", test_wandb_resume_config)
    check("optional HF checkpoint upload config and helper", test_hf_upload)
    check("metrics.jsonl logging, resume append, W&B mirror", test_metrics_logging)
    check("WSD schedule values and validation", test_wsd_schedule)
    check("EMA equals its closed form and restores weights", test_ema_closed_form)
    check("EMA checkpoint and best-score selection", test_ema_checkpoint_selection)
    check("QK norm matches a reference, is bounded, keeps RoPE", test_qk_norm_math)
    check("QK norm: causality, KV cache, gradients", test_qk_norm_models)
    check("QK norm: parameters, seeds, checkpoint mismatch", test_qk_norm_config)

    if failures:
        raise AssertionError(f"Self-tests failed: {failures}")
    LOGGER.info("All %d self-tests passed", 32)
    return 0


# ---------------------------------------------------------------------------
# Offline smoke test (synthetic data, full train/eval/checkpoint loop)
# ---------------------------------------------------------------------------


def _smoke_config(phase: str, output_dir: str) -> ExperimentConfig:
    seq_len = 64 if phase == "pretrain" else 128
    data = DataConfig(
        seq_len=seq_len, batch_size=2, grad_accum=2, num_workers=0,
        shuffle_buffer=8, val_batches=1, holdout_permille=200,
        drop_last=True, pin_memory=False,
    )
    model = ModelConfig(
        arch="recursive", vocab_size=256, d_model=64, n_head=4, n_kv_head=2,
        n_layer=2, max_seq_len=128, multiple_of=64, dropout=0.0,
        attention_dropout=0.0, n_passes=2, max_y_steps=2, max_z_steps=1,
    )
    train = TrainConfig(
        phase=phase, lr=1e-3, min_lr_ratio=0.5, warmup_ratio=0.0, steps=2,
        log_every=1, eval_every=1, checkpoint_every=1, precision="fp32",
        seed=0, compile=False, deterministic=False,
    )
    return ExperimentConfig(
        run_name=f"smoke-{phase}", output_dir=output_dir, tokenizer_path="unused",
        data=data, model=model, train=train, wandb_mode="disabled",
        save_predictions=False, eval_limit=2,
    )


def run_smoke_tests() -> int:
    """End-to-end offline test for pretrain and SFT phases."""
    configure_logging()
    tokenizer = CharTokenizer()

    def read_metrics(path: Path) -> list[dict[str, Any]]:
        assert path.exists(), f"missing metrics log {path}"
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [json.loads(line) for line in lines]

    with tempfile.TemporaryDirectory(prefix="looped-smoke-") as tmp:
        for phase in ("pretrain", "sft"):
            cfg = _smoke_config(phase, tmp)
            model = build_model(cfg.model, tokenizer.pad_token_id)
            train_loader, val_batches = build_dataloaders(
                cfg, tokenizer, rank=0, world_size=1, smoke=True
            )
            metrics_path = Path(tmp) / cfg.run_name / "metrics.jsonl"
            logger = Logger(
                cfg.wandb_project, cfg.run_name, "disabled", cfg.to_dict(),
                metrics_path=metrics_path,
            )
            try:
                stats = run_training(
                    cfg, tokenizer, model, train_loader, val_batches,
                    torch.device("cpu"), logger,
                )
            finally:
                logger.finish()
            records = read_metrics(metrics_path)
            assert {r["type"] for r in records} >= {"train", "eval", "event"}
            events = {r.get("event") for r in records if r["type"] == "event"}
            assert {"run_start", "run_end"} <= events
            train_rec = next(r for r in records if r["type"] == "train")
            for key in (
                "train/loss", "train/cce", "train/final_cce", "train/ppl",
                "train/mean_steps", "train/lr", "train/lr_scale",
                "train/grad_norm", "train/tokens_seen",
                "train/supervised_tokens", "train/step", "train/step_losses/1",
                "train/y_rms/0", "train/ponder", "train/expected_depth",
                "perf/window_train_seconds", "perf/train_seconds",
                "perf/window_tokens", "perf/window_steps", "perf/tokens_per_sec",
                "perf/step_time_sec", "perf/flops_per_sec", "perf/tflops",
                "perf/elapsed_wall_seconds", "perf/overall_tokens_per_sec",
            ):
                assert key in train_rec, f"{phase}: train log missing {key}"
            assert train_rec["perf/tokens_per_sec"] > 0, f"{phase}: missing throughput"
            assert train_rec["perf/window_train_seconds"] > 0
            eval_rec = next(r for r in records if r["type"] == "eval")
            for key in (
                "val_loss", "val_deep_cce", "val_ppl", "val_tokens",
                "val_batches", "val_step_losses/0", "val_step_losses/1",
                "val_y_rms/0", "val_ponder", "val_expected_depth",
                "perf/eval_seconds", "perf/eval_tokens_per_sec",
            ):
                assert key in eval_rec, f"{phase}: eval log missing {key}"
            assert eval_rec["perf/eval_seconds"] > 0
            assert eval_rec["perf/eval_tokens_per_sec"] > 0
            ckpt_path = Path(tmp) / cfg.run_name / "last.pt"
            assert ckpt_path.exists(), f"missing checkpoint {ckpt_path}"
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            for key in ("model", "optimizer", "scheduler", "step", "config"):
                assert key in payload, f"checkpoint missing {key}"
            out = model.generate(
                torch.tensor([[5, 6, 7, 8]]), max_new_tokens=4, eos_id=1,
                temperature=0.0,
            )
            assert out.shape[0] == 1 and out.shape[1] >= 5
            LOGGER.info("Smoke %s passed: best_val=%.4f steps=%d", phase,
                        stats["best_val"], int(stats["steps"]))

        # Resume the pretrain run for one more step to exercise --resume.
        pretrain_metrics = Path(tmp) / "smoke-pretrain" / "metrics.jsonl"
        before_lines = pretrain_metrics.read_text(encoding="utf-8").splitlines()
        resume_base = _smoke_config("pretrain", tmp)
        resume_cfg = resume_base.model_copy(
            update={
                "train": resume_base.train.model_copy(
                    update={"steps": 3, "resume": True}
                )
            }
        )
        model = build_model(resume_cfg.model, tokenizer.pad_token_id)
        train_loader, val_batches = build_dataloaders(
            resume_cfg, tokenizer, rank=0, world_size=1, smoke=True
        )
        logger = Logger(
            resume_cfg.wandb_project, resume_cfg.run_name, "disabled",
            resume_cfg.to_dict(), metrics_path=pretrain_metrics,
        )
        try:
            stats = run_training(
                resume_cfg, tokenizer, model, train_loader, val_batches,
                torch.device("cpu"), logger,
            )
        finally:
            logger.finish()
        assert int(stats["steps"]) == 3, f"resume did not advance to step 3: {stats}"
        after_lines = pretrain_metrics.read_text(encoding="utf-8").splitlines()
        assert len(after_lines) > len(before_lines)
        assert after_lines[: len(before_lines)] == before_lines
        resumed_records = read_metrics(pretrain_metrics)
        assert any(
            r["type"] == "event" and r.get("event") == "resume"
            for r in resumed_records[len(before_lines):]
        )
        assert any(
            r.get("type") == "train" and r.get("step") == 3
            for r in resumed_records[len(before_lines):]
        )
        payload = torch.load(
            Path(tmp) / resume_cfg.run_name / "last.pt",
            map_location="cpu", weights_only=True,
        )
        assert int(payload["step"]) == 3, "resumed checkpoint was not saved at step 3"
        LOGGER.info("Smoke resume passed: steps=%d", int(stats["steps"]))

        # WSD + EMA, with the last step deliberately off the eval cadence.
        base = _smoke_config("pretrain", tmp)
        train = TrainConfig.model_validate({
            **base.train.model_dump(), "schedule": "wsd", "steps": 5,
            "decay_start_step": 3, "eval_every": 3, "checkpoint_every": 100,
            "min_lr_ratio": 0.0, "ema": True, "ema_decay": 0.5,
        })
        cfg = base.model_copy(update={"train": train, "run_name": "smoke-wsd-ema"})
        model = build_model(cfg.model, tokenizer.pad_token_id)
        train_loader, val_batches = build_dataloaders(
            cfg, tokenizer, rank=0, world_size=1, smoke=True
        )
        ema_metrics_path = Path(tmp) / cfg.run_name / "metrics.jsonl"
        logger = Logger(
            cfg.wandb_project, cfg.run_name, "disabled", cfg.to_dict(),
            metrics_path=ema_metrics_path,
        )
        try:
            run_training(cfg, tokenizer, model, train_loader, val_batches,
                         torch.device("cpu"), logger)
        finally:
            logger.finish()
        out_dir = Path(tmp) / cfg.run_name
        last = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=True)
        branch = torch.load(out_dir / "stable_end.pt", map_location="cpu", weights_only=True)
        assert last["ema"]["num_updates"] == 5 and branch["step"] == 3
        ema_records = read_metrics(ema_metrics_path)
        final_eval = [r for r in ema_records if r["type"] == "eval"][-1]
        for key in ("val_ema_loss", "val_ema_ppl", "val_ema_deep_cce"):
            assert key in final_eval, f"EMA eval log missing {key}"
        assert "best_checkpoint" in {
            r.get("event") for r in ema_records if r["type"] == "event"
        }
        load_model_weights(model, out_dir / "last.pt", "ema")
        for name, param in model.named_parameters():
            assert torch.equal(param, last["ema"]["shadow"][name])
        LOGGER.info("Smoke WSD+EMA passed")
    LOGGER.info("All smoke tests passed")
    return 0


# ---------------------------------------------------------------------------
# CLI and entry point
# ---------------------------------------------------------------------------


class _ConfigOverrideAction(argparse.Action):
    """Store a generated CLI override as (dotted config path, value)."""

    def __init__(self, option_strings, dest, path: str, **kwargs):
        self.path = path
        super().__init__(option_strings, dest, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        overrides = getattr(namespace, "config_overrides", None)
        if overrides is None:
            overrides = []
            setattr(namespace, "config_overrides", overrides)
        # With nargs=0 argparse passes an empty list to the action; the real
        # value is in const (used by the generated boolean flag pairs).
        value = self.const if self.nargs == 0 else values
        overrides.append((self.path, value))


def _config_field_paths() -> list[tuple[str, Any]]:
    """Every writable config value, as (dotted path, annotation)."""
    nested = {
        "data": DataConfig,
        "model": ModelConfig,
        "train": TrainConfig,
    }
    paths: list[tuple[str, Any]] = []
    for name, info in ExperimentConfig.model_fields.items():
        if name in nested:
            for subname, subinfo in nested[name].model_fields.items():
                paths.append((f"{name}.{subname}", subinfo.annotation))
        else:
            paths.append((name, info.annotation))
    return paths


def _cli_arg_spec(annotation: Any) -> tuple[dict[str, Any], bool]:
    """Map a Pydantic annotation to argparse kwargs and a bool-flag marker."""
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Literal:
        return {"type": str, "choices": list(args)}, False
    if origin in (Union, types.UnionType):
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            spec, _ = _cli_arg_spec(non_none[0])
            caster = spec.get("type", str)
            spec["type"] = (
                lambda value: None
                if value.strip().lower() in {"none", "null", ""}
                else caster(value)
            )
            return spec, False
        # e.g. wandb_resume: bool | Literal[...]; defer validation to Pydantic.
        return {"type": str}, False
    if annotation is bool:
        return {}, True
    if annotation is int:
        return {"type": int}, False
    if annotation is float:
        return {"type": float}, False
    if annotation is str:
        return {"type": str}, False
    if origin in (list, tuple, set):
        return {"type": str, "nargs": "+"}, False
    return {"type": str}, False


# These two model fields are mirrors of train.label_smoothing / train.z_loss;
# ExperimentConfig._validate overwrites them from TrainConfig on every load.
_MIRRORED_CONFIG_PATHS = frozenset({"model.label_smoothing", "model.z_loss"})


def _add_all_config_flags(p: argparse.ArgumentParser) -> None:
    """Add a CLI flag for every YAML/config field not already flagged above."""
    used = {opt for action in p._actions for opt in action.option_strings}
    for path, annotation in _config_field_paths():
        if path in _MIRRORED_CONFIG_PATHS:
            continue
        spec, is_bool = _cli_arg_spec(annotation)
        namespaced = "--" + "-".join(path.split(".")).replace("_", "-")
        flat = "--" + path.split(".")[-1].replace("_", "-")
        positive: list[str] = []
        for opt in (namespaced, flat):
            if opt not in used:
                positive.append(opt)
                used.add(opt)
        if not positive:
            continue
        if is_bool:
            p.add_argument(
                *positive, dest="config_overrides", action=_ConfigOverrideAction,
                path=path, nargs=0, const=True,
                help=f"set {path} to true (default: from config)",
            )
            negative: list[str] = []
            for opt in ("--no-" + namespaced[2:], "--no-" + flat[2:]):
                if opt not in used:
                    negative.append(opt)
                    used.add(opt)
            if negative:
                p.add_argument(
                    *negative, dest="config_overrides", action=_ConfigOverrideAction,
                    path=path, nargs=0, const=False,
                    help=f"set {path} to false (default: from config)",
                )
        else:
            p.add_argument(
                *positive, dest="config_overrides", action=_ConfigOverrideAction,
                path=path, help=f"override config value {path}", **spec,
            )


def _apply_config_overrides(cfg: ExperimentConfig, overrides: Sequence[tuple[str, Any]]) -> None:
    """Apply dotted-path CLI overrides after explicit flags, before validation."""
    for path, value in overrides:
        parts = path.split(".")
        target: Any = cfg
        for part in parts[:-1]:
            target = getattr(target, part)
        setattr(target, parts[-1], value)
        if path == "data.num_workers" and value == 0:
            # DataConfig rejects prefetch_factor != None with zero workers.
            cfg.data.prefetch_factor = None


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Looped-depth language model training, mining, and evaluation."
    )
    p.add_argument("command", nargs="?", default="train",
                   choices=["train", "mine", "eval", "config", "self-test", "smoke-test"],
                   help="action to perform (default: train)")
    p.add_argument("--config", type=str, default=None, help="YAML/JSON experiment config")
    p.add_argument("--arch", choices=["vanilla", "simplelooped", "recursive"], default=None)
    p.add_argument(
        "--phase", choices=["pretrain", "sft", "rl"], default=None,
        help="'rl' means rejection-sampling fine-tuning (RFT/STaR), not policy gradient",
    )
    p.add_argument(
        "--deep-supervision", "--model-deep-supervision",
        dest="config_overrides", action=_ConfigOverrideAction,
        path="model.deep_supervision",
        choices=["uniform", "last", "decay"],
        help="recursive training objective across outer steps: uniform (mean over "
             "depths), last (final-step loss only; skips the LM head at earlier "
             "depths and, with --truncate-recurrence, their backward pass), or decay "
             "(later depths weighted more)",
    )
    trunc_group = p.add_mutually_exclusive_group()
    trunc_group.add_argument(
        "--truncate-recurrence", "--model-truncate-recurrence",
        dest="config_overrides", action=_ConfigOverrideAction,
        path="model.truncate_recurrence", nargs=0, const=True,
        help="enable truncated BPTT (detach recurrent y/z states between outer "
             "steps during training; no effect on inference)",
    )
    trunc_group.add_argument(
        "--no-truncate-recurrence", "--no-model-truncate-recurrence",
        dest="config_overrides", action=_ConfigOverrideAction,
        path="model.truncate_recurrence", nargs=0, const=False,
        help="disable truncated BPTT even if enabled in the config",
    )
    p.add_argument("--tokenizer", type=str, default=None, help="tokenizer.json path")
    p.add_argument("--eos-token", type=str, default=None,
                   help="EOS token string (needed if it cannot be inferred)")
    p.add_argument("--pad-token", type=str, default=None,
                   help="pad token string (default: reuse EOS)")
    p.add_argument("--checkpoint", type=str, default=None, help="checkpoint for init/eval/mine")
    p.add_argument("--init-checkpoint", dest="init_checkpoint", type=str, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument(
        "--num-workers", type=int, default=None,
        help="training DataLoader workers (0 disables worker processes; useful "
             "for debugging worker OOM/kill errors; validation always uses 0)",
    )
    p.add_argument("--device", type=str, default=None, help="auto, cpu, cuda, cuda:1, mps")
    p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--train-optimizer", "--optimizer",
        dest="config_overrides", action=_ConfigOverrideAction,
        path="train.optimizer", choices=["adamw", "muon"],
        help="optimizer family: adamw (default) or muon (hidden 2D matrices "
             "use torch.optim.Muon; embeddings, heads, norms and biases use AdamW)",
    )
    p.add_argument(
        "--train-muon-momentum", "--muon-momentum",
        dest="config_overrides", action=_ConfigOverrideAction,
        path="train.muon_momentum", type=float,
        help="Muon momentum (default: 0.95; used only with --optimizer muon)",
    )
    muon_nesterov = p.add_mutually_exclusive_group()
    muon_nesterov.add_argument(
        "--train-muon-nesterov", "--muon-nesterov",
        dest="config_overrides", action=_ConfigOverrideAction,
        path="train.muon_nesterov", nargs=0, const=True,
        help="enable Nesterov momentum for Muon (default: enabled)",
    )
    muon_nesterov.add_argument(
        "--no-train-muon-nesterov", "--no-muon-nesterov",
        dest="config_overrides", action=_ConfigOverrideAction,
        path="train.muon_nesterov", nargs=0, const=False,
        help="disable Nesterov momentum for Muon",
    )
    p.add_argument(
        "--train-muon-ns-steps", "--muon-ns-steps",
        dest="config_overrides", action=_ConfigOverrideAction,
        path="train.muon_ns_steps", type=int,
        help="Newton-Schulz iterations for Muon (default: 5)",
    )
    p.add_argument(
        "--train-muon-ns-coefficients", "--muon-ns-coefficients",
        dest="config_overrides", action=_ConfigOverrideAction,
        path="train.muon_ns_coefficients", type=float, nargs=3,
        metavar=("A", "B", "C"),
        help="quintic Newton-Schulz coefficients for Muon "
             "(default: 3.4445 -4.7750 2.0315)",
    )
    p.add_argument(
        "--train-muon-eps", "--muon-eps",
        dest="config_overrides", action=_ConfigOverrideAction,
        path="train.muon_eps", type=float,
        help="Muon Newton-Schulz norm clamp (default: 1e-7)",
    )
    p.add_argument(
        "--train-muon-adjust-lr-fn", "--muon-adjust-lr-fn",
        dest="config_overrides", action=_ConfigOverrideAction,
        path="train.muon_adjust_lr_fn",
        choices=["match_rms_adamw", "original", "spectral_unclamped"],
        help="Muon LR scaling: match_rms_adamw reuses train.lr from AdamW "
             "(default); original/spectral_unclamped usually need a larger LR",
    )
    p.add_argument("--resume", action="store_true", help="resume the latest checkpoint")
    hf_group = p.add_mutually_exclusive_group()
    hf_group.add_argument(
        "--hf-upload", dest="hf_upload", action="store_true", default=None,
        help="automatically upload each saved checkpoint to a Hugging Face "
             "dataset or model repo (requires --hf-repo or train.hf_repo_id, "
             "plus a write HF_TOKEN)",
    )
    hf_group.add_argument(
        "--no-hf-upload", dest="hf_upload", action="store_false", default=None,
        help="disable Hugging Face checkpoint uploads even if enabled in the config",
    )
    p.add_argument(
        "--hf-repo", type=str, default=None,
        help="Hugging Face repo id for checkpoint uploads, e.g. USER/thesis-runs or USER/RIAYN",
    )
    p.add_argument(
        "--hf-repo-type", choices=["dataset", "model"], default=None,
        help="Hugging Face repo type for checkpoint uploads (default: dataset)",
    )
    p.add_argument("--compile", action="store_true", help="enable torch.compile")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default=None)
    p.add_argument("--wandb-project", type=str, default=None)
    p.add_argument("--wandb-group", type=str, default=None,
                   help="W&B group name used to organize related runs")
    p.add_argument("--wandb-run-id", type=str, default=None,
                   help="W&B run ID to reuse (with --wandb-resume) or to fix deterministically")
    p.add_argument(
        "--wandb-resume", nargs="?", const="allow", default=None,
        choices=["allow", "must", "never", "auto"],
        help="resume the W&B run named by --wandb-run-id: allow (default when no value is "
             "given) resumes if present else creates it, must requires an existing run, "
             "never/auto defer to W&B; omit to always start a new run",
    )
    p.add_argument("--eval-benchmarks", nargs="+", default=None)
    p.add_argument("--eval-limit", type=int, default=None)
    p.add_argument("--mine-limit", type=int, default=None)
    p.add_argument("--mine-samples", type=int, default=None)
    p.add_argument("--self-test", action="store_true", help="run CPU invariant tests and exit")
    p.add_argument("--smoke-test", action="store_true", help="run an offline end-to-end test and exit")
    p.add_argument("--verbose", action="store_true")
    _add_all_config_flags(p)
    return p


def load_experiment(args: argparse.Namespace) -> ExperimentConfig:
    """Load a config file, then apply explicit CLI overrides."""
    if args.config:
        cfg = ExperimentConfig.from_file(args.config)
    else:
        cfg = ExperimentConfig()

    if args.phase:
        # --phase supplies phase-appropriate defaults, but explicit keys from a
        # config file always win.  Without a config, this is just a preset.
        explicit = {
            name: getattr(cfg.train, name) for name in cfg.train.model_fields_set
        }
        base = TrainConfig.for_phase(args.phase)
        cfg.train = base.model_copy(update=explicit) if explicit else base
        cfg.train.phase = args.phase
        if args.phase in {"sft", "rl"} and args.config:
            # A pretraining config often sets lr/steps explicitly.  Keeping
            # them is the documented merge rule, but at fine-tuning time the
            # pretraining LR and horizon are rarely what the user intends.
            if "lr" in explicit and explicit["lr"] > 1e-4 and args.phase == "sft":
                LOGGER.warning(
                    "phase=sft keeps the config's lr=%g (explicit config keys win); "
                    "SFT commonly uses 1e-5 to 1e-4. Use a phase-specific config.",
                    explicit["lr"],
                )
            if ("steps" in explicit and args.steps is None
                    and explicit["steps"] > 10 * TrainConfig.for_phase(args.phase).steps):
                LOGGER.warning(
                    "phase=%s keeps the config's steps=%d (phase default is %d); "
                    "check that this is the intended fine-tuning horizon.",
                    args.phase, explicit["steps"],
                    TrainConfig.for_phase(args.phase).steps,
                )
    if args.arch:
        # model_copy(update=...) skips validation; revalidate so that e.g.
        # use_act on a vanilla model is rejected before building anything.
        cfg.model = ModelConfig.model_validate(
            {**cfg.model.model_dump(), "arch": args.arch}
        )
    if args.tokenizer:
        cfg.tokenizer_path = args.tokenizer
    if args.eos_token:
        cfg.tokenizer_eos_token = args.eos_token
    if args.pad_token:
        cfg.tokenizer_pad_token = args.pad_token
    if args.checkpoint:
        cfg.init_checkpoint = args.checkpoint
    if args.init_checkpoint:
        cfg.init_checkpoint = args.init_checkpoint
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.run_name:
        cfg.run_name = args.run_name
    if args.steps is not None:
        cfg.train.steps = args.steps
    if args.batch_size is not None:
        cfg.data.batch_size = args.batch_size
    if args.seq_len is not None:
        cfg.data.seq_len = args.seq_len
    if args.grad_accum is not None:
        cfg.data.grad_accum = args.grad_accum
    if args.num_workers is not None:
        cfg.data.num_workers = args.num_workers
        # DataConfig rejects num_workers=0 with a non-null prefetch_factor.
        # --num-workers 0 is a debugging override, so relax that config key.
        if args.num_workers == 0:
            cfg.data.prefetch_factor = None
    if args.precision:
        cfg.train.precision = args.precision
    if args.seed is not None:
        cfg.train.seed = args.seed
    if args.resume:
        cfg.train.resume = True
    if getattr(args, "hf_upload", None) is not None:
        cfg.train.hf_upload = bool(args.hf_upload)
    if getattr(args, "hf_repo", None):
        cfg.train.hf_repo_id = args.hf_repo
    if getattr(args, "hf_repo_type", None):
        cfg.train.hf_repo_type = args.hf_repo_type
    if args.compile:
        cfg.train.compile = True
    if args.no_compile:
        cfg.train.compile = False
    if args.deterministic:
        cfg.train.deterministic = True
    if args.no_wandb:
        cfg.wandb_mode = "disabled"
    if args.wandb_mode:
        cfg.wandb_mode = args.wandb_mode
    if args.wandb_project:
        cfg.wandb_project = args.wandb_project
    if args.wandb_group:
        cfg.wandb_group = args.wandb_group
    if args.wandb_run_id:
        cfg.wandb_run_id = args.wandb_run_id
    if args.wandb_resume is not None:
        cfg.wandb_resume = args.wandb_resume
    if args.eval_limit is not None:
        cfg.eval_limit = args.eval_limit
    if args.mine_limit is not None:
        cfg.mine_limit = args.mine_limit
    if args.mine_samples is not None:
        cfg.mine_samples_per_prompt = args.mine_samples
    _apply_config_overrides(cfg, getattr(args, "config_overrides", None) or [])

    if cfg.model.max_seq_len < cfg.data.seq_len:
        cfg.model.max_seq_len = cfg.data.seq_len
    # Re-validate after all direct assignments so CLI values obey the same
    # constraints as file values (e.g. --batch-size 0 must fail here).
    cfg = ExperimentConfig.model_validate(cfg.to_dict())
    # Checked after CLI overrides so a config can enable hf_upload while
    # --hf-repo supplies the destination on the command line.
    if cfg.train.hf_upload and not (cfg.train.hf_repo_id or "").strip():
        raise ValueError(
            "train.hf_upload=true requires train.hf_repo_id "
            "(pass --hf-repo USER/thesis-runs or set train.hf_repo_id in the config)"
        )
    return cfg


def load_model_weights(model: nn.Module, path: str | Path, weights: str = "auto") -> None:
    """Load a checkpoint's model weights only (for eval or mining).

    Optimizer/scheduler state is intentionally ignored.  Vocabulary rows are
    copied when the tokenizer changed, with a warning; all other shape
    mismatches raise a descriptive error instead of silently reinitializing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch < 2.6
        payload = torch.load(path, map_location="cpu")
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {path} safely ({exc}); only load trusted checkpoints"
        ) from exc

    state = payload.get("model", payload.get("model_state_dict", payload)) if isinstance(payload, dict) else payload
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint {path} does not contain a state dict")
    if isinstance(payload, dict):
        state = select_checkpoint_weights(payload, state, weights)
    state = {
        k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in state.items()
    }
    raw = unwrap_model(model)
    saved_cfg = payload.get("config") if isinstance(payload, dict) else None
    saved = saved_cfg.get("model", {}) if isinstance(saved_cfg, dict) else {}
    if saved.get("arch") and saved["arch"] != getattr(raw.config, "arch", None):
        LOGGER.warning(
            "Checkpoint arch=%s but model arch=%s; loading may be incomplete",
            saved["arch"], getattr(raw.config, "arch", None),
        )

    if "embed.weight" in state:
        old_rows = state["embed.weight"].shape[0]
        new_rows = raw.embed.weight.shape[0]
        if old_rows != new_rows:
            LOGGER.warning("Resizing embeddings from %d to %d rows", old_rows, new_rows)
            kept = min(old_rows, new_rows)
            with torch.no_grad():
                raw.embed.weight[:kept].copy_(state["embed.weight"][:kept])
                if raw.embed.padding_idx is not None:
                    raw.embed.weight[raw.embed.padding_idx].zero_()
            # Keep a correctly shaped tensor in the state dict: dropping the
            # key would make load_state_dict report the (already copied)
            # embedding as missing.
            state["embed.weight"] = raw.embed.weight.detach().cpu()
            head = getattr(raw, "lm_head", None)
            if head is not None and "lm_head.weight" in state:
                with torch.no_grad():
                    head.weight[:kept].copy_(state["lm_head.weight"][:kept])
                state["lm_head.weight"] = head.weight.detach().cpu()

    load_state_strict(raw, state, path)
    LOGGER.info("Loaded weights from %s", path)


def load_state_strict(model: nn.Module, state: dict[str, torch.Tensor], source: str | Path) -> None:
    """Load weights, but fail on structural mismatches.

    ``strict=False`` is appropriate for optional components (a halting head
    added or removed between phases) but not for transformer blocks: silently
    leaving a block randomly initialized produces a broken model that still
    trains and looks plausible.  Shape-critical mismatches are errors.
    """
    raw = unwrap_model(model)
    state = dict(state)
    if not hasattr(raw, "halt_head"):
        state = {k: v for k, v in state.items() if not k.startswith("halt_head.")}
    if getattr(raw, "lm_head", None) is None:
        state.pop("lm_head.weight", None)

    missing, unexpected = raw.load_state_dict(state, strict=False)
    fatal_missing = [k for k in missing if not k.startswith("halt_head.")]
    if fatal_missing:
        raise RuntimeError(
            f"{source} is missing required weights: {fatal_missing[:8]}. "
            "Build the model with the checkpoint's architecture (the CLI does "
            "this automatically when --config is omitted)."
        )
    if missing:
        LOGGER.warning(
            "Halting head not present in %s; it starts at its neutral init", source
        )
    if unexpected:
        raise RuntimeError(
            f"{source} contains weights this model does not use: {unexpected[:8]}. "
            "Check arch/d_model/n_layer/tie_embeddings/qk_norm."
        )


def checkpoint_saved_config(path: str | Path) -> dict[str, Any]:
    """Return the ``config`` block stored in a checkpoint, if any.

    Eval and mining must rebuild exactly the architecture that produced the
    weights.  Rather than asking the user to retype it, read it back from the
    checkpoint when no explicit --config was supplied.
    """
    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch < 2.6
        payload = torch.load(Path(path), map_location="cpu")
    if isinstance(payload, dict):
        saved = payload.get("config")
        if isinstance(saved, dict):
            return saved
    return {}


def resolve_checkpoint(cfg: ExperimentConfig) -> Path:
    candidates = [
        Path(cfg.init_checkpoint) if cfg.init_checkpoint else None,
        Path(cfg.output_dir) / cfg.run_name / "best.pt",
        Path(cfg.output_dir) / cfg.run_name / "last.pt",
    ]
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return candidate
    raise FileNotFoundError(
        "No checkpoint found. Pass --checkpoint PATH or train a model first; "
        f"looked in {cfg.output_dir / cfg.run_name}."
    )


def init_distributed() -> tuple[int, int, int, Any]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world <= 1:
        return 0, 1, 0, None
    import torch.distributed as dist

    if not dist.is_available():
        raise RuntimeError("torch.distributed is unavailable; install a distributed build")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        backend = "nccl"
    else:
        backend = "gloo"
    dist.init_process_group(backend=backend)
    return dist.get_rank(), dist.get_world_size(), local_rank, dist


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point.  No work happens at import time."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    configure_logging(args.verbose)

    if args.self_test or args.command == "self-test":
        return run_self_tests()
    if args.smoke_test or args.command == "smoke-test":
        return run_smoke_tests()

    cfg = load_experiment(args)
    if args.command == "config":
        print(json.dumps(cfg.to_dict(), indent=2))
        return 0

    # For eval/mine, rebuild the checkpoint's architecture unless the user
    # supplied an explicit config that intentionally overrides it.
    checkpoint: Path | None = None
    if args.command in {"eval", "mine"}:
        checkpoint = resolve_checkpoint(cfg)
        saved = checkpoint_saved_config(checkpoint)
        if args.config is None and saved.get("model"):
            cfg.model = ModelConfig.model_validate(saved["model"])
            LOGGER.info("Using the model config saved in %s", checkpoint)
        saved_tokenizer = saved.get("tokenizer_path")
        if (not args.tokenizer and isinstance(saved_tokenizer, str)
                and Path(saved_tokenizer).exists()):
            cfg.tokenizer_path = saved_tokenizer
        if not args.eos_token and isinstance(saved.get("tokenizer_eos_token"), str):
            cfg.tokenizer_eos_token = saved["tokenizer_eos_token"]
        if not args.pad_token and isinstance(saved.get("tokenizer_pad_token"), str):
            cfg.tokenizer_pad_token = saved["tokenizer_pad_token"]

    # Phase transitions: rebuild the pretrained architecture before loading,
    # or fail loudly if an explicitly supplied config contradicts it.
    if args.command == "train" and cfg.init_checkpoint:
        init_path = Path(cfg.init_checkpoint)
        if init_path.exists():
            saved = checkpoint_saved_config(init_path)
            if saved.get("model"):
                saved_model = ModelConfig.model_validate(saved["model"])
                if args.config is None:
                    # The saved model config replaces cfg.model below; do not
                    # let that silently discard an explicit --[no-]qk-norm.
                    requested = dict(getattr(args, "config_overrides", None) or [])
                    wanted = requested.get("model.qk_norm", saved_model.qk_norm)
                    if wanted != saved_model.qk_norm:
                        raise ValueError(
                            f"qk_norm={wanted} was requested but --init-checkpoint "
                            f"was trained with qk_norm={saved_model.qk_norm}. QK "
                            "norm changes the attention function; use the same "
                            "setting or pretrain again."
                        )
                    saved_model = saved_model.model_copy(update={
                        "max_seq_len": max(saved_model.max_seq_len, cfg.data.seq_len)
                    })
                    cfg.model = saved_model
                    LOGGER.info("Using the model config saved in %s", init_path)
                else:
                    structural = (
                        "arch", "d_model", "n_head", "n_kv_head", "n_layer",
                        "multiple_of", "tie_embeddings", "attention_type",
                        "qk_norm",
                    )
                    mismatch = {
                        f: (getattr(cfg.model, f), getattr(saved_model, f))
                        for f in structural
                        if getattr(cfg.model, f) != getattr(saved_model, f)
                    }
                    if mismatch:
                        raise ValueError(
                            "Config and --init-checkpoint disagree on structural "
                            f"fields (config, checkpoint): {mismatch}. Remove "
                            "those overrides or start from scratch."
                        )
                    if cfg.model.vocab_size < saved_model.vocab_size:
                        raise ValueError(
                            f"Config vocab_size={cfg.model.vocab_size} is smaller "
                            f"than the checkpoint's {saved_model.vocab_size}; "
                            "embeddings would lose rows."
                        )
                    for name in ("max_y_steps", "max_z_steps", "n_passes", "use_act"):
                        if getattr(cfg.model, name) != getattr(saved_model, name):
                            LOGGER.warning(
                                "Changing %s from %s (checkpoint) to %s (config)",
                                name, getattr(saved_model, name),
                                getattr(cfg.model, name),
                            )
            saved_tokenizer = saved.get("tokenizer_path")
            if (args.config is None and not args.tokenizer
                    and isinstance(saved_tokenizer, str)
                    and Path(saved_tokenizer).exists()):
                cfg.tokenizer_path = saved_tokenizer
            if (args.config is None and not args.eos_token
                    and isinstance(saved.get("tokenizer_eos_token"), str)):
                cfg.tokenizer_eos_token = saved["tokenizer_eos_token"]
            if (args.config is None and not args.pad_token
                    and isinstance(saved.get("tokenizer_pad_token"), str)):
                cfg.tokenizer_pad_token = saved["tokenizer_pad_token"]

    set_seed(cfg.train.seed, cfg.train.deterministic)
    configure_backends(cfg.train.tf32)
    rank, world_size, local_rank, dist = init_distributed()
    if args.device:
        device = resolve_device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda", local_rank if world_size > 1 else 0)
    else:
        device = resolve_device("auto")
    if rank == 0:
        LOGGER.info("device=%s rank=%d world=%d", device, rank, world_size)
        print_compute_report(cfg.model)

    tokenizer = load_tokenizer(
        cfg.tokenizer_path,
        eos_token=cfg.tokenizer_eos_token,
        pad_token=cfg.tokenizer_pad_token,
    )
    if len(tokenizer) > cfg.model.vocab_size:
        raise ValueError(
            f"Tokenizer has {len(tokenizer)} tokens but model.vocab_size="
            f"{cfg.model.vocab_size}; increase it (the checkpoint vocabulary must match)."
        )
    pad_id = int(tokenizer.pad_token_id)
    if not 0 <= pad_id < cfg.model.vocab_size:
        raise ValueError("Tokenizer pad id is outside the model vocabulary")

    model: nn.Module = build_model(cfg.model, pad_id)
    if cfg.train.compile and hasattr(torch, "compile"):
        LOGGER.info("Compiling the model (first steps will be slow)")
        model = torch.compile(model)
    model = model.to(device)
    if world_size > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP

        model = DDP(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            output_device=device.index if device.type == "cuda" else None,
        )

    try:
        if args.command == "train":
            out_dir = Path(cfg.output_dir) / cfg.run_name
            out_dir.mkdir(parents=True, exist_ok=True)
            if rank == 0:
                (out_dir / "config.json").write_text(
                    json.dumps(cfg.to_dict(), indent=2), encoding="utf-8"
                )
            train_loader, val_batches = build_dataloaders(
                cfg, tokenizer, rank=rank, world_size=world_size
            )
            logger = Logger(
                cfg.wandb_project, cfg.run_name,
                cfg.wandb_mode if rank == 0 else "disabled",
                cfg.to_dict(), job_type=cfg.train.phase,
                run_id=cfg.wandb_run_id, resume=cfg.wandb_resume,
                group=cfg.wandb_group,
                metrics_path=(out_dir / "metrics.jsonl") if rank == 0 else None,
            )
            try:
                stats = run_training(
                    cfg, tokenizer, model, train_loader, val_batches,
                    device, logger, rank, world_size,
                )
                if rank == 0:
                    LOGGER.info("Training finished: %s", stats)
            finally:
                logger.finish()
            return 0

        if world_size > 1:
            raise RuntimeError("mine/eval must run on a single process (not torchrun)")
        assert checkpoint is not None
        load_model_weights(model, checkpoint, cfg.checkpoint_weights)

        if args.command == "mine":
            stats = mine_rejection_samples(model, tokenizer, cfg, device)
            print(json.dumps(stats, indent=2))
            return 0

        if args.command == "eval":
            results = run_evaluation(
                cfg, model, tokenizer, device, names=args.eval_benchmarks
            )
            print(json.dumps(results, indent=2))
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    finally:
        if dist is not None:
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
