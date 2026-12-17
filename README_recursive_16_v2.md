# Looped-Depth Language Models — v2

Main artifact: `thesis_recursive_16_pretrain_v2.py` (single file, no required
network access for the invariant and smoke tests). The original
`thesis_recursive_16_pretrain.py` is kept only as a reference; it contains live
credentials. Revoke/rotate those credentials and do not distribute that file.

The concrete thesis experiment sequence, model scales, token budgets, config
catalog, and copy-paste Colab/Kaggle commands are in
**[THESIS_EXPERIMENT_PLAN.md](THESIS_EXPERIMENT_PLAN.md)**.

## What the code implements

Three decoder-only architectures sharing one pre-norm transformer block:

| `arch` | Unique blocks | Block applications per token |
|---|---:|---:|
| `vanilla` | `n_layer` | `n_layer` |
| `simplelooped` | `n_layer` | `n_layer * n_passes` |
| `recursive` | `n_layer` | `n_layer * max_y_steps * (max_z_steps + 1)` |

For the recursive model, for each outer step `t`:

```
z = z + (y + x)
repeat max_z_steps times:
    z = Blocks(z)
y = y + z
y = Blocks(y)
```

`y_0 = z_0 = 0`; no hidden state is carried across minibatches. Input
embeddings are normalized once (`input_norm`), and the recurrent state is
re-normalized before every block application (`state_norm`). Without these
RMSNorms the residual state grows roughly linearly with depth (RMS ~1 -> ~450
over 128 applications), swamping the 0.02-std embedding and losing input
conditioning. The two extra RMSNorm gains are included in `param_estimate`.
Checkpoints created before this normalization was added are incompatible with
the current recursive forward pass.

The default `n_layer=8, max_y_steps=4, max_z_steps=3` therefore performs
**128** block applications per token, not 16. It has roughly 30.9M parameters at
`d_model=512, vocab_size=16384`. If "16" in the old name meant 16 block
applications, use e.g. `n_layer=4, max_y_steps=2, max_z_steps=1` (4·2·2 = 16),
or `simplelooped` with `n_layer=8, n_passes=2`. Do not silently relabel a
128-application model as "16".

## Install

CPU:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install "pydantic>=2" numpy pyyaml tqdm
```

CUDA: install the matching `torch` wheel from pytorch.org, then the same extra
packages. For real datasets, tokenizers, and W&B:

```bash
python -m pip install datasets transformers wandb
```

Set credentials only through the environment (never in source):

```bash
# PowerShell
$env:HF_TOKEN = "..."
$env:WANDB_API_KEY = "..."
```

## Verify without network

```bash
python thesis_recursive_16_pretrain_v2.py self-test
python thesis_recursive_16_pretrain_v2.py smoke-test
```

`self-test` checks RoPE norm preservation, causal invariance, KV-cache
equivalence, loss masking, left padding, gradient flow, generation, chat masks,
recursive RMS stability, pure-NLL diagnostics, content-hash holdout /
decontamination helpers, evaluation coverage accounting, and answer/statistics
utilities. `smoke-test` trains and evaluates both pretraining and SFT on
synthetic data, writes a resumable checkpoint, and reloads it with
`weights_only=True`. Both tests are offline; smoke-test disables benchmark
decontamination.

## Data and tokenizer

The script expects a Hugging Face fast-tokenizer file, e.g.
`modern_reasoning_tokenizer.json`. A bare `tokenizer.json` has no
`tokenizer_config.json`, so EOS is inferred from common spellings
(`<|endoftext|>`, `</s>`, `<|im_end|>`, ...); if inference fails, pass
`--eos-token TOKEN`. If the tokenizer has no pad token, EOS is reused as
padding so the vocabulary does not change. Importantly, the EOS embedding is
never frozen as a padding row: padding is excluded by attention/loss masks, so
the model can learn to emit EOS. The model's `vocab_size` must be at least
`len(tokenizer)`.

`train_tokenizer.py train` accepts an optional YAML config; the shipped
`configs/tokenizer.yaml` contains every training setting and W&B option:

```bash
python train_tokenizer.py train --config configs/tokenizer.yaml \
  --out modern_reasoning_tokenizer.json
# optional W&B (standard logging still runs):
#   --wandb --wandb-run-name tokenizer-16k   (set WANDB_API_KEY in env/secrets)
```

Explicit CLI flags override YAML values. YAML keys are the long flag names
with `-` replaced by `_`, and negated flags use positive names
(`split_digits`, `decontaminate`). The full flag table and W&B details are in
`THESIS_EXPERIMENT_PLAN.md` Section 3.

On Windows, DataLoader workers use `spawn`, and streaming Hugging Face
iterators cannot be pickled. The loader detects this and falls back to
`num_workers=0` with a warning; use Linux/macOS for multi-worker streaming.

The old TinyCodes/TinyTextbooks links no longer resolve publicly. The
pretraining mixture uses public `codeparrot-clean` and `finemath-3plus`
instead. All source names are in `PRETRAIN_SPECS` and `SFT_SPECS`; edit those
lists to change the mixture. Weights are validated to sum to 1.

The train/validation holdout is a content-hash split: the same document stays
on the same side across reordering, worker sharding, or stream restarts. (An
index-based split silently changes when any of those change.)

**Benchmark decontamination is on by default.** When building real data
loaders, the script downloads the official evaluation splits listed in
`data.decontaminate_benchmarks` (default: GSM8K test, COPA validation, BoolQ
validation, RuleTaker test), builds a blocklist of 13-word n-gram hashes, and
drops any training/validation document sharing an n-gram with those splits.
Removal counts are logged periodically and when a source pass finishes. Set
`data.decontaminate: false` (or lower/raise `decontaminate_ngram`) in your
config when debugging, and report the settings plus removal counts in the
thesis methodology. The offline smoke-test disables this network-dependent
step automatically.

## Commands

Pretrain:

```bash
python thesis_recursive_16_pretrain_v2.py train \
  --arch recursive --phase pretrain \
  --tokenizer modern_reasoning_tokenizer.json \
  --steps 50000 --batch-size 8 --grad-accum 8 \
  --output-dir runs --run-name recursive-16-pretrain
```

SFT from a pretrained checkpoint:

```bash
python thesis_recursive_16_pretrain_v2.py train \
  --arch recursive --phase sft \
  --tokenizer modern_reasoning_tokenizer.json \
  --init-checkpoint runs/recursive-16-pretrain/last.pt \
  --steps 2000 --output-dir runs --run-name recursive-16-sft
```

Rejection-sampling fine-tuning (STaR/RFT, **not** policy-gradient RL):

```bash
python thesis_recursive_16_pretrain_v2.py mine \
  --tokenizer modern_reasoning_tokenizer.json \
  --checkpoint runs/recursive-16-sft/best.pt \
  --mine-limit 1000 --mine-samples 4

python thesis_recursive_16_pretrain_v2.py train \
  --arch recursive --phase rl \
  --tokenizer modern_reasoning_tokenizer.json \
  --init-checkpoint runs/recursive-16-sft/best.pt \
  --steps 500 --output-dir runs --run-name recursive-16-rft
```

Evaluation (official splits; Magicoder is excluded because it is in
pretraining):

```bash
python thesis_recursive_16_pretrain_v2.py eval \
  --tokenizer modern_reasoning_tokenizer.json \
  --checkpoint runs/recursive-16-sft/best.pt \
  --eval-benchmarks gsm8k copa ruletaker boolq wikitext
```

Evaluation reports `n` and `n_total` with `coverage`. Every row of an official
split stays in the accuracy denominator: prompts that exceed `max_seq_len` or
unparseable outputs count as wrong rather than being skipped. Teacher-forced
answer NLL is reported only when prompt + gold answer + EOS fits (check
`tokens` and per-row `loss`). WikiText-103 test is scored with strided,
non-overlapping windows over the full concatenated split and reports both
token-level loss/PPL and bits-per-byte (`bpb`); SmolTalk chat rows are rendered
with the same chat template rather than assumed to be dict rows.

Multi-GPU:

```bash
torchrun --standalone --nproc_per_node=4 \
  thesis_recursive_16_pretrain_v2.py train \
  --arch recursive --phase pretrain \
  --tokenizer modern_reasoning_tokenizer.json
```

## Config files

`--config path.yaml` loads a full `ExperimentConfig`. The block below is the
older 30.94M-parameter / 50k-step example (`configs/recursive_16_pretrain.yaml`);
the recommended thesis schedule uses the `pilot_*`, `main_*`, and `sft_*`
configs described in `THESIS_EXPERIMENT_PLAN.md`. Configuration syntax example:

```yaml
run_name: recursive-16-pretrain
output_dir: runs
tokenizer_path: modern_reasoning_tokenizer.json
# tokenizer_eos_token: "<|endoftext|>"   # only if inference fails
# tokenizer_pad_token: null              # default: reuse EOS
data:
  seq_len: 512
  batch_size: 8
  grad_accum: 8
  num_workers: 4
  shuffle_buffer: 500
  val_batches: 20
  holdout_permille: 10
  decontaminate: true
  decontaminate_ngram: 13
  decontaminate_benchmarks: [gsm8k, copa, boolq, ruletaker]
model:
  arch: recursive
  vocab_size: 16384
  d_model: 512
  n_head: 8
  n_kv_head: 2
  n_layer: 8
  max_seq_len: 512
  multiple_of: 128
  dropout: 0.0
  attention_dropout: 0.0
  max_y_steps: 4
  max_z_steps: 3
  deep_supervision: uniform
train:
  phase: pretrain
  lr: 0.0004
  steps: 50000
  precision: bf16
  eval_every: 500
  checkpoint_every: 500
wandb_mode: disabled
```

`--phase` supplies phase defaults (learning rate, step count, eval cadence) but
**explicit keys in the config always win** and are merged over those defaults.
So `--config my_sft.yaml --phase sft` keeps your `lr`/`steps`/`batch_size` and
changes only unspecified phase fields. `--phase` without a config is a pure
preset.

Eval and mining rebuild the architecture from the checkpoint when `--config`
is omitted; `train --init-checkpoint` does the same for phase transitions.
Structural mismatches raise instead of silently random-initializing missing
blocks.

## Resuming across Colab/Kaggle session limits

`--resume` restores model weights, optimizer, scheduler, scaler, RNG state,
step counter, and best validation loss from
`<output_dir>/<run_name>/last.pt`. `last.pt` is written atomically whenever
validation improves and every `checkpoint_every` optimizer steps, so choose an
interval comfortably shorter than your session budget (e.g. 100-500 steps).
Work done since the last checkpoint is lost if the runtime is killed; Python
`KeyboardInterrupt` (a manual notebook stop) does not reach the loop's final
save, so rely on periodic `last.pt` checkpoints.

On resume, a short prefix is fast-forwarded to preserve data order. If the
restored step is past the 2000-microbatch replay cap, the code cannot seek a
streaming corpus; it restarts the source with a step-derived shuffle seed so
you do not replay the first documents in every new session. Holdout is
content-hashed, so this does not change validation membership. Exact streaming
position is therefore not restored on long resumes; the log says when this
happens. Use the same `run_name` and `output_dir` pointing at persistent storage
(e.g. mounted Google Drive or a Kaggle output/dataset path), and pass
`--resume` on each new session:

```bash
python thesis_recursive_16_pretrain_v2.py train \
  --arch recursive --phase pretrain \
  --tokenizer modern_reasoning_tokenizer.json \
  --output-dir /content/drive/MyDrive/thesis_runs \
  --run-name recursive-16-pretrain --resume
```

The periodic `last.pt` checkpoint is the resume anchor; `best.pt` and
`step_*.pt` are for evaluation/archival.

### Optional Hugging Face checkpoint upload

Checkpoint upload is **off by default**. Enable it per run with
`--hf-upload --hf-repo USER/thesis-runs`, or with:

```yaml
train:
  hf_upload: true
  hf_repo_id: USER/thesis-runs
```

Use `--no-hf-upload` to disable it even when a config enables it. When active,
rank 0 uploads the files just written after every local `Trainer.save` call:
`last.pt` and `config.json`, `best.pt` on a validation improvement, and
`step_<step>.pt` every `checkpoint_every` steps, under
`<repo_id>/<run_name>/` in a Hugging Face Dataset repo. It requires
`pip install huggingface_hub`, a write token in `HF_TOKEN` (or `hf auth login`),
and an existing repo (`python hf_sync.py init --repo-id USER/thesis-runs`).
Uploads are synchronous and non-fatal: failures log a warning and training
continues locally. `hf_sync.py pull` restores the same layout for `--resume` in
a new session. See `THESIS_EXPERIMENT_PLAN.md` Section 2b for the full workflow,
including the option to sync via `hf_sync.py watch` instead.

## Jupyter

From a notebook in this directory:

```python
%run thesis_recursive_16_pretrain_v2.py smoke-test
```

or:

```python
from thesis_recursive_16_pretrain_v2 import main
main(["train", "--arch", "recursive", "--phase", "pretrain",
      "--tokenizer", "modern_reasoning_tokenizer.json", "--steps", "50000"])
```

There is no top-level training or I/O on import, so cells can import helpers
safely. In Colab, install the packages in a cell first; do not put `!pip` or
`!gdown` in the `.py` module.

## Scientific cautions

* **Compute matching.** Parameter-matched: compare recursive (8 unique blocks,
  128 applications) with vanilla (8 layers, 8 applications). Compute-matched:
  `compute_matched_vanilla()` uses 128 vanilla layers (more parameters). The
  original "matched" claim was false.
* **ACT.** Optional `use_act=True` implements per-token halting weights and a
  ponder cost equal to expected halting depth `sum_t (t+1) * w_t`, but all
  outer steps still execute; it does not by itself save inference FLOPs. The
  old code created a halting head, overwrote it, and never used it (and its
  ponder term summed raw halt probabilities rather than depth).
* **Perplexity.** Report final-step CE (`val_loss`) for PPL. Diagnostics and
  validation always use unsmoothed NLL; label smoothing and z-loss affect only
  the training objective. The average-depth CE (`val_deep_cce`) is a training
  objective, not a single distribution's perplexity.
* **Decontamination.** Training/SFT documents sharing a 13-word n-gram with
  GSM8K test, COPA validation, BoolQ validation, or RuleTaker test are removed
  by default before packing. This is a methodological requirement for final
  benchmark numbers; verify the logged removal counts and report the n-gram
  size and source list. If you change the evaluation benchmark suite, update
  `data.decontaminate_benchmarks` accordingly.
* **Rejection sampling.** Mining samples from the **GSM8K train split**, keeps
  trajectories whose boxed answer matches, then applies ordinary SFT. It is
  RFT/STaR/expert iteration, not RL. Using the test split here would leak every
  evaluation question into fine-tuning.
* **Benchmarks.** COPA uses SuperGLUE validation; BoolQ uses validation; GSM8K
  and RuleTaker use test; WikiText-103 uses test. SmolTalk is a held-out
  instruction-LM loss, not an accuracy benchmark. Do not report Magicoder
  test rows; they are in the pretraining mixture.
* **Statistics.** Accuracies include Wilson 95% intervals, invalid-output
  rates, and coverage totals. `mcnemar_test` compares paired prediction JSONL
  files: it uses an exact two-sided binomial test for fewer than 25 discordant
  pairs and a continuity-corrected chi-square (with the correction floored at
  zero) otherwise. Numeric parsing rejects non-finite values and absurd
  exponents. COPA extraction requires an explicit option label or an
  option-only line, not any bare 0/1 inside reasoning.
* **Secrets.** The original file contains a Hugging Face token and a W&B key.
  Revoke/rotate both; this file reads credentials only from the environment.
