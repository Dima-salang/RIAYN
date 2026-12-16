# Looped-Depth Language Models — v2

Main artifact: `thesis_recursive_16_pretrain_v2.py` (single file, no required
network access for the invariant and smoke tests). The original
`thesis_recursive_16_pretrain.py` is kept only as a reference; it contains live
credentials. Revoke/rotate those credentials and do not distribute that file.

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

`y_0 = z_0 = 0`; no hidden state is carried across minibatches. The default
`n_layer=8, max_y_steps=4, max_z_steps=3` therefore performs **128** block
applications per token, not 16. It has roughly 30.9M parameters at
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
and answer/statistics utilities. `smoke-test` trains and evaluates both
pretraining and SFT on synthetic data, writes a resumable checkpoint, and
reloads it with `weights_only=True`.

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

On Windows, DataLoader workers use `spawn`, and streaming Hugging Face
iterators cannot be pickled. The loader detects this and falls back to
`num_workers=0` with a warning; use Linux/macOS for multi-worker streaming.

The old TinyCodes/TinyTextbooks links no longer resolve publicly. The
pretraining mixture uses public `codeparrot-clean` and `finemath-3plus`
instead. All source names are in `PRETRAIN_SPECS` and `SFT_SPECS`; edit those
lists to change the mixture. Weights are validated to sum to 1.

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

Multi-GPU:

```bash
torchrun --standalone --nproc_per_node=4 \
  thesis_recursive_16_pretrain_v2.py train \
  --arch recursive --phase pretrain \
  --tokenizer modern_reasoning_tokenizer.json
```

## Config files

`--config path.yaml` loads a full `ExperimentConfig`. Example:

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
blocks. `--resume` restores weights, optimizer, scheduler, scaler, and RNG. A
streaming corpus has no cheap seek, so data order after resume is deterministic
only for a short replay prefix; long runs restart the stream (the code says so
in the log).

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
  ponder cost, but all outer steps still execute; it does not by itself save
  inference FLOPs. The old code created a halting head, overwrote it, and never
  used it.
* **Perplexity.** Report final-step CE (`val_loss`) for PPL. The average-depth
  CE (`val_deep_cce`) is a training objective, not a single distribution's
  perplexity.
* **Rejection sampling.** Mining samples from the **GSM8K train split**, keeps
  trajectories whose boxed answer matches, then applies ordinary SFT. It is
  RFT/STaR/expert iteration, not RL. Using the test split here would leak every
  evaluation question into fine-tuning.
* **Benchmarks.** COPA uses SuperGLUE validation; BoolQ uses validation; GSM8K
  and RuleTaker use test; WikiText-103 uses test. SmolTalk is a held-out
  instruction-LM loss, not an accuracy benchmark. Do not report Magicoder
  test rows; they are in the pretraining mixture.
* **Statistics.** Accuracies include Wilson 95% intervals and invalid-output
  rates. `mcnemar_test` compares paired prediction JSONL files.
* **Secrets.** The original file contains a Hugging Face token and a W&B key.
  Revoke/rotate both; this file reads credentials only from the environment.
