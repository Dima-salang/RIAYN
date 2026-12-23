# Looped-Depth Language Models — v2

Main artifact: `thesis_recursive_16_pretrain_v2.py` (single file, no required
network access for the invariant and smoke tests).

## Git and GitHub workflow

GitHub holds code, configs, docs, and optionally the tokenizer JSON; it does
not hold checkpoints or run outputs. `.gitignore` already excludes `runs/`,
`thesis_runs/`, `*.pt`, `*.pt.tmp`, `step_*.pt`, `.env`, `.cache/`,
`__pycache__/`, notebook checkpoints, and the credential-bearing reference file
`thesis_recursive_16_pretrain.py`.


### What belongs in Git

| Item | GitHub? | Where to keep it |
|---|---|---|
| Script, `configs/`, docs, `.gitignore` | Yes | GitHub; clone each session |
| `modern_reasoning_tokenizer.json` + `.meta.json` | Yes, if small | Commit for reproducibility (verify no secrets) |
| `runs/`, `best.pt`, `last.pt`, `step_*.pt` | **No** | Drive, Kaggle output, or Hugging Face Hub |
| Logs / prediction JSONL / final tables | Prefer no | Drive or Kaggle output; archive final results separately |

Checkpoint files contain model weights and Adam optimizer state, so they are
roughly 190 MB each for 15.7M-parameter models and about 610 MB each for
50.7M models. That exceeds GitHub's 100 MB per-file limit, bloats git history,
and is not a resumable writable store. Use Hugging Face Hub or Drive/Kaggle
output instead.

### Day-to-day git operation

```bash
git status
git add <changed files>
git commit -m "describe the change"
git push
```

In a Colab/Kaggle session, `git pull` updates an existing clone. If you edit
code in a session and want it next time, commit and push from the notebook
(using a token), or make changes locally and push; otherwise the clone is fresh
each session.

### Cloning in Colab/Kaggle

Public repository:

Colab:

```python
!git clone --depth 1 https://github.com/<USER>/<REPO>.git /content/Thesis
%cd /content/Thesis
```

Kaggle (enable **Internet** in Notebook settings):

```python
!git clone --depth 1 https://github.com/<USER>/<REPO>.git /kaggle/working/Thesis
%cd /kaggle/working/Thesis
```

**Private repository.** Store a fine-grained, read-only GitHub token
(Contents: Read) in Colab Secrets (key icon in the left sidebar) or Kaggle
Secrets (Add-ons → Secrets) under the name `GITHUB_TOKEN`. Never paste a token
into a notebook cell or commit it.

Colab:

```python
from google.colab import userdata
import os, subprocess

token = userdata.get("GITHUB_TOKEN")
subprocess.run([
    "git", "clone", "--depth", "1",
    f"https://x-access-token:{token}@github.com/<USER>/<REPO>.git",
    "/content/Thesis",
], check=True, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
%cd /content/Thesis
```

Kaggle:

```python
from kaggle_secrets import UserSecretsClient
import os, subprocess

token = UserSecretsClient().get_secret("GITHUB_TOKEN")
subprocess.run([
    "git", "clone", "--depth", "1",
    f"https://x-access-token:{token}@github.com/<USER>/<REPO>.git",
    "/kaggle/working/Thesis",
], check=True, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
%cd /kaggle/working/Thesis
```

The token is embedded in the clone URL in this simple form and stored in the
ephemeral runtime's `.git/config`; that runtime is discarded and `.git/` is
never committed. Do not print the URL or copy `.git/` from that session. For a
stricter setup, use an askpass helper or `git -c http.extraheader=...` so the
token is not written into `.git/config`.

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

## Install

CPU:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install "pydantic>=2" numpy pyyaml tqdm
```

CUDA: install the matching `torch` wheel from pytorch.org, then the extra
packages. Full package set for real datasets, tokenizer training, W&B logging,
and Hugging Face Hub storage:

```bash
python -m pip install "pydantic>=2" numpy pyyaml tqdm datasets transformers tokenizers wandb huggingface_hub
```

In Colab or Kaggle (cells starting with `!`):

```bash
!pip -q install "pydantic>=2" numpy pyyaml tqdm datasets transformers tokenizers wandb huggingface_hub
!nvidia-smi
```

Set credentials only through the environment or notebook Secrets (never in
source or YAML):

```bash
# Local shell (PowerShell)
$env:HF_TOKEN = "..."
$env:WANDB_API_KEY = "..."
```

```python
# Colab Secrets: create HF_TOKEN, WANDB_API_KEY (and GITHUB_TOKEN for private git)
from google.colab import userdata
import os
for name in ("HF_TOKEN", "WANDB_API_KEY"):
    try:
        value = userdata.get(name)
    except Exception:
        value = None
    if value:
        os.environ[name] = value
```

```python
# Kaggle Secrets: Add-ons -> Secrets
from kaggle_secrets import UserSecretsClient
import os
secrets = UserSecretsClient()
for name in ("HF_TOKEN", "WANDB_API_KEY"):
    try:
        value = secrets.get_secret(name)
    except Exception:
        value = None
    if value:
        os.environ[name] = value
```

## Session setup (Colab or Kaggle)

### Colab

Mount Google Drive if you want persistent `RUNS` storage (optional when
checkpoints are synced to Hugging Face Hub), then clone the repo and enter it
with the [Git commands above](#git-and-github-workflow):

```python
from google.colab import drive
drive.mount("/content/drive")
%cd /content/Thesis
```

### Kaggle

Clone the repo into `/kaggle/working/Thesis` as shown above, or attach the code
as a Kaggle Dataset and copy it to writable storage:

```bash
!mkdir -p /kaggle/working/Thesis
!cp -a /kaggle/input/thesis-code/. /kaggle/working/Thesis/
%cd /kaggle/working/Thesis
```

Kaggle `/kaggle/working` is per-session. To persist a run across sessions, save
a notebook version/output containing `/kaggle/working/thesis_runs`. In the next
session, attach that previous output as an input dataset and copy it back
before `--resume` (or restore with `hf_sync.py pull` from Hugging Face Hub):

```bash
!mkdir -p /kaggle/working/thesis_runs
!cp -a /kaggle/input/<previous-output-dataset>/thesis_runs/. /kaggle/working/thesis_runs/
```

### Paths once per session

```python
import os
RUNS = "/content/thesis_runs"                  # Colab local disk (no Drive needed)
# RUNS = "/content/drive/MyDrive/thesis_runs"  # Colab with Drive
# RUNS = "/kaggle/working/thesis_runs"         # Kaggle
HF_REPO = "<HF_USER>/thesis-runs"
TOKENIZER = RUNS + "/modern_reasoning_tokenizer.json"
os.makedirs(RUNS, exist_ok=True)
os.environ["RUNS"] = RUNS
os.environ["TOKENIZER"] = TOKENIZER
os.environ["HF_REPO"] = HF_REPO
```

For `%%bash` cells, export the same variables inside the cell:

```bash
export RUNS="/content/thesis_runs"
export TOKENIZER="$RUNS/modern_reasoning_tokenizer.json"
export HF_REPO="<HF_USER>/thesis-runs"
```

For training, use `precision: fp16` on T4/P100 and `bf16` on A100/L4; CPU
fallback is `fp32`. Always pass the same tokenizer path to train/eval. Colab
and Kaggle need Internet enabled for real dataset streaming, benchmark
decontamination downloads at startup, and Hub sync; the offline self-test and
smoke-test do not.

## Verify without network

```bash
python thesis_recursive_16_pretrain_v2.py self-test
python thesis_recursive_16_pretrain_v2.py smoke-test
```

`self-test` checks RoPE norm preservation, causal invariance, KV-cache
equivalence, loss masking, left padding, gradient flow, generation, chat masks,
recursive RMS stability, pure-NLL diagnostics, content-hash holdout /
decontamination helpers, evaluation coverage accounting, answer/statistics
utilities, and `metrics.jsonl`/W&B/HF logging. `smoke-test` trains and evaluates
both pretraining and SFT on synthetic data, writes and resumes `metrics.jsonl`
and a resumable checkpoint, and reloads it with `weights_only=True`. Both tests
are offline; smoke-test disables benchmark decontamination.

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
#   resume a crashed run: add --wandb-run-id RUN_ID --wandb-resume [allow|must]
```

Explicit CLI flags override YAML values. YAML keys are the long flag names
with `-` replaced by `_`, and negated flags use positive names
(`split_digits`, `decontaminate`). The full flag table and W&B details are in
`THESIS_EXPERIMENT_PLAN.md` Section 3.

On Windows, DataLoader workers use `spawn`, and streaming Hugging Face
iterators cannot be pickled. The loader detects this and falls back to
`num_workers=0` with a warning; use Linux/macOS for multi-worker streaming.

On Linux/macOS, each training worker receives a disjoint shard. Hugging Face
streaming datasets are iterated through `IterableDataset.iter`, which bypasses
HF's own automatic worker re-sharding (iterating the dataset directly would
shard it a second time inside each worker). When a source has fewer file shards
than requested workers, `_shard` falls back to deterministic row-level
round-robin so every worker still gets a balanced, disjoint share. Validation
batches are built once in-process (`val_workers=0`) with a small shuffle buffer
so the one-time holdout scan is not duplicated across forked workers.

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

Config-driven training is the recommended operating form; explicit CLI flags
override values from the YAML config. Choose the config appropriate for your
run from `configs/` (see `THESIS_EXPERIMENT_PLAN.md` for the experiment plan):

```bash
python thesis_recursive_16_pretrain_v2.py train \
  --config configs/<config>.yaml \
  --tokenizer "$TOKENIZER" \
  --output-dir "$RUNS"
```

The direct-flag forms below are also supported. Pretrain:

```bash
python thesis_recursive_16_pretrain_v2.py train \
  --arch recursive --phase pretrain \
  --tokenizer modern_reasoning_tokenizer.json \
  --steps 50000 --batch-size 8 --grad-accum 8 \
  --output-dir runs --run-name recursive-16-pretrain
```

Every YAML setting can also be passed as a CLI flag, including `num_workers`.
Flags mirror the config path: `data.shuffle_buffer` → `--data-shuffle-buffer`,
`model.d_model` → `--model-d-model`, `train.warmup_ratio` →
`--train-warmup-ratio`, and top-level `eval_temperature` → `--eval-temperature`.
Unambiguous short aliases are also available (`--shuffle-buffer`, `--d-model`,
`--warmup-ratio`, `--num-workers`, ...). Booleans use a positive/negative pair,
e.g. `--data-decontaminate` / `--no-data-decontaminate` and `--tf32` /
`--no-tf32`. Run `python thesis_recursive_16_pretrain_v2.py --help` for the full
list. CLI flags override values loaded from `--config`.

For example, add `--num-workers 0` to disable DataLoader worker processes when
debugging a `killed by signal: Killed` worker error; validation always builds
its fixed batches in-process regardless of this setting. `--num-workers 0`
also clears `prefetch_factor` for the run so the config remains valid.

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
wandb_run_id: null
wandb_resume: false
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

### Muon optimizer (optional)

`train.optimizer` defaults to `adamw`; enable Muon with `--optimizer muon` or
`optimizer: muon` in YAML. Hidden 2D matrices use native
`torch.optim.Muon` (PyTorch >= 2.9), while embeddings, LM/halting heads, norms
and biases stay on AdamW. Muon shares `train.lr`, the LR schedule and
`train.weight_decay` with the AdamW groups.

Recommended starting hyperparameters (Moonlight / "Muon is Scalable"):

```yaml
train:
  optimizer: muon
  # Reuse the config's AdamW-tuned peak LR: 4e-4 for the main d=384 configs,
  # 3e-4 for the d=512 scale configs, and 2e-5 for the SFT placeholders.
  lr: 0.0004
  weight_decay: 0.1
  muon_momentum: 0.95
  muon_nesterov: true
  muon_ns_steps: 5
  muon_ns_coefficients: [3.4445, -4.775, 2.0315]
  muon_eps: 0.0000001
  muon_adjust_lr_fn: match_rms_adamw
```

With `match_rms_adamw`, Muon's update RMS is matched to AdamW's, so the
recommended LR is the same as the AdamW LR for that model/token budget. The
matching CLI flags are `--optimizer muon`, `--muon-momentum`,
`--muon-nesterov` / `--no-muon-nesterov`, `--muon-ns-steps`,
`--muon-ns-coefficients A B C`, `--muon-eps`, and `--muon-adjust-lr-fn`
(with `--train-...` aliases). `original` and `spectral_unclamped` use
different LR scaling and normally need a larger LR; because `train.lr` is
shared with the AdamW groups, only `match_rms_adamw` is calibrated for direct
LR reuse.

## Hugging Face Hub checkpoint storage

Use a private Hugging Face **Dataset** repo such as `<HF_USER>/thesis-runs` as
artifact storage. It mirrors `$RUNS/<run_name>/` (for example
`<run_name>/last.pt`, `<run_name>/best.pt`, `<run_name>/config.json`,
`<run_name>/metrics.jsonl`, `<run_name>/step_*.pt`). Code and configs stay in
GitHub; checkpoints stay out of Git.

### Setup

1. On huggingface.co create a token with **Write** access (or a fine-grained
   token that can write to your chosen repository). Add it as a Secret named
   `HF_TOKEN` in Colab Secrets (key icon in the left sidebar) or Kaggle Secrets
   (Add-ons → Secrets), or export it in your environment. Never paste it into a
   notebook cell or commit it.

   Colab:

   ```python
   from google.colab import userdata
   import os
   os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
   ```

   Kaggle:

   ```python
   from kaggle_secrets import UserSecretsClient
   import os
   os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
   ```

2. Install the helper dependency (included in the full `pip` line above):
   `!pip -q install -U huggingface_hub`
3. Create the private Dataset repository once (or create it in the Hub UI):

   ```bash
   !python hf_sync.py init --repo-id "$HF_REPO"
   ```

   `init` creates a **private** repo by default; pass `--public` only if you
   intentionally want it public.
4. Set `RUNS`, `TOKENIZER`, and `HF_REPO` once per session as shown in
   [Paths once per session](#paths-once-per-session).

**What `hf_sync.py` stores.** By default `hf_sync.py` syncs `last.pt`,
`best.pt`, `metrics.jsonl`, and `config.json`, which is everything `--resume`,
SFT initialization, and post-hoc metric analysis need. Add `--pattern "step_*.pt"`
only if you also want the periodic step checkpoints from `hf_sync.py`; the Hub
keeps old ones unless you delete them, so syncing all `step_*.pt` can use many
GB over a full run. (The training script's built-in automatic upload below
uploads every step checkpoint at each `checkpoint_every` step.)

### Automatic upload from the training script (optional, off by default)

Enable it per run with CLI flags:

```bash
!python thesis_recursive_16_pretrain_v2.py train \
  --config configs/<config>.yaml \
  --tokenizer "$TOKENIZER" --output-dir "$RUNS" \
  --hf-upload --hf-repo "$HF_REPO"
```

or in YAML:

```yaml
train:
  hf_upload: true
  hf_repo_id: <HF_USER>/thesis-runs
```

- `--hf-upload` turns uploads on; `--no-hf-upload` turns them off even when a
  config enables them. Leaving both flags out uses the config value (default:
  off).
- On rank 0, after every local `Trainer.save` call the script uploads the files
  it just wrote to `<hf_repo_id>/<run_name>/`:
  - `last.pt` and `config.json` on every save;
  - `best.pt` when validation improves;
  - `metrics.jsonl` on every save, flushed first so the uploaded log includes
    the latest training/eval records and events;
  - `step_<step>.pt` at each `checkpoint_every` step.
- It uses `HF_TOKEN` from the environment (or a stored `hf auth login`). The
  Dataset repo must already exist; create it once with `hf_sync.py init`.
- Uploads are synchronous: the checkpoint step waits for the upload to finish.
  Import/auth/network failures are logged as warnings and training continues
  locally.
- Because every `step_*.pt` is uploaded, the Hub retains older step checkpoints
  even after local `keep_last_n` pruning; watch your Hub storage quota or
  delete old step files on the Hub if needed.

### Manual push, pull, and background watch

Upload a snapshot after or during a run:

```bash
!python hf_sync.py push \
  --repo-id "$HF_REPO" --runs-dir "$RUNS" --run <run_name>
```

Restore a run directory on a new session (`last.pt`, `best.pt`, `config.json`)
before `--resume`:

```bash
!python hf_sync.py pull \
  --repo-id "$HF_REPO" --runs-dir "$RUNS" --run <run_name>
```

`push` and `pull` accept multiple `--run` arguments; omit `--run` or pass
`--all` to sync all local runs (`push`/`watch`) or all runs found in the repo
(`pull`). Run `python hf_sync.py <subcommand> --help` for all options.

If you started a run without `--hf-upload`, launch `hf_sync.py watch`
alongside training. It scans every `--interval` seconds and uploads only when a
matching file's size/mtime changed:

```bash
!python hf_sync.py watch \
  --repo-id "$HF_REPO" --runs-dir "$RUNS" \
  --run <run_name> --interval 600
```

For a notebook that runs both processes and pushes a final snapshot:

```python
import os, subprocess

env = os.environ.copy()
train = subprocess.Popen([
    "python", "thesis_recursive_16_pretrain_v2.py", "train",
    "--config", "configs/<config>.yaml",
    "--tokenizer", os.environ["TOKENIZER"],
    "--output-dir", os.environ["RUNS"],
], env=env)
watch = subprocess.Popen([
    "python", "hf_sync.py", "watch",
    "--repo-id", os.environ["HF_REPO"],
    "--runs-dir", os.environ["RUNS"],
    "--run", "<run_name>",
    "--interval", "600",
], env=env)
try:
    rc = train.wait()
finally:
    watch.terminate()
    try:
        watch.wait(timeout=20)
    except subprocess.TimeoutExpired:
        watch.kill()
if rc == 0:
    subprocess.run([
        "python", "hf_sync.py", "push",
        "--repo-id", os.environ["HF_REPO"],
        "--runs-dir", os.environ["RUNS"],
        "--run", "<run_name>",
    ], check=True, env=env)
```

If the runtime is killed between uploads, the checkpoint on the Hub is the last
one uploaded. The checkpoint on local disk is written every `checkpoint_every`
steps, so with `--interval 600` you lose at most the work since the last
checkpoint written before the last successful upload.

### Tokenizer persistence

Either commit `modern_reasoning_tokenizer.json` and
`modern_reasoning_tokenizer.json.meta.json` to the code repo (recommended if
small), or store them at the root of the HF repo and download them on each new
session:

```python
from huggingface_hub import HfApi, hf_hub_download

# Upload once after training the tokenizer:
api = HfApi()
for name in ("modern_reasoning_tokenizer.json",
             "modern_reasoning_tokenizer.json.meta.json"):
    api.upload_file(path_or_fileobj=f"{RUNS}/{name}", path_in_repo=name,
                    repo_id=HF_REPO, repo_type="dataset")

# Download on a new session (if not committed to GitHub):
for name in ("modern_reasoning_tokenizer.json",
             "modern_reasoning_tokenizer.json.meta.json"):
    hf_hub_download(repo_id=HF_REPO, filename=name, repo_type="dataset",
                    local_dir=RUNS)
```

### Resume on a new Colab/Kaggle session

```python
# 1) Clone code from GitHub and cd into it (see Git section).
# 2) Re-create HF_TOKEN / WANDB_API_KEY secrets and RUNS / HF_REPO / TOKENIZER
#    as above (download the tokenizer if it lives on the Hub).
```

```bash
# 3) Restore the run directory (last.pt, best.pt, config.json) into $RUNS.
!python hf_sync.py pull \
  --repo-id "$HF_REPO" --runs-dir "$RUNS" --run <run_name>

# 4) Resume with exactly the same config, run_name, and global token batch.
#    Add --hf-upload --hf-repo "$HF_REPO" to keep uploading thereafter
#    (or set hf_upload/hf_repo_id in the config).
!python thesis_recursive_16_pretrain_v2.py train \
  --config configs/<config>.yaml \
  --tokenizer "$TOKENIZER" --output-dir "$RUNS" \
  --resume --hf-upload --hf-repo "$HF_REPO"
```

HF's large-file backend handles the ~190 MB / ~610 MB checkpoint files; the
limitation is upload bandwidth and free-tier storage, not git's 100 MB cap.

## Metrics logging

Every rank-0 training run appends durable records to
`<output_dir>/<run_name>/metrics.jsonl` (one JSON object per line, flushed after
each record and preserved across `--resume`). Records include `step`, `type`,
UTC `timestamp`, and scalar metrics for:

- training: total objective loss, CE, final-step CE/PPL, LR and scale, grad norm,
  tokens seen/supervised, per-depth step losses, recursive `y_rms`, ponder and
  expected depth, EMA update statistics, throughput/step timing, and
  accelerator/host memory;
- validation: raw and EMA aggregate metrics, per-depth losses/PPL and `y_rms`,
  ponder/expected depth, eval time and tokens/sec;
- lifecycle events: run start/end and full config, resume/init checkpoint,
  skipped steps, best-checkpoint selection, HF upload status, and generation
  failure/sample text.

W&B (`--wandb-mode online`) receives the same scalar metrics live plus the run
config; at finish it also attaches `metrics.jsonl` as a W&B artifact. Local JSONL
logging still works if W&B is disabled, not installed, or fails. Logging or
upload failures are warnings and never abort training.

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
(e.g. mounted Google Drive, a Kaggle output/dataset path, or a directory
restored with `hf_sync.py pull`), and pass `--resume` on each new session:

```bash
python thesis_recursive_16_pretrain_v2.py train \
  --config configs/<config>.yaml \
  --tokenizer "$TOKENIZER" \
  --output-dir "$RUNS" \
  --resume
```

The periodic `last.pt` checkpoint is the resume anchor; `best.pt` and
`step_*.pt` are for evaluation/archival. See
[Hugging Face Hub checkpoint storage](#hugging-face-hub-checkpoint-storage)
for optional automatic upload and cross-session restore.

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
