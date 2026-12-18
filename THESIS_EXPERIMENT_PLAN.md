# Thesis experiment plan: recursive-depth language model

Scope: **pretraining → supervised fine-tuning → evaluation**. The `mine` and
`--phase rl` commands remain in the code for future work but are **not** part of
this thesis. There is no policy-gradient RL in this plan.

All numbers below use a fixed global sequence-token batch of **32,768 tokens per
optimizer step**:

```
tokens/step = batch_size * grad_accum * seq_len * world_size
```

- 1 GPU: `batch_size=4, grad_accum=16, seq_len=512` → 32,768.
- 2 GPUs (`torchrun`): `--grad-accum 8` → also 32,768; do not double the batch.
- SFT: `batch_size=4, grad_accum=8, seq_len=512` → 16,384 tokens/step of padded
  chat sequences; only assistant tokens are supervised.

The configs in `configs/pilot_*.yaml`, `configs/main_*.yaml`, and
`configs/sft_*.yaml` implement the plan. `configs/recursive_16_pretrain.yaml` is
the older 50k-step example and is not the core thesis configuration.

## 1. Model sizes and token budgets

| Stage | Architecture | Parameters | Depth (block applications) | Steps | Tokens seen | Est. training FLOPs |
|---|---|---:|---:|---:|---:|---:|
| Pilot | recursive, d=256, 4 unique blocks | 7.34M | 16, 32, 64 | 1,600 | 52.4M | 1.1–16.4e15 |
| Pilot | parameter-matched vanilla / simplelooped | 7.34M | 4, 8, 64 | 1,600 | 52.4M | 2.3–16.4e15 |
| Main | **recursive R96**, d=384, 6 unique blocks | **15.73M** | **96** | 9,600 | **314.6M** | **2.97e17** |
| Main | **simplelooped S96**, same weights looped 16× | **15.73M** | **96** | 9,600 | **314.6M** | **2.97e17** |
| Main | parameter-matched vanilla V6 | 15.73M | 6 | 9,600 | 314.6M | 2.97e16 |
| Main | **compute-matched vanilla V15** | **50.68M** | **15** | 30,000 | **983.0M** | **2.99e17** |
| Optional scale check | recursive, d=512, 8 blocks | 30.94M | 128 | 4,800 | 157.3M | 3.48e17 |

Why this choice:

- 15.7M parameters at 314.6M tokens is **20 tokens per parameter**, the usual
  Chinchilla budget for a dense model.
- The recursive model performs 96 block applications per token (about 10× the
  FLOPs per token of a 6-layer vanilla model after accounting for embeddings and
  logits). At a ~3e17 FLOP budget, the approximate compute-optimal recursive
  scale is around 15–16M unique parameters / ~300M tokens. A 30.9M recursive
  model at the same compute sees only ~5 tokens/parameter; 157M tokens is under-trained.
- **R96 vs S96** is the primary clean comparison: same parameter count, same
  96 applications, same compute, same tokens; it isolates two-timescale
  recurrence (`y`/`z`) from naive repeated application of one stack.
- **R96 vs V15** is the compute-matched comparison against a larger dense
  transformer under a compute-optimal allocation. **R96 vs V6** shows the raw
  parameter-matched, equal-token result but gives recursive 10× more compute, so
  it is not an efficiency claim.
- The optional d=512 recursive model is a scaling diagnostic only, not the main
  model.

Rough wall-clock (effective 3–10 TFLOP/s, before data-pipeline overhead): one
main run is roughly 8–28 h on one T4-class GPU-equivalent and roughly half that
with two GPUs if the streaming loader keeps up. Checkpointing makes this
resumable across sessions. The d=256 pilot is roughly 1–2 h per run on one GPU.

## 2. Session setup (Colab or Kaggle)

**GitHub is suitable for code, configs, docs, and optionally the tokenizer
JSON; it is not suitable for checkpoints or run outputs.** See
[Section 2a](#2a-using-github-for-code-instead-of-drive-or-kaggle-datasets) for
the repository security warning and GitHub clone commands. Keep using Drive
(Colab), Kaggle notebook outputs, or [Hugging Face Hub](#2b-storing-checkpoints-on-hugging-face-hub)
for `runs/` and `*.pt`.

### Colab

```python
from google.colab import drive
drive.mount("/content/drive")
# Clone the repository from GitHub into ephemeral compute storage
# (see Section 2a), then keep RUNS on Drive:
%cd /content/Thesis
```

### Kaggle

Clone the repository from GitHub into writable storage (see Section 2a), or
attach it as a Kaggle Dataset and copy it to writable storage:

```bash
!mkdir -p /kaggle/working/Thesis
!cp -a /kaggle/input/thesis-code/. /kaggle/working/Thesis/
%cd /kaggle/working/Thesis
```

Kaggle `/kaggle/working` is per-session. Persist a run across sessions by
saving a notebook version/output that contains `/kaggle/working/thesis_runs`.
In the next session, attach that previous output as an input dataset and copy
it back before `--resume`:

```bash
!mkdir -p /kaggle/working/thesis_runs
!cp -a /kaggle/input/<previous-output-dataset>/thesis_runs/. /kaggle/working/thesis_runs/
```

### 2a. Using GitHub for code instead of Drive or Kaggle Datasets

**Public repository (simplest).**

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
Secrets (Add-ons → Secrets), under the name `GITHUB_TOKEN`. Never paste a token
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

Note: the token is embedded in the clone URL, so it is stored in the ephemeral
runtime's `.git/config` in this simple form. That runtime is discarded, and
`.git/` is never committed; do not copy or share it. For a stricter setup, use
an askpass helper or `git -c http.extraheader=...` so the token is not written
into `.git/config`.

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

If you edit code in a session and want it next time, commit and push from the
notebook (same token), or make changes locally and push; otherwise the clone is
fresh each session. (The single `f"https://...{token}..."` clone URL briefly
appears in the subprocess argument list; avoid printing it or storing it in
notebook output.)

**Security: do not push the current repository history as-is.** The original
`thesis_recursive_16_pretrain.py` is tracked in this repository's git history
and contains live credentials. Rotate/revoke those credentials first, then
publish a clean history. Either start a fresh git repository (after keeping the
reference file outside the repo) or rewrite history, for example:

```bash
# From the repository root, AFTER rotating the exposed credentials.
# Fresh history is simplest if this local repository has no remote history
# you need to preserve:
rm -rf .git
git init -b main
git add .
git commit -m "Thesis code and experiment configs"
git remote add origin https://github.com/<USER>/<REPO>.git
git push -u origin main
```

Deleting the file in a new commit is **not** enough: the old commit still
contains the credentials. Confirm with `git ls-files` that
`thesis_recursive_16_pretrain.py`, `*.pt`, and `runs/` are not tracked before
pushing; `.gitignore` is provided to keep checkpoints and the reference file
out of future commits.

**What belongs where:**

| Item | GitHub? | Where to keep it |
|---|---|---|
| Script, configs, docs, `.gitignore` | Yes | GitHub; clone each session |
| `modern_reasoning_tokenizer.json` + `.meta.json` | Yes, if small | Commit for reproducibility (verify no secrets) |
| `runs/`, `best.pt`, `last.pt`, `step_*.pt` | **No** | Drive, Kaggle output, or Hugging Face Hub |
| Logs / prediction JSONL / final tables | Prefer no | Drive or Kaggle output; archive final results separately |

Checkpoint files contain both model weights and Adam optimizer state, so they
are roughly **190 MB each for the 15.7M-parameter models** and about **610 MB
each for the 50.7M compute-matched vanilla model** (plus `last.pt`, `best.pt`,
and up to three `step_*.pt`). That exceeds GitHub's 100 MB per-file limit for
the larger models, bloats git history, and is not a resumable writable store.
Kaggle: `/kaggle/working/thesis_runs` saved as notebook output / dataset is
enough; no Drive required. Colab without Drive: mount Drive for `RUNS`, use
Hugging Face Hub/GCS for checkpoint backup/resume, or run the long training on
Kaggle.

### 2b. Storing checkpoints on Hugging Face Hub

The repository has a small sync helper, `hf_sync.py`, for this workflow.

**What it stores.** A private Hugging Face **Dataset** repo such as
`<HF_USER>/thesis-runs` mirrors `$RUNS/<run_name>/` (for example
`main_recursive/last.pt`, `main_recursive/best.pt`,
`main_recursive/config.json`). By default `hf_sync.py` syncs `last.pt`,
`best.pt`, and `config.json`, which is everything `--resume` and SFT
initialization need. Add `--pattern "step_*.pt"` only if you also want the
periodic step checkpoints from `hf_sync.py`; the Hub keeps old ones unless you
delete them, so syncing all `step_*.pt` can use many GB over a full run. (The
training script's built-in `--hf-upload` option described below uploads every
step checkpoint at each `checkpoint_every` step.)

**One-time token setup.**

1. On huggingface.co create a token with **Write** access (or a fine-grained
   token that can write to your chosen repository).
2. Add it as a Secret named `HF_TOKEN` in **Colab Secrets** (key icon in the
   left sidebar) or **Kaggle Secrets** (Add-ons → Secrets). Never paste it into
   a cell or commit it.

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

Then set paths. Using local disk on Colab (no Drive needed) is fine when
checkpoints are synced to the Hub; on Kaggle use `/kaggle/working/thesis_runs`:

```python
import os
HF_REPO = "<HF_USER>/thesis-runs"
RUNS = "/content/thesis_runs"                  # Colab local disk
# RUNS = "/kaggle/working/thesis_runs"         # Kaggle
TOKENIZER = RUNS + "/modern_reasoning_tokenizer.json"
os.makedirs(RUNS, exist_ok=True)
os.environ["HF_REPO"] = HF_REPO
os.environ["RUNS"] = RUNS
os.environ["TOKENIZER"] = TOKENIZER
```

```bash
!pip -q install -U huggingface_hub
!python hf_sync.py init --repo-id "$HF_REPO"    # private dataset repo (once)
```

**Automatic upload per checkpoint from the training script (optional, off by
default).** The training script can upload checkpoints itself without a
separate watcher. Enable it either in YAML:

```yaml
train:
  hf_upload: true
  hf_repo_id: <HF_USER>/thesis-runs
```

or with command flags:

```bash
!python thesis_recursive_16_pretrain_v2.py train \
  --config configs/main_recursive.yaml \
  --tokenizer "$TOKENIZER" --output-dir "$RUNS" \
  --hf-upload --hf-repo "$HF_REPO"
```

- `--hf-upload` turns uploads on; `--no-hf-upload` turns them off even when a
  config sets `hf_upload: true`. Leaving both flags out uses the config value
  (default: off).
- On rank 0, every local `Trainer.save` call then uploads the files it just
  wrote to `<hf_repo_id>/<run_name>/` in the dataset repo:
  - `last.pt` and `config.json` on every save;
  - `best.pt` when validation improves;
  - `step_<step>.pt` at each `checkpoint_every` step.
- It uses `HF_TOKEN` from the environment (or a stored `hf auth login`). Create
  the dataset repo once first with `hf_sync.py init` or in the Hub UI.
- Uploads are synchronous: the checkpoint step waits for the upload to finish.
  Import/auth/network failures are logged as warnings and training continues
  locally. Because every `step_*.pt` is uploaded, the Hub retains older step
  checkpoints even after local `keep_last_n` pruning; watch your Hub storage
  quota or delete old step files on the Hub if needed.
- The layout matches `hf_sync.py`, so `hf_sync.py pull` still restores
  `last.pt`/`best.pt`/`config.json` for `--resume` on a new session.

**Tokenizer persistence.** Either commit `modern_reasoning_tokenizer.json` and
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

**Upload after a run (manual snapshot with `hf_sync.py`):**

```bash
!python hf_sync.py push \
  --repo-id "$HF_REPO" --runs-dir "$RUNS" --run main_recursive
```

**Alternative: back up during a long run with `watch`.** The built-in
`--hf-upload` flag above already uploads after each checkpoint save. If you
started a run without it, you can instead run `hf_sync.py watch`, which scans
every `--interval` seconds and uploads only when a matching file's size/mtime
changed. Launch it alongside the training process, using the same environment:

```python
import os, subprocess

env = os.environ.copy()
train = subprocess.Popen([
    "python", "thesis_recursive_16_pretrain_v2.py", "train",
    "--config", "configs/main_recursive.yaml",
    "--tokenizer", os.environ["TOKENIZER"],
    "--output-dir", os.environ["RUNS"],
], env=env)
watch = subprocess.Popen([
    "python", "hf_sync.py", "watch",
    "--repo-id", os.environ["HF_REPO"],
    "--runs-dir", os.environ["RUNS"],
    "--run", "main_recursive",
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
        "--run", "main_recursive",
    ], check=True, env=env)
```

If the runtime is killed between uploads, the checkpoint on the Hub is the last
one uploaded. The checkpoint saved on local disk is written every
`checkpoint_every` steps, so with `--interval 600` you lose at most the work
since the last checkpoint written before the last successful upload.

**Resume on a new Colab/Kaggle session.**

```python
# 1) Clone code from GitHub and cd into it.
# 2) Re-create the HF_TOKEN secret env var and RUNS / HF_REPO / TOKENIZER
#    as above (and download the tokenizer if it lives on the Hub).
```

```bash
# 3) Restore the run directory (last.pt, best.pt, config.json) into $RUNS.
!python hf_sync.py pull \
  --repo-id "$HF_REPO" --runs-dir "$RUNS" --run main_recursive

# 4) Resume with exactly the same config, run_name, and global token batch.
#    Add --hf-upload --hf-repo "$HF_REPO" to keep uploading thereafter
#    (or set hf_upload/hf_repo_id in the config).
!python thesis_recursive_16_pretrain_v2.py train \
  --config configs/main_recursive.yaml \
  --tokenizer "$TOKENIZER" --output-dir "$RUNS" \
  --resume --hf-upload --hf-repo "$HF_REPO"
```

Omit `--run main_recursive` (or pass `--all` to `push`/`watch`) to sync all runs
with matching files. Run `python hf_sync.py <subcommand> --help` for options.
HF's large-file backend handles the ~190 MB / ~610 MB checkpoint files; the
limitation is upload bandwidth and free-tier storage, not git's 100 MB cap.

### Packages and sanity checks

```bash
!pip -q install "pydantic>=2" numpy pyyaml tqdm datasets transformers tokenizers wandb huggingface_hub
!nvidia-smi
!python thesis_recursive_16_pretrain_v2.py self-test
!python thesis_recursive_16_pretrain_v2.py smoke-test
```

Both tests are offline. The smoke test auto-disables benchmark decontamination.

Set paths once in the notebook (change `RUNS` to the Kaggle path if needed;
Kaggle users can set `RUNS = "/kaggle/working/thesis_runs"`):

```python
import os
RUNS = "/content/drive/MyDrive/thesis_runs"   # Kaggle: "/kaggle/working/thesis_runs"
TOKENIZER = RUNS + "/modern_reasoning_tokenizer.json"
os.makedirs(RUNS, exist_ok=True)
os.environ["RUNS"] = RUNS
os.environ["TOKENIZER"] = TOKENIZER
```

For `%%bash` cells below, export the same two variables inside the cell:

```bash
export RUNS="/content/drive/MyDrive/thesis_runs"
export TOKENIZER="$RUNS/modern_reasoning_tokenizer.json"
```

On a T4/P100 leave `precision: fp16` (the configs already set this). On A100/L4,
add `--precision bf16` to every training command. Always pass the same tokenizer
path to train/eval; every command below does so explicitly.

## 3. Tokenizer (`train_tokenizer.py`)

`--thesis-module` is the path to the **main thesis Python file**
(`thesis_recursive_16_pretrain_v2.py`). The tokenizer trainer imports that file
to use its exact pretraining/SFT source weights, content-hash holdout,
13-gram benchmark decontamination, chat template, and `THINK_START`/`THINK_END`
strings. It does not use the old `thesis_recursive_16_pretrain.py` reference file
(which contains live credentials and must not be distributed).

Train once (needs network and `datasets`; it downloads benchmark splits for
decontamination by default). The recommended form uses the shipped YAML config
(`configs/tokenizer.yaml`) and overrides only the output path:

```bash
!python train_tokenizer.py train \
  --config configs/tokenizer.yaml \
  --out "$TOKENIZER"
```

Explicit CLI flags override values loaded from the YAML file. The equivalent
all-CLI form is:

```bash
!python train_tokenizer.py train \
  --thesis-module thesis_recursive_16_pretrain_v2.py \
  --out "$TOKENIZER" \
  --vocab-size 16384 \
  --max-chars 200000000 \
  --chat-fraction 0.10 \
  --seed 1026
```

**YAML config schema.** Keys are the long CLI flag names with `-` replaced by
`_`, except the negated flags use positive names (`split_digits: true`
corresponds to omitting `--no-split-digits`; `decontaminate: true` corresponds
to omitting `--no-decontaminate`). Unknown keys, wrong types, and
`wandb_token` are rejected. Do not commit API tokens; use `WANDB_API_KEY` or
pass `--wandb-token` on the CLI. `configs/tokenizer.yaml` contains all fields
with comments.

| Train flag | YAML key | Default | Meaning |
|---|---|---|---|
| `--config PATH` | — | none | Optional YAML config; explicit CLI flags override it |
| `--out PATH` | `out` | `modern_reasoning_tokenizer.json` | Output tokenizer (and `<out>.meta.json`) |
| `--vocab-size N` | `vocab_size` | `16384` | Total vocabulary size (multiple of 64) |
| `--thesis-module PATH` | `thesis_module` | none | Thesis `.py` supplying mixture, holdout, decontamination, chat template, think markers |
| `--corpus PATH ...` | `corpus` | none (thesis mixture) | Local files/dirs instead of the thesis mixture |
| `--glob PATTERN` | `glob` | `*` | File pattern inside `--corpus` directories |
| `--max-chars N` | `max_chars` | `200000000` | Corpus characters to consume |
| `--max-doc-chars N` | `max_doc_chars` | `20000` | Truncate each document to this many characters |
| `--chat-fraction F` | `chat_fraction` | `0.10` | Share of rendered SFT chat transcripts in the mixture |
| `--min-frequency N` | `min_frequency` | `2` | Minimum BPE merge frequency |
| `--reserved N` | `reserved` | `0` | Extra reserved special tokens |
| `--no-split-digits` | `split_digits` | `true` | Split digits individually; YAML `false` disables |
| `--nfc` | `nfc` | `false` | NFC normalization (makes decode lossy for non-NFC text) |
| `--no-decontaminate` | `decontaminate` | `true` | 13-gram benchmark decontamination; YAML `false` disables (debug only) |
| `--eval-every N` | `eval_every` | `50` | Hold out every Nth document for held-out metrics |
| `--eval-cap-chars N` | `eval_cap_chars` | `5000000` | Maximum held-out characters |
| `--dims D ...` | `dims` | `384 512 768` | `d_model` values for the embedding-parameter table |
| `--seed N` | `seed` | `1026` | Sampling seed |
| `--wandb` | `wandb` | `false` | Enable W&B logging (standard logging always runs) |
| `--wandb-project NAME` | `wandb_project` | `looped-lm-tokenizer` | W&B project |
| `--wandb-run-name NAME` | `wandb_run_name` | auto-generated | W&B run name (e.g. `tokenizer-16k`) |
| `--wandb-token KEY` | rejected in YAML | `WANDB_API_KEY` / stored login | W&B API key; prefer env/secret, CLI can leak |
| `--wandb-entity NAME` | `wandb_entity` | none | W&B entity/team |
| `--wandb-tags T ...` | `wandb_tags` | none | W&B tags |
| `--wandb-mode MODE` | `wandb_mode` | `online` | `online`, `offline`, or `disabled` |
| `--wandb-run-id ID` | `wandb_run_id` | auto-generated | Fixed W&B run ID to reuse across restarts |
| `--wandb-resume [MODE]` | `wandb_resume` | `false` / null | Resume with `wandb_run_id`: `allow` (default when no value), `must`, `never`, `auto`; YAML also accepts `true` (= `allow`) |

Optional W&B logging (standard logging still runs) covers corpus progress at
the 30-second cadence, per-source chars/docs, held-out bytes/token,
tokens/word and vocab-used metrics, verification status, training duration,
and tokenizer hash. In Colab/Kaggle set `os.environ["WANDB_API_KEY"]` from a
Secret before launching. Missing `wandb` or login/network failures are warnings
and never abort tokenizer training. See `configs/tokenizer.yaml` for the
commented YAML example.

Inspect and verify any tokenizer:

```bash
!python train_tokenizer.py inspect \
  --tokenizer "$TOKENIZER" \
  --thesis-module thesis_recursive_16_pretrain_v2.py
```

Inspect flags: `--tokenizer PATH` (required), `--thesis-module PATH`,
`--sample-text PATH ...`, and `--dims D ...` (default `384 512 768`).

`--no-decontaminate` exists only for debugging/custom prototypes; do not use it
for the thesis tokenizer. Keep the generated `.meta.json` next to the
tokenizer. If network access is unavailable at training time, start the run in
a session with internet enabled (Colab/Kaggle both support it) and keep the
`decontaminate: true` setting; do not silently disable it for final numbers.

## 4. Stage 0: 100-step debug run

Before launching all variants, check one short run for logs, speed, memory, and
non-finite windows:

```bash
!python thesis_recursive_16_pretrain_v2.py train \
  --config configs/pilot_r64.yaml \
  --tokenizer "$TOKENIZER" \
  --output-dir "$RUNS" \
  --run-name debug_pilot_r64 \
  --steps 100
```

This produces ~3.3M tokens. If it OOMs, see the OOM note in Stage 5.

## 5. Stage 1: pilot experiments (50M tokens each)

Purpose: choose depth allocation, looping baseline, and learning rate before
spending main compute. All pilot configs use 1,600 steps × 32,768 tokens/step =
52.4M tokens, validation every 100 steps (~3.3M tokens), and checkpoints every
200 steps.

Run the architecture grid:

```bash
%%bash
set -euo pipefail
export RUNS="/content/drive/MyDrive/thesis_runs"
export TOKENIZER="$RUNS/modern_reasoning_tokenizer.json"
for cfg in pilot_r16 pilot_r32 pilot_r64 pilot_r64_alt pilot_s8 pilot_s64 pilot_v4; do
  python thesis_recursive_16_pretrain_v2.py train \
    --config "configs/${cfg}.yaml" \
    --tokenizer "$TOKENIZER" \
    --output-dir "$RUNS"
done
```

- `pilot_r16`: recursive, 16 applications (T=2, z=1).
- `pilot_r32`: recursive, 32 applications (T=4, z=1).
- `pilot_r64`: recursive, 64 applications (T=4, z=3).
- `pilot_r64_alt`: recursive, 64 applications with alternate allocation (T=8, z=1).
- `pilot_s8` / `pilot_s64`: simplelooped, 8 / 64 applications.
- `pilot_v4`: parameter-matched vanilla, 4 applications.

Then run the LR sweep around the canonical R64:

```bash
%%bash
set -euo pipefail
export RUNS="/content/drive/MyDrive/thesis_runs"
export TOKENIZER="$RUNS/modern_reasoning_tokenizer.json"
for cfg in pilot_r64_lr2e-4 pilot_r64_lr8e-4; do
  python thesis_recursive_16_pretrain_v2.py train \
    --config "configs/${cfg}.yaml" \
    --tokenizer "$TOKENIZER" \
    --output-dir "$RUNS"
done
```

Compare validation loss at 25M (step 800) and 50M (step 1600) tokens, plus
gradient norms, `y_rms`, and speed. Choose the recursive depth allocation and LR
with the best validation loss per unit compute. If the winner is not the default
4e-4, edit `lr` in `configs/main_recursive.yaml` (and in `main_simplelooped.yaml`
if the matched baseline should share it) before Stage 2; otherwise keep 4e-4.

To estimate seed noise for the winning pilot configuration (recommended; use
distinct run names):

```bash
!python thesis_recursive_16_pretrain_v2.py train \
  --config configs/pilot_r64.yaml \
  --tokenizer "$TOKENIZER" --output-dir "$RUNS" \
  --seed 2026 --run-name pilot_r64_seed2026
!python thesis_recursive_16_pretrain_v2.py train \
  --config configs/pilot_r64.yaml \
  --tokenizer "$TOKENIZER" --output-dir "$RUNS" \
  --seed 3026 --run-name pilot_r64_seed3026
```

Repeat the same two seed commands for the strongest matched baseline if budget
allows.

## 6. Stage 2: main training

Core runs (seed 1026):

```bash
%%bash
set -euo pipefail
export RUNS="/content/drive/MyDrive/thesis_runs"
export TOKENIZER="$RUNS/modern_reasoning_tokenizer.json"
for cfg in main_recursive main_simplelooped main_vanilla main_vanilla_compute; do
  python thesis_recursive_16_pretrain_v2.py train \
    --config "configs/${cfg}.yaml" \
    --tokenizer "$TOKENIZER" \
    --output-dir "$RUNS"
done
```

Config summary:

| Config | Run name | Role |
|---|---|---|
| `configs/main_recursive.yaml` | `main_recursive` | Primary: recursive R96, 15.73M, 314.6M tokens |
| `configs/main_simplelooped.yaml` | `main_simplelooped` | Parameter- and compute-matched looping baseline |
| `configs/main_vanilla.yaml` | `main_vanilla` | Parameter-matched, equal-token diagnostic (1/10 compute) |
| `configs/main_vanilla_compute.yaml` | `main_vanilla_compute` | Compute-matched dense baseline (V15, 50.68M, 983M tokens) |
| `configs/scale_recursive_d512.yaml` | `scale_recursive_d512` | Optional recursive scaling check (30.94M, 157.3M tokens) |

On **two GPUs**, keep the same global token batch:

```bash
%%bash
set -euo pipefail
export RUNS="/content/drive/MyDrive/thesis_runs"
export TOKENIZER="$RUNS/modern_reasoning_tokenizer.json"
for cfg in main_recursive main_simplelooped main_vanilla main_vanilla_compute; do
  torchrun --standalone --nproc_per_node=2 \
    thesis_recursive_16_pretrain_v2.py train \
    --config "configs/${cfg}.yaml" \
    --grad-accum 8 \
    --tokenizer "$TOKENIZER" \
    --output-dir "$RUNS"
done
```

For the optional d=512 scaling run, use the same pattern with
`configs/scale_recursive_d512.yaml` (two GPUs: `--grad-accum 8`).

### OOM fallback (do this before the run, not after)

If CUDA OOMs on a 16GB T4/P100, halve the microbatch and double accumulation so
global tokens/step stays fixed:

- 1 GPU: `batch_size: 2`, `grad_accum: 32`.
- 2 GPUs: `batch_size: 2`, `grad_accum: 16`.

As a last resort set `gradient_checkpointing: true`; it lowers activation memory
at a speed cost. Do not change `seq_len` or `steps` mid-comparison; keep all
models at the same global token batch.

The first validation improvement saves `best.pt`; `last.pt` is saved at every
validation improvement and every `checkpoint_every` steps. The P100/T4 is
recommended to use `--precision fp16`; A100/L4 can use `--precision bf16`.

## 7. Resuming a run across sessions

Use the same config, same `run_name`, same global token batch, and `--resume`:

```bash
!python thesis_recursive_16_pretrain_v2.py train \
  --config configs/main_recursive.yaml \
  --tokenizer "$TOKENIZER" --output-dir "$RUNS" --resume
```

For a two-GPU run, include the same `torchrun --nproc_per_node=2 ... --grad-accum 8
... --resume` as the original run. This restores model weights, optimizer,
scheduler, scaler, RNG state, step, and best validation loss from
`$RUNS/<run_name>/last.pt`. The streaming corpus has no cheap seek: a short
prefix is fast-forwarded; a long resume restarts the stream with a
step-derived shuffle seed, so exact document order is not guaranteed. Holdout
membership is content-hashed and therefore unchanged.

Do **not** change `steps` when resuming a run: the cosine schedule is defined
against the configured total horizon. If you need a longer horizon, start a new
run with the new budget from scratch and report it separately. Work since the
last checkpoint is lost on a runtime kill; `checkpoint_every` is 200 for the
pilot/main recursive runs.

## 8. Stage 3: SFT

Initialize each SFT run from the corresponding pretrained `best.pt`:

```bash
!python thesis_recursive_16_pretrain_v2.py train \
  --config configs/sft_recursive.yaml \
  --init-checkpoint "$RUNS/main_recursive/best.pt" \
  --tokenizer "$TOKENIZER" --output-dir "$RUNS"

!python thesis_recursive_16_pretrain_v2.py train \
  --config configs/sft_simplelooped.yaml \
  --init-checkpoint "$RUNS/main_simplelooped/best.pt" \
  --tokenizer "$TOKENIZER" --output-dir "$RUNS"

!python thesis_recursive_16_pretrain_v2.py train \
  --config configs/sft_vanilla.yaml \
  --init-checkpoint "$RUNS/main_vanilla/best.pt" \
  --tokenizer "$TOKENIZER" --output-dir "$RUNS"

!python thesis_recursive_16_pretrain_v2.py train \
  --config configs/sft_vanilla_compute.yaml \
  --init-checkpoint "$RUNS/main_vanilla_compute/best.pt" \
  --tokenizer "$TOKENIZER" --output-dir "$RUNS"
```

Each SFT config runs 2,000 optimizer steps with the phase-appropriate low LR
(2e-5), validation/checkpoint every 200 steps, and fresh optimizer/scheduler
from the initialization checkpoint. Resume SFT with the same command plus
`--resume`; the current phase preset preserves the optimizer and step counter
on resume.

## 9. Evaluation

### Pretrained checkpoints

Evaluate the pretrained models on the held-out language-modelling benchmark
first (cheap and directly measures pretraining quality):

```bash
for run in main_recursive main_simplelooped main_vanilla main_vanilla_compute; do
  python thesis_recursive_16_pretrain_v2.py eval \
    --checkpoint "$RUNS/${run}/best.pt" \
    --tokenizer "$TOKENIZER" \
    --output-dir "$RUNS" \
    --run-name "${run}_eval" \
    --eval-benchmarks wikitext
done
```

### SFT checkpoints

Evaluate each final SFT model on the official task splits and LM benchmarks:

```bash
for run in sft_recursive sft_simplelooped sft_vanilla sft_vanilla_compute; do
  python thesis_recursive_16_pretrain_v2.py eval \
    --checkpoint "$RUNS/${run}/best.pt" \
    --tokenizer "$TOKENIZER" \
    --output-dir "$RUNS" \
    --run-name "${run}_eval" \
    --eval-benchmarks gsm8k copa boolq ruletaker wikitext smoltalk
done
```

`smoltalk` can be slow/large; run it after the four task benchmarks and keep the
full split for reported numbers. `--eval-limit 200` is only for debugging and
must not be reported as the official result. No `--config` is needed: `eval`
reads the architecture from the checkpoint; `--tokenizer` is supplied explicitly
so moved Drive/Kaggle paths do not break.

What the evaluation outputs contain:

- Task benchmarks (GSM8K test, COPA validation, BoolQ validation, RuleTaker
  test): accuracy, Wilson 95% interval, invalid-output rate, `n`, `n_total`,
  `coverage`, `skipped`, `prompt_too_long`. Prompt-too-long/unparseable rows
  remain in the denominator as wrong.
- WikiText-103 test: strided-window token NLL/PPL and bits-per-byte (`bpb`).
- SmolTalk test: held-out chat-template LM loss (not an accuracy benchmark).
- Prediction JSONL files (`eval_<benchmark>.jsonl`) in
  `$RUNS/<run>_eval/` for paired tests.

For a paired comparison (for example recursive vs compute-matched vanilla on
the same benchmark), run in a Python cell after both evaluations:

```python
from pathlib import Path
from thesis_recursive_16_pretrain_v2 import mcnemar_test

runs = Path("/content/drive/MyDrive/thesis_runs")
for bench in ("gsm8k", "copa", "boolq", "ruletaker"):
    print(bench, mcnemar_test(
        runs / f"sft_recursive_eval/eval_{bench}.jsonl",
        runs / f"sft_vanilla_compute_eval/eval_{bench}.jsonl",
    ))
```

## 10. Reporting and statistical cautions

1. Report decontamination settings (`13`-gram; GSM8K test, COPA validation,
   BoolQ validation, RuleTaker test) and the logged removal counts for the
   `train` pass. Decontamination is on by default; do not report benchmark
   numbers from runs that disabled it.
2. Report parameter count, block applications per token, tokens seen, and
   estimated training FLOPs for every model; label R96 vs S96 as parameter- and
   compute-matched, R96 vs V6 as parameter-matched but not compute-matched, and
   R96 vs V15 as compute-matched but not parameter-matched.
3. Do not report Magicoder test accuracy (it is in pretraining). Use only the
   official splits listed in `BENCHMARKS`. COPA is validation, BoolQ is
   validation, GSM8K and RuleTaker are test.
4. WikiText and SmolTalk are language-modelling evaluations; 13-gram
   decontamination is implemented only for the task benchmarks (the script
   deliberately rejects LM benchmarks in `decontaminate_benchmarks`). State
   that limitation rather than claiming decontamination for them.
5. The core main runs above are one seed (1026). Pilot seed runs estimate seed
   variance; if compute permits, repeat `main_recursive`,
   `main_simplelooped`, and `main_vanilla_compute` with `--seed 2026` and
   distinct run names (`main_recursive_seed2026`, etc.) and report both seeds.
   Do not present single-seed differences as statistically established.
6. Primary pretraining criterion: validation NLL on the content-hash holdout
   (`val_loss`) at matched compute, with WikiText bpb as an external check.
   Primary SFT results: task accuracies with Wilson intervals.

## 11. Quick command index

```bash
# Offline checks
python thesis_recursive_16_pretrain_v2.py self-test
python thesis_recursive_16_pretrain_v2.py smoke-test

# Tokenizer (once, network); configs/tokenizer.yaml holds all train flags
python train_tokenizer.py train --config configs/tokenizer.yaml --out "$TOKENIZER"
# Optional W&B: add --wandb --wandb-run-name tokenizer-16k
python train_tokenizer.py inspect --tokenizer "$TOKENIZER" \
  --thesis-module thesis_recursive_16_pretrain_v2.py

# Train any config
python thesis_recursive_16_pretrain_v2.py train --config configs/<name>.yaml \
  --tokenizer "$TOKENIZER" --output-dir "$RUNS"

# Resume the same config
python thesis_recursive_16_pretrain_v2.py train --config configs/<name>.yaml \
  --tokenizer "$TOKENIZER" --output-dir "$RUNS" --resume

# SFT from a pretrained best checkpoint
python thesis_recursive_16_pretrain_v2.py train --config configs/sft_recursive.yaml \
  --init-checkpoint "$RUNS/main_recursive/best.pt" \
  --tokenizer "$TOKENIZER" --output-dir "$RUNS"

# Evaluate a checkpoint on official splits
python thesis_recursive_16_pretrain_v2.py eval \
  --checkpoint "$RUNS/sft_recursive/best.pt" --tokenizer "$TOKENIZER" \
  --output-dir "$RUNS" --run-name sft_recursive_eval \
  --eval-benchmarks gsm8k copa boolq ruletaker wikitext smoltalk

# Inspect effective config of any file
python thesis_recursive_16_pretrain_v2.py config --config configs/main_recursive.yaml
```

Every training config key is also a CLI flag. Use the dotted path with hyphens
(`--data-num-workers 0`, `--model-d-model 384`, `--train-lr 2e-5`), or the short
alias when it is unambiguous (`--num-workers`, `--d-model`, `--lr`, ...).
Booleans accept `--flag` / `--no-flag`. See `--help` for the complete list; CLI
flags override values from `--config`.
