# DAI 0.1B — One-click training pipeline

This project trains a Persian-first, English-second decoder-only language model (about 100 million parameters) on CPU. The GitHub Actions workflow is designed for **one manual start** and then continues itself across fresh GitHub-hosted runners.

## What one run does

1. Installs the CPU-only Python dependencies and runs the unit tests, model smoke test, and preflight checks.
2. Streams every **enabled and approved** dataset source for the active stage, cleans and deduplicates records, and writes compressed JSONL shards plus a deterministic validation split.
3. Trains the shared 32k-token tokenizer from the prepared Stage 1 corpus.
4. Trains Stage 1 (language foundation), Stage 2 (scientific continued pretraining), and Stage 3 (supervised fine-tuning), resuming the latest saved checkpoint each time.
5. Saves prepared-data shards, immutable dataset revision pins, tokenizer files, and checkpoints in the `dai100m-state` GitHub Release. The next workflow run restores that state and continues automatically.
6. Evaluates Stage 3 and publishes the model export to the same Release. An optional Hugging Face model repository can also receive the export.

The release is the persistent state store because GitHub-hosted runners are temporary machines. Do not delete the `dai100m-state` Release while training is in progress.

## Enable the GitHub Runner

1. Upload the project files to a GitHub repository. Keep `.github/workflows/train-dai.yml` on the repository's **default branch**.
2. Open **Settings → Secrets and variables → Actions**.
3. Optionally add a repository secret named `HF_TOKEN`. Public datasets do not need it; use a read-enabled token only if you deliberately enable gated sources. Never commit a real token or `.env` file.
4. Optionally add a repository variable named `HF_MODEL_REPO_ID` (for example, `your-account/your-private-model`). If you set it, `HF_TOKEN` must also have permission to write to that model repository. Otherwise the final export remains in the GitHub Release.
5. Open **Actions → DAI-100M One-Click CPU Pipeline → Run workflow** and start it once. The workflow uses `ubuntu-24.04`, verifies that the Runner is GitHub-hosted, and dispatches subsequent resumable runs itself.

The workflow declares `contents: write` and `actions: write` so it can publish Release state and dispatch the next `workflow_dispatch` run. GitHub documents `workflow_dispatch` as an exception that can start a new workflow run when invoked with `GITHUB_TOKEN`; repository or organization policy can still restrict write permissions.

## Dataset and storage policy

Dataset preparation is streaming and bounded by `configs/datasets.yaml`; it does **not** download every byte of the upstream corpora. Current text budgets are 1.5 GiB for Stage 1, 1.5 GiB for Stage 2, and 1 GiB for Stage 3 before compression. Every enabled source is read up to its configured byte budget. The tokenizer is trained once from Stage 1 and reused by all stages.

Some sources are disabled by default because they are gated, have restrictive or unclear terms, depend on local folders that do not exist on a fresh GitHub Runner, or have an explicit intended-use restriction. Review each dataset card and its underlying source terms before enabling any of them. In particular, do not turn on a source merely to make the source count larger; confirm that its terms permit the intended training and model distribution.

The prepared-data manifest stores SHA-256 hashes for every chunk and whole file. A restored stage is accepted only when the dataset configuration hash and all file hashes match. Dataset repository revisions are pinned to immutable commit SHAs so later runs do not silently switch to a different upstream revision.

## Runner limits and realistic expectations

The standard GitHub-hosted Ubuntu runner currently provides 4 vCPUs, 16 GB RAM, and 14 GB SSD, and GitHub-hosted jobs have a six-hour execution limit. This workflow reserves time to upload state and start the next run, so each training segment is shorter than the maximum job duration.

The configured plan totals 370,000 optimizer steps across the three stages. A 100M-parameter model trained with 4 CPU cores can take a very long time; successful dispatch does **not** mean the full training will finish quickly or fit within a free-account Actions quota. Monitor the Actions usage and Release storage. For serious full-scale training, a larger dedicated CPU/GPU machine is more suitable.

## Local checks

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m dai.cli smoke-test
```

To run individual local steps after configuring a valid `DAI_DATA_ROOT` and Hugging Face access where needed:

```bash
python -m dai.cli inspect --stage stage1
python -m dai.cli prepare --stage stage1
python -m dai.cli tokenizer --stage stage1
python -m dai.cli train --stage stage1 --max-hours 4.5
```

`python scripts/run_pipeline.py` is intended to run inside the GitHub Actions workflow because it uses the GitHub CLI, workflow context, and Release permissions.

## Important files

- `.github/workflows/train-dai.yml`: one-click GitHub Actions entry point.
- `scripts/run_pipeline.py`: resumable multi-run orchestration.
- `scripts/github_release_state.py`: Release uploads/downloads, chunk integrity, checkpoint state, and dataset revision pins.
- `dai/data.py`: streaming data readers, normalization, schema conversion, deduplication, and preparation.
- `dai/tokenizer.py`: shared byte-level BPE tokenizer training.
- `dai/trainer.py`: CPU training, checkpointing, evaluation, and export.
- `configs/datasets.yaml`, `configs/stages.yaml`, `configs/model.yaml`: dataset policy, stage plan, and model/training configuration.
