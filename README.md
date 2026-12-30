# DAI 0.1B — one manual six-hour GitHub Actions run

This version follows a deliberately simple workflow:

1. A user starts the workflow manually from **Actions → DAI 0.1B - Manual 6-Hour CPU Training → Run workflow**.
2. GitHub provisions one standard `ubuntu-24.04` hosted runner. The single job has a maximum duration of six hours.
3. The script restores the latest model artifact from the previous completed run, if one exists.
4. It pins the enabled Hugging Face dataset revisions, streams and prepares the enabled datasets for Stage 1, Stage 2 and Stage 3, then trains or restores the shared 32k tokenizer.
5. It uses the remaining time for the first incomplete training stage. The trainer saves a checkpoint before the job finishes.
6. The workflow uploads exactly one artifact: **DAI-0.1B-Model-and-Resume**. It contains the model checkpoint, tokenizer and the small metadata needed to resume.
7. The job ends. It does not automatically dispatch another run. To continue later, manually start the workflow again.

## Set up the repository

1. Upload the contents of this folder to the root of the GitHub repository. The workflow must be on the repository's default branch.
2. In **Settings → Actions → General**, make sure GitHub Actions are allowed. The workflow token needs `Actions: read and write` permissions so it can download the previous artifact and remove superseded copies after the next artifact is uploaded.
3. Add the repository secret `HF_TOKEN` only if one of the enabled data sources requires authentication. Public dataset sources usually do not require it.
4. Open **Actions**, choose **DAI 0.1B - Manual 6-Hour CPU Training**, and click **Run workflow**.
5. On later dates, start it manually again. Leave **start_fresh** unchecked to continue the previous training. Check it only when deliberately starting over.

## What is and is not persisted

The runner filesystem is temporary. Prepared dataset shards, downloads, Hugging Face caches, deduplication databases and logs are not uploaded. They are rebuilt from the immutable Hugging Face revisions recorded in the single model artifact.

The one artifact contains:

- The current model weights and current training stage/step.
- The tokenizer needed by the model.
- The pinned dataset revision manifest and configuration hashes.
- Scheduler and random-number-generator state needed to continue the same stage and data position.

To keep the artifact small enough for GitHub Free's included Actions artifact storage, model tensors are stored as FP16 and AdamW optimizer moments are omitted. The model is loaded back into the normal FP32 architecture on the next run. The optimizer's moment estimates therefore restart, while model weights, stage, step, data position and scheduler progress are retained. This is a practical continuation, but not a bit-for-bit optimizer continuation.

Only the latest artifact with this workflow's artifact name is retained after a successful upload. The artifact retention is set to 90 days. Start the next run before it expires, or download the artifact and keep a backup yourself.

## Data policy

Only sources marked both `enabled: true` and `license_confirmed: true` in `configs/datasets.yaml` are used. Dataset preparation is streamed and bounded by the per-stage byte budgets in that file; it does not download every byte of the upstream dataset repositories.

## Runtime limits

GitHub-hosted jobs have a maximum execution time of six hours. The workflow reserves approximately twenty minutes for a final checkpoint and artifact upload, so training uses the remaining time after dependency installation, dataset preparation and tokenizer training. If data preparation consumes most of the job, that run may save the previous checkpoint without adding many or any optimizer steps.

The standard Ubuntu runner is CPU-only for this project. A 100M-parameter model can train slowly on four CPU cores. A successful workflow run means the configured time window was completed, not that all 370,000 planned optimizer steps are complete.

## Model inference after download

Download the artifact from the completed workflow run and extract it into the repository's `runtime/` directory, preserving its folder structure. The saved checkpoint contains the model state and the tokenizer is in `runtime/tokenizer/`.

Example:

```bash
DAI_DATA_ROOT=./runtime python -m dai.cli chat --stage stage3 --prompt "سلام، خودت را معرفی کن"
```

Replace `stage3` with the actual stage shown in `state.json` if training has not reached Stage 3 yet.
