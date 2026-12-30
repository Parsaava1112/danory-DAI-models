#!/usr/bin/env python3
"""One-click, resumable DAI pipeline for ephemeral GitHub-hosted CPU runners."""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dai.data import prepare_stage
from dai.tokenizer import train_tokenizer
from dai.trainer import _validate_prepared_stage, evaluate_stage, export_stage, train_stage
from dai.utils import data_root, load_yaml, setup_logging
from scripts.github_release_state import (
    _latest_asset,
    ensure_release,
    pin_datasets,
    pull_dataset_revisions,
    pull_prepared,
    pull_stage,
    pull_tokenizer,
    push_dataset_revisions,
    push_evaluation,
    push_export,
    push_prepared,
    push_stage,
    push_tokenizer,
    release_asset_names,
)

LOG = logging.getLogger("dai.pipeline")
ORDER = ("stage1", "stage2", "stage3")
SEGMENT_HOURS = 4.5
JOB_TIMEOUT_SECONDS = 6 * 60 * 60
UPLOAD_AND_DISPATCH_RESERVE_SECONDS = 45 * 60


def _require_github_environment() -> tuple[str, str]:
    repo = os.getenv("GITHUB_REPOSITORY", "").strip()
    ref = os.getenv("GITHUB_REF_NAME", "").strip()
    if not repo or not ref:
        raise RuntimeError("This script must run from a GitHub Actions workflow_dispatch job (missing repository/ref context).")
    if not (os.getenv("GH_TOKEN") or os.getenv("GITHUB_TOKEN")):
        raise RuntimeError("GH_TOKEN/GITHUB_TOKEN is missing. The workflow needs contents:write and actions:write permissions.")
    if shutil.which("gh") is None:
        raise RuntimeError("GitHub CLI (gh) is not installed on this runner.")
    return repo, ref


def _ensure_stage_data(stage: str, root: Path, dataset_config: Path, stage_config: Path) -> None:
    restored = pull_prepared(stage, root, required=False, config_path=dataset_config)
    if not restored:
        LOG.info("No matching saved data for %s; pinning dataset revisions and preparing sources now", stage)
        # The manifest is cumulative. Keep pinned revisions for earlier stages.
        pull_dataset_revisions(root, required=False)
        pin_datasets(root, dataset_config, stages=(stage,))
        push_dataset_revisions(root)
        prepare_stage(stage, str(dataset_config))
        _validate_prepared_stage(stage, load_yaml(stage_config)["stages"][stage], root)
        push_prepared(stage, root, dataset_config)
    else:
        LOG.info("Using verified persisted prepared data for %s", stage)


def _ensure_tokenizer(root: Path, dataset_config: Path, stage_config: Path) -> None:
    if pull_tokenizer(root, required=False):
        return
    LOG.info("Tokenizer is not persisted; preparing/restoring stage1 corpus to train it")
    _ensure_stage_data("stage1", root, dataset_config, stage_config)
    train_tokenizer("stage1")
    push_tokenizer(root)


def _dispatch_next(repo: str, ref: str) -> None:
    command = ["gh", "workflow", "run", "train-dai.yml", "--repo", repo, "--ref", ref]
    LOG.info("Dispatching the next resumable pipeline segment for %s (%s)", repo, ref)
    result = subprocess.run(command, check=False, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            "Could not dispatch the next pipeline segment. "
            f"gh exit={result.returncode}; stderr={result.stderr.strip()}; stdout={result.stdout.strip()}"
        )
    if result.stdout.strip():
        LOG.info("GitHub Actions dispatch response: %s", result.stdout.strip())


def run_pipeline() -> None:
    repo, ref = _require_github_environment()
    root = data_root()
    dataset_config = ROOT / "configs" / "datasets.yaml"
    stage_config = ROOT / "configs" / "stages.yaml"
    model_config = ROOT / "configs" / "model.yaml"
    stage_cfg = load_yaml(stage_config)["stages"]

    LOG.info("Starting DAI one-click pipeline | repository=%s | ref=%s", repo, ref)
    LOG.info("State store: GitHub Release asset tag '%s'", os.getenv("DAI_STATE_RELEASE_TAG", "dai100m-state"))
    ensure_release()
    pull_dataset_revisions(root, required=False)

    for index, stage in enumerate(ORDER):
        LOG.info("========== PIPELINE STAGE %s =========", stage.upper())
        names = release_asset_names(optional=True)
        latest = _latest_asset(stage, names)
        if latest is not None:
            pull_stage(stage, root, required=True, require_complete=False)
            sidecar = root / "checkpoints" / stage / "latest.json"
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            if bool(metadata.get("completed")):
                LOG.info("%s already completed (%s/%s); skipping training", stage, metadata.get("step"), metadata.get("total_steps"))
                continue
        else:
            metadata = None

        # Previous stage weights are needed to initialize continued pretraining/SFT.
        for previous in ORDER[:index]:
            if not pull_stage(previous, root, required=True, require_complete=True):
                raise RuntimeError(f"Required completed checkpoint is unavailable: {previous}")

        _ensure_stage_data(stage, root, dataset_config, stage_config)
        _ensure_tokenizer(root, dataset_config, stage_config)

        # Training runs inside a six-hour GitHub-hosted job. Calculate the actual
        # remaining budget after checkout, installs, downloads, tokenization and restore.
        started_at = int(os.getenv("DAI_JOB_STARTED_AT", "0") or 0)
        elapsed = max(0, time.time() - started_at) if started_at else 0
        remaining = JOB_TIMEOUT_SECONDS - elapsed - UPLOAD_AND_DISPATCH_RESERVE_SECONDS
        segment_hours = min(SEGMENT_HOURS, remaining / 3600.0)
        if segment_hours < 0.10:
            LOG.info("Less than six minutes remain for safe training; dispatching a fresh runner instead.")
            _dispatch_next(repo, ref)
            return

        LOG.info("Starting or resuming %s for at most %.2f hours (job elapsed %.1f minutes)", stage, segment_hours, elapsed / 60)
        train_stage(
            stage,
            model_config_path=str(model_config),
            stage_config_path=str(stage_config),
            max_hours=segment_hours,
        )
        metadata = push_stage(stage, root)
        step = int(metadata.get("step", 0))
        total = int(metadata.get("total_steps", 0))
        complete = bool(metadata.get("completed")) or (total > 0 and step >= total)
        LOG.info("Saved %s checkpoint: %d/%d steps | complete=%s", stage, step, total, complete)

        if index < len(ORDER) - 1:
            _dispatch_next(repo, ref)
            return
        if not complete:
            _dispatch_next(repo, ref)
            return

    # All three stages are complete. Publish evaluation and final export once.
    LOG.info("All training stages are complete. Evaluating and exporting stage3.")
    evaluate_stage("stage3", model_config_path=str(model_config), max_batches=20)
    push_evaluation("stage3", root)
    export_stage("stage3", model_config_path=str(model_config))
    push_export("stage3", root)
    LOG.info("DAI one-click pipeline finished successfully. Final model assets are in the GitHub Release.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run/resume the full DAI dataset-tokenizer-training pipeline")
    parser.parse_args()
    setup_logging()
    try:
        run_pipeline()
        return 0
    except Exception:
        LOG.exception("DAI pipeline failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
