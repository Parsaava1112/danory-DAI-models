#!/usr/bin/env python3
"""Single-run, six-hour DAI CPU training pipeline for GitHub Actions.

The only persistent output is one compact model/resume artifact. Dataset shards,
HF caches and logs stay on the ephemeral runner and are recreated on the next run.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dai.data import prepare_stage
from dai.tokenizer import load_tokenizer, train_tokenizer
from dai.trainer import _validate_prepared_stage, train_stage
from dai.utils import data_root, load_yaml, setup_logging, write_json

LOG = logging.getLogger("dai.pipeline")
STAGES = ("stage1", "stage2", "stage3")
WORKFLOW_FILE = "train-dai.yml"
ARTIFACT_NAME = "DAI-0.1B-Model-and-Resume"
JOB_LIMIT_SECONDS = 6 * 60 * 60
UPLOAD_RESERVE_SECONDS = 20 * 60


def _gh_env() -> tuple[str, str]:
    repo = os.getenv("GITHUB_REPOSITORY", "").strip()
    ref = os.getenv("GITHUB_REF_NAME", "").strip()
    if not repo or not ref:
        raise RuntimeError("Missing GitHub workflow context (GITHUB_REPOSITORY/GITHUB_REF_NAME).")
    if not (os.getenv("GH_TOKEN") or os.getenv("GITHUB_TOKEN")):
        raise RuntimeError("GH_TOKEN is missing; grant Actions read access to the workflow token.")
    if shutil.which("gh") is None:
        raise RuntimeError("GitHub CLI (gh) is not available on this runner.")
    return repo, ref


def _run_command(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if check and result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(command)}\n{detail}")
    return result


def _restore_previous_artifact(root: Path, repo: str, ref: str) -> bool:
    """Restore the newest usable artifact from a previous completed manual run."""
    if os.getenv("DAI_RESET_TRAINING", "false").lower() in {"1", "true", "yes", "on"}:
        LOG.warning("Fresh-start requested; previous model artifact will not be restored.")
        return False

    listed = _run_command([
        "gh", "run", "list",
        "--repo", repo,
        "--workflow", WORKFLOW_FILE,
        "--branch", ref,
        "--status", "completed",
        "--limit", "30",
        "--json", "databaseId",
        "--jq", ".[].databaseId",
    ], check=False)
    if listed.returncode != 0:
        LOG.warning("Could not list previous workflow runs; this run will start without restored state: %s", listed.stderr.strip())
        return False

    run_ids = [line.strip() for line in listed.stdout.splitlines() if line.strip()]
    current_run_id = os.getenv("GITHUB_RUN_ID", "").strip()
    for run_id in run_ids:
        if run_id == current_run_id:
            continue
        with tempfile.TemporaryDirectory(prefix="dai-artifact-restore-") as temporary:
            destination = Path(temporary)
            downloaded = _run_command([
                "gh", "run", "download", run_id,
                "--repo", repo,
                "--name", ARTIFACT_NAME,
                "--dir", str(destination),
            ], check=False)
            if downloaded.returncode != 0:
                continue
            state_files = list(destination.rglob("state.json"))
            if not state_files:
                LOG.warning("Run %s has an artifact without state.json; skipping it.", run_id)
                continue
            package_root = state_files[0].parent
            try:
                state = json.loads(state_files[0].read_text(encoding="utf-8"))
                stage = str(state["stage"])
                if stage not in STAGES:
                    raise ValueError(f"Unknown stage {stage!r}")
                checkpoint = package_root / "checkpoints" / stage / "latest.pt"
                tokenizer_file = package_root / "tokenizer" / "tokenizer.json"
                if not checkpoint.is_file() or not tokenizer_file.is_file():
                    raise FileNotFoundError("Artifact is missing its checkpoint or tokenizer.")
                expected_hashes = state.get("config_sha256", {})
                current_hashes = _config_hashes()
                mismatches = [name for name, digest in expected_hashes.items() if current_hashes.get(name) != digest]
                if mismatches:
                    raise RuntimeError(
                        "Project configuration changed since the previous run: " + ", ".join(mismatches) +
                        ". Restore the old configuration or run once with start_fresh=true."
                    )
                shutil.copytree(package_root, root, dirs_exist_ok=True)
                LOG.info(
                    "Restored model from workflow run %s: %s step %s/%s",
                    run_id, stage, state.get("step", "?"), state.get("total_steps", "?"),
                )
                return True
            except Exception as exc:
                LOG.warning("Could not restore artifact from run %s: %s", run_id, exc)
    LOG.info("No prior DAI model artifact was found. Starting a new training run.")
    return False


def _config_hashes() -> dict[str, str]:
    result: dict[str, str] = {}
    for name in ("model.yaml", "stages.yaml", "datasets.yaml"):
        path = ROOT / "configs" / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        result[name] = digest
    return result


def _pin_dataset_revisions(root: Path, config_path: Path) -> None:
    """Pin active HF dataset repos to immutable commits; keep the manifest in the model artifact."""
    from huggingface_hub import HfApi

    manifest_path = root / "dataset_revisions.json"
    config = load_yaml(config_path)
    active: dict[str, dict[str, str]] = {}
    for stage_name, stage_cfg in config.items():
        if not isinstance(stage_cfg, dict):
            continue
        for source in stage_cfg.get("sources", []):
            kind = str(source.get("kind", ""))
            if not source.get("enabled", True) or not source.get("license_confirmed", False) or not kind.startswith("hf_"):
                continue
            name = str(source.get("name", "")).strip()
            repo_id = str(source.get("repo_id", "")).strip()
            if name and repo_id:
                active[name] = {
                    "repo_id": repo_id,
                    "requested_revision": str(source.get("revision") or "main"),
                }

    existing: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
            if parsed.get("schema_version") == 1:
                existing = parsed.get("sources", {})
        except (OSError, json.JSONDecodeError, AttributeError, TypeError):
            existing = {}

    token = os.getenv("HF_TOKEN") or None
    api = HfApi(token=token)
    pinned: dict[str, dict[str, str]] = {}
    for name, source in active.items():
        previous = existing.get(name, {}) if isinstance(existing, dict) else {}
        if previous.get("repo_id") == source["repo_id"] and len(str(previous.get("revision", ""))) == 40:
            pinned[name] = {
                "repo_id": source["repo_id"],
                "revision": str(previous["revision"]),
                "requested_revision": source["requested_revision"],
            }
            LOG.info("Using previously pinned dataset revision: %s@%s", name, pinned[name]["revision"])
            continue
        LOG.info("Pinning dataset revision: %s (%s@%s)", name, source["repo_id"], source["requested_revision"])
        info = api.dataset_info(
            repo_id=source["repo_id"],
            revision=source["requested_revision"],
            token=token,
        )
        sha = str(getattr(info, "sha", "") or "").strip()
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise RuntimeError(f"Could not resolve an immutable commit SHA for {source['repo_id']}: {sha!r}")
        pinned[name] = {
            "repo_id": source["repo_id"],
            "revision": sha,
            "requested_revision": source["requested_revision"],
        }
    write_json(manifest_path, {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sources": pinned,
    })


def _prepare_all_datasets(root: Path, datasets_config: Path, stages_config: Path) -> None:
    stage_cfg = load_yaml(stages_config)["stages"]
    for stage in STAGES:
        LOG.info("========== DATASET DOWNLOAD / PREPARATION: %s =========", stage.upper())
        report = prepare_stage(stage, str(datasets_config))
        if not report.get("sources"):
            raise RuntimeError(f"No active dataset source was prepared for {stage}.")
        _validate_prepared_stage(stage, stage_cfg[stage], root)
        LOG.info(
            "Dataset stage ready: %s | documents=%s | text=%.2f GiB",
            stage,
            report.get("total_documents", 0),
            int(report.get("total_accepted_text_bytes", 0)) / (1024 ** 3),
        )


def _checkpoint_info(root: Path) -> tuple[str, dict[str, Any]] | None:
    import torch

    for stage in reversed(STAGES):
        path = root / "checkpoints" / stage / "latest.pt"
        if path.is_file():
            payload = torch.load(path, map_location="cpu", weights_only=False)
            plan = payload.get("training_plan", {})
            total = int(plan.get("schedule_total_steps", 0))
            step = int(payload.get("step", 0))
            return stage, {
                "step": step,
                "total_steps": total,
                "completed": bool(total and step >= total),
                "payload": payload,
            }
    return None


def _next_stage(root: Path) -> str | None:
    info = _checkpoint_info(root)
    if info is None:
        return "stage1"
    stage, metadata = info
    if not metadata["completed"]:
        return stage
    index = STAGES.index(stage)
    return STAGES[index + 1] if index + 1 < len(STAGES) else None


def _remaining_training_hours() -> float:
    started = float(os.getenv("DAI_JOB_STARTED_AT", "0") or 0)
    elapsed = max(0.0, time.time() - started) if started else 0.0
    remaining = JOB_LIMIT_SECONDS - elapsed - UPLOAD_RESERVE_SECONDS
    LOG.info(
        "Job time budget: elapsed=%.1f min | reserve=%.1f min | training_available=%.1f min",
        elapsed / 60, UPLOAD_RESERVE_SECONDS / 60, max(0.0, remaining) / 60,
    )
    return max(0.0, remaining / 3600.0)


def _create_output_package(root: Path) -> None:
    """Create one compact artifact: half-precision model weights + resume metadata + tokenizer."""
    import torch

    info = _checkpoint_info(root)
    if info is None:
        LOG.warning("No training checkpoint exists yet; there is no model artifact to upload.")
        return
    stage, metadata = info
    payload = metadata["payload"]
    tokenizer_source = root / "tokenizer"
    tokenizer_json = tokenizer_source / "tokenizer.json"
    tokenizer_meta = tokenizer_source / "tokenizer_meta.json"
    if not tokenizer_json.is_file() or not tokenizer_meta.is_file():
        LOG.warning("A checkpoint exists but the tokenizer files are missing; no resumable artifact will be created.")
        return

    output = root / "output"
    if output.exists():
        shutil.rmtree(output)
    target_checkpoint = output / "checkpoints" / stage / "latest.pt"
    target_checkpoint.parent.mkdir(parents=True, exist_ok=True)

    compact = dict(payload)
    model_state = payload.get("model_state")
    if not isinstance(model_state, dict):
        raise RuntimeError("Checkpoint does not contain model_state.")
    compact["model_state"] = {
        name: tensor.detach().to(device="cpu", dtype=torch.float16 if tensor.is_floating_point() else tensor.dtype).contiguous()
        for name, tensor in model_state.items()
    }
    # The artifact is deliberately small enough for GitHub Free storage. The model,
    # step, data position, scheduler and RNG are preserved; AdamW moments are not.
    compact["optimizer_state"] = None
    temporary_checkpoint = target_checkpoint.with_suffix(".pt.tmp")
    torch.save(compact, temporary_checkpoint)
    os.replace(temporary_checkpoint, target_checkpoint)

    sidecar = {
        "stage": stage,
        "step": int(metadata["step"]),
        "total_steps": int(metadata["total_steps"]),
        "completed": bool(metadata["completed"]),
        "data_samples_seen": int(payload.get("data_samples_seen", 0)),
        "optimizer_state_saved": False,
        "model_weights_dtype": "float16 in artifact; restored into float32 model parameters",
    }
    write_json(target_checkpoint.with_name("latest.json"), sidecar)
    shutil.copytree(tokenizer_source, output / "tokenizer")
    revisions = root / "dataset_revisions.json"
    if revisions.is_file():
        shutil.copy2(revisions, output / "dataset_revisions.json")

    state = {
        **sidecar,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_sha256": _config_hashes(),
        "artifact_contents": [
            "model checkpoint and training position",
            "tokenizer",
            "pinned dataset revision manifest",
        ],
    }
    write_json(output / "state.json", state)
    total_bytes = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    LOG.info("Model output prepared: stage=%s step=%d/%d size=%.1f MiB", stage, sidecar["step"], sidecar["total_steps"], total_bytes / (1024 ** 2))


def run_pipeline() -> None:
    repo, ref = _gh_env()
    root = data_root()
    datasets_config = ROOT / "configs" / "datasets.yaml"
    stages_config = ROOT / "configs" / "stages.yaml"
    model_config = ROOT / "configs" / "model.yaml"

    LOG.info("DAI 0.1B | single manual run | CPU | maximum job duration: 6 hours")
    LOG.info("Repository=%s | branch=%s | runner=%s", repo, ref, os.getenv("RUNNER_NAME", "unknown"))
    _restore_previous_artifact(root, repo, ref)
    _pin_dataset_revisions(root, datasets_config)

    # Data files and caches are intentionally not carried between workflow runs.
    # Each manual run re-creates the same prepared corpora from pinned HF revisions.
    _prepare_all_datasets(root, datasets_config, stages_config)

    try:
        tokenizer = load_tokenizer()
        vocab = tokenizer.get_vocab_size(with_added_tokens=True)
        expected_vocab = int(load_yaml(model_config)["tokenizer"]["vocab_size"])
        if vocab != expected_vocab:
            raise RuntimeError(f"Restored tokenizer has vocab={vocab}, expected={expected_vocab}; use a fresh run.")
        LOG.info("Restored tokenizer is valid: vocab=%d", vocab)
    except (FileNotFoundError, OSError, ValueError):
        LOG.info("No usable tokenizer artifact found; training the shared tokenizer from Stage 1 corpus.")
        train_tokenizer("stage1", str(model_config))

    stage = _next_stage(root)
    hours = _remaining_training_hours()
    if stage is None:
        LOG.info("All configured training stages are already complete. No further optimizer steps are needed.")
        return
    if hours < 0.10:
        LOG.warning("Dataset preparation/tokenization used the available time; preserving the latest checkpoint without starting training.")
        return

    LOG.info("========== TRAINING: %s | budget %.2f hours =========", stage.upper(), hours)
    train_stage(
        stage,
        model_config_path=str(model_config),
        stage_config_path=str(stages_config),
        max_hours=hours,
    )

    final = _checkpoint_info(root)
    if final:
        final_stage, final_meta = final
        LOG.info(
            "Training stopped safely: %s step %d/%d completed=%s",
            final_stage, final_meta["step"], final_meta["total_steps"], final_meta["completed"],
        )


def main() -> int:
    setup_logging()
    failed = False
    try:
        run_pipeline()
    except Exception:
        failed = True
        LOG.exception("DAI pipeline failed")
    finally:
        try:
            _create_output_package(data_root())
        except Exception:
            failed = True
            LOG.exception("Could not create the model/resume artifact")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
