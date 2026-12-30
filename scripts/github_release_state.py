#!/usr/bin/env python3
"""Persist DAI training state in GitHub Releases (not Actions artifacts/cache).

GitHub-hosted runners are ephemeral. Release assets are used for checkpoints because
GitHub Actions artifact storage quotas are too small for full AdamW checkpoints on
many plans. Each individual checkpoint asset is kept below GitHub's 2 GiB limit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

LOG = logging.getLogger("dai.github_state")
TAG = os.getenv("DAI_STATE_RELEASE_TAG", "dai100m-state")
STAGES = ("stage1", "stage2", "stage3")
ASSET_RE = re.compile(r"^(stage[123])-step-(\d{9,})\.(pt|json)$")
MAX_ASSET_BYTES = int(1.90 * 1024**3)


def run_gh(args: list[str], *, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    if not (os.getenv("GH_TOKEN") or os.getenv("GITHUB_TOKEN")):
        raise RuntimeError("GH_TOKEN/GITHUB_TOKEN is missing. Grant contents: write to the workflow token.")
    cmd = ["gh", *args]
    result = subprocess.run(
        cmd,
        check=False,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
    )
    if check and result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip() if capture else ""
        raise RuntimeError(f"GitHub CLI command failed ({result.returncode}): {' '.join(cmd)} {detail}")
    return result


def ensure_release() -> None:
    view = run_gh(["release", "view", TAG], check=False, capture=True)
    if view.returncode == 0:
        return
    target = os.getenv("GITHUB_SHA") or os.getenv("GITHUB_REF_NAME") or "main"
    LOG.info("Creating GitHub Release '%s' for DAI checkpoints", TAG)
    run_gh([
        "release", "create", TAG,
        "--title", "DAI-100M Training State",
        "--notes", "Training state and model assets for DAI-100M. Visibility follows the repository's visibility settings. Do not delete while training is active.",
        "--prerelease", "--target", target,
    ])


def release_asset_names(*, optional: bool = False) -> list[str]:
    result = run_gh(
        ["release", "view", TAG, "--json", "assets", "--jq", ".assets[].name"],
        check=not optional,
        capture=True,
    )
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _latest_asset(stage: str, names: list[str]) -> tuple[int, str] | None:
    candidates: list[tuple[int, str]] = []
    for name in names:
        match = ASSET_RE.match(name)
        if match and match.group(1) == stage and match.group(3) == "pt":
            candidates.append((int(match.group(2)), name))
    return max(candidates, default=None, key=lambda item: item[0])


def _download_asset(name: str, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    run_gh(["release", "download", TAG, "--pattern", name, "--dir", str(destination)])
    result = destination / name
    if not result.is_file():
        raise RuntimeError(f"Release download finished but asset was not found: {result}")
    return result


def pull_stage(stage: str, root: Path, *, required: bool = False, require_complete: bool = False) -> bool:
    names = release_asset_names(optional=not required)
    latest = _latest_asset(stage, names)
    if latest is None:
        if required:
            raise RuntimeError(f"No saved checkpoint for {stage} exists in GitHub Release '{TAG}'.")
        LOG.info("No previous checkpoint found for %s; starting a new stage", stage)
        return False
    step, asset_name = latest
    meta_name = asset_name[:-3] + ".json"
    if meta_name not in names:
        raise RuntimeError(f"Checkpoint metadata asset is missing: {meta_name}")
    with tempfile.TemporaryDirectory(prefix="dai-state-download-") as temp_dir:
        temp = Path(temp_dir)
        ckpt = _download_asset(asset_name, temp)
        meta = _download_asset(meta_name, temp)
        metadata = json.loads(meta.read_text(encoding="utf-8"))
        if int(metadata.get("step", -1)) != step:
            raise RuntimeError(f"Checkpoint metadata mismatch for {asset_name}")
        if require_complete and not bool(metadata.get("completed")):
            raise RuntimeError(
                f"Previous stage {stage} is not complete ({metadata.get('step')}/{metadata.get('total_steps')} steps)."
            )
        expected_size = metadata.get("checkpoint_size_bytes")
        if expected_size is not None and ckpt.stat().st_size != int(expected_size):
            raise RuntimeError(f"Downloaded checkpoint size mismatch for {asset_name}")
        expected_sha = metadata.get("checkpoint_sha256")
        if expected_sha:
            digest = hashlib.sha256()
            with ckpt.open("rb") as handle:
                for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected_sha:
                raise RuntimeError(f"Downloaded checkpoint SHA-256 mismatch for {asset_name}")
        stage_dir = root / "checkpoints" / stage
        stage_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ckpt, stage_dir / "latest.pt")
        shutil.copy2(meta, stage_dir / "latest.json")
    LOG.info("Restored %s checkpoint at step %d from GitHub Release", stage, step)
    return True


def pull_tokenizer(root: Path, *, required: bool = True) -> bool:
    names = set(release_asset_names(optional=not required))
    required_names = {"tokenizer.json", "tokenizer_meta.json"}
    if not required_names.issubset(names):
        if required:
            raise RuntimeError("DAI tokenizer is not stored in the GitHub Release. Run the 'train-tokenizer' action first.")
        return False
    with tempfile.TemporaryDirectory(prefix="dai-tokenizer-download-") as temp_dir:
        temp = Path(temp_dir)
        for name in sorted(required_names):
            _download_asset(name, temp)
        out = root / "tokenizer"
        out.mkdir(parents=True, exist_ok=True)
        for name in required_names:
            shutil.copy2(temp / name, out / name)
    LOG.info("Restored DAI tokenizer from GitHub Release")
    return True


def _approved_hf_sources(config_path: Path) -> list[tuple[str, str, str]]:
    import yaml

    if not config_path.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    sources: list[tuple[str, str, str]] = []
    for stage_name, stage_cfg in config.items():
        if not isinstance(stage_cfg, dict):
            continue
        for source in stage_cfg.get("sources", []):
            if not isinstance(source, dict):
                continue
            kind = str(source.get("kind", ""))
            if not source.get("enabled", True) or not source.get("license_confirmed", False):
                continue
            if not kind.startswith("hf_"):
                continue
            repo_id = str(source.get("repo_id", "")).strip()
            name = str(source.get("name", "")).strip()
            if not repo_id or not name:
                raise RuntimeError(f"Approved HF source in {stage_name} is missing name/repo_id")
            sources.append((name, repo_id, str(source.get("revision") or "main")))
    # Keep each source name unique; this also catches ambiguous registry definitions.
    names = [name for name, _, _ in sources]
    if len(names) != len(set(names)):
        raise RuntimeError("Dataset source names must be unique across stages to pin revisions safely")
    if not sources:
        raise RuntimeError("No enabled, license-confirmed Hugging Face sources were found")
    return sources


def pin_datasets(root: Path, config_path: Path = Path("configs/datasets.yaml")) -> Path:
    """Resolve mutable dataset branches to immutable commit SHA revisions."""
    from huggingface_hub import HfApi

    token = os.getenv("HF_TOKEN") or None
    api = HfApi(token=token)
    pinned: dict[str, dict[str, str]] = {}
    for name, repo_id, requested_revision in _approved_hf_sources(config_path):
        LOG.info("Resolving immutable revision: %s (%s@%s)", name, repo_id, requested_revision)
        info = api.dataset_info(repo_id=repo_id, revision=requested_revision, token=token)
        sha = str(getattr(info, "sha", "") or "").strip()
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise RuntimeError(f"Hugging Face did not return a full commit SHA for {repo_id}: {sha!r}")
        pinned[name] = {"repo_id": repo_id, "revision": sha, "requested_revision": requested_revision}
        LOG.info("Pinned %s to %s", name, sha)
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sources": pinned,
    }
    target = root / "dataset_revisions.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    LOG.info("Pinned %d approved dataset source(s) in %s", len(pinned), target)
    return target


def pull_dataset_revisions(root: Path, *, required: bool = True) -> bool:
    names = set(release_asset_names(optional=not required))
    asset = "dataset_revisions.json"
    if asset not in names:
        if required:
            raise RuntimeError("Dataset revision manifest is missing. Run train-tokenizer or pin-datasets first.")
        LOG.info("No pinned dataset revision manifest found in GitHub Release")
        return False
    with tempfile.TemporaryDirectory(prefix="dai-revisions-download-") as temp_dir:
        downloaded = _download_asset(asset, Path(temp_dir))
        manifest = json.loads(downloaded.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != 1 or not isinstance(manifest.get("sources"), dict):
            raise RuntimeError("Unsupported or invalid dataset revision manifest")
        target = root / asset
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(downloaded, target)
    LOG.info("Restored immutable revisions for %d datasets", len(manifest["sources"]))
    return True


def push_dataset_revisions(root: Path) -> None:
    target = root / "dataset_revisions.json"
    if not target.is_file():
        raise FileNotFoundError(f"Dataset revision manifest is missing: {target}")
    payload = json.loads(target.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or not isinstance(payload.get("sources"), dict):
        raise RuntimeError("Invalid dataset revision manifest")
    ensure_release()
    run_gh(["release", "upload", TAG, str(target), "--clobber"])
    LOG.info("Published immutable dataset revision manifest to GitHub Release '%s'", TAG)


def push_tokenizer(root: Path) -> None:
    tokenizer_dir = root / "tokenizer"
    files = [tokenizer_dir / "tokenizer.json", tokenizer_dir / "tokenizer_meta.json"]
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing tokenizer output(s): " + ", ".join(missing))
    ensure_release()
    run_gh(["release", "upload", TAG, *(str(path) for path in files), "--clobber"])
    LOG.info("Published tokenizer assets to GitHub Release '%s'", TAG)


def _read_checkpoint_metadata(stage: str, root: Path) -> tuple[Path, dict]:
    stage_dir = root / "checkpoints" / stage
    checkpoint = stage_dir / "latest.pt"
    sidecar = stage_dir / "latest.json"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Training checkpoint does not exist: {checkpoint}")
    if sidecar.is_file():
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    else:
        import torch
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        plan = payload.get("training_plan", {})
        total = int(plan.get("schedule_total_steps", 0))
        metadata = {
            "stage": stage,
            "step": int(payload.get("step", 0)),
            "total_steps": total,
            "completed": bool(total and int(payload.get("step", 0)) >= total),
            "data_samples_seen": int(payload.get("data_samples_seen", 0)),
        }
        sidecar.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return checkpoint, metadata


def push_stage(stage: str, root: Path) -> dict:
    checkpoint, metadata = _read_checkpoint_metadata(stage, root)
    size = checkpoint.stat().st_size
    if size >= MAX_ASSET_BYTES:
        raise RuntimeError(
            f"Checkpoint is {size / (1024**3):.2f} GiB; GitHub Release assets must be under 2 GiB. "
            "Use a smaller optimizer-state format or a larger GitHub release-part strategy."
        )
    digest = hashlib.sha256()
    with checkpoint.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    metadata["checkpoint_size_bytes"] = size
    metadata["checkpoint_sha256"] = digest.hexdigest()
    step = int(metadata["step"])
    asset_name = f"{stage}-step-{step:09d}.pt"
    sidecar_name = f"{stage}-step-{step:09d}.json"
    ensure_release()
    with tempfile.TemporaryDirectory(prefix="dai-state-upload-") as temp_dir:
        temp = Path(temp_dir)
        staged_checkpoint = temp / asset_name
        staged_metadata = temp / sidecar_name
        # Hard links avoid copying a ~1.2 GiB AdamW checkpoint on the hosted runner.
        try:
            os.link(checkpoint, staged_checkpoint)
        except OSError:
            shutil.copy2(checkpoint, staged_checkpoint)
        staged_metadata.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        run_gh(["release", "upload", TAG, str(staged_checkpoint), str(staged_metadata), "--clobber"])
    LOG.info(
        "Published %s at step %d/%d (%.2f GiB)",
        stage, step, int(metadata.get("total_steps", 0)), size / (1024**3),
    )
    _prune_old_stage_assets(stage)
    return metadata


def _prune_old_stage_assets(stage: str, keep: int = 2) -> None:
    try:
        names = release_asset_names()
        versions = sorted(
            (int(match.group(2)), name)
            for name in names
            if (match := ASSET_RE.match(name)) and match.group(1) == stage and match.group(3) == "pt"
        )
        for _, checkpoint_name in versions[:-keep]:
            metadata_name = checkpoint_name[:-3] + ".json"
            for name in (checkpoint_name, metadata_name):
                try:
                    run_gh(["release", "delete-asset", TAG, name, "--yes"])
                except Exception as exc:  # cleanup must not invalidate a successful checkpoint upload
                    LOG.warning("Could not prune old release asset %s: %s", name, exc)
    except Exception as exc:
        LOG.warning("Could not prune old checkpoint assets: %s", exc)


def push_export(stage: str, root: Path) -> None:
    export_dir = root / "exports" / stage
    required = {
        "model.safetensors": f"{stage}-model.safetensors",
        "config.json": f"{stage}-config.json",
        "README.md": f"{stage}-model-card.md",
        "tokenizer.json": f"{stage}-tokenizer.json",
        "tokenizer_meta.json": f"{stage}-tokenizer-meta.json",
    }
    missing = [str(export_dir / name) for name in required if not (export_dir / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing exported model file(s): " + ", ".join(missing))
    ensure_release()
    with tempfile.TemporaryDirectory(prefix="dai-export-upload-") as temp_dir:
        staged = []
        for source_name, asset_name in required.items():
            source = export_dir / source_name
            if source.stat().st_size >= MAX_ASSET_BYTES:
                raise RuntimeError(f"Export asset exceeds GitHub's per-file release size limit: {source}")
            target = Path(temp_dir) / asset_name
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
            staged.append(str(target))
        run_gh(["release", "upload", TAG, *staged, "--clobber"])
    LOG.info("Published exported model files for %s to GitHub Release '%s'", stage, TAG)



def push_evaluation(stage: str, root: Path) -> None:
    report = root / "reports" / f"{stage}_evaluation.json"
    if not report.is_file():
        raise FileNotFoundError(f"Evaluation report does not exist: {report}")
    ensure_release()
    with tempfile.TemporaryDirectory(prefix="dai-eval-upload-") as temp_dir:
        staged = Path(temp_dir) / f"{stage}-evaluation.json"
        shutil.copy2(report, staged)
        run_gh(["release", "upload", TAG, str(staged), "--clobber"])
    LOG.info("Published evaluation report for %s to GitHub Release '%s'", stage, TAG)

def status(stage: str, root: Path) -> dict:
    _, metadata = _read_checkpoint_metadata(stage, root)
    LOG.info("%s: step=%d/%d complete=%s", stage, metadata["step"], metadata["total_steps"], metadata["completed"])
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description="GitHub Release checkpoint storage for DAI-100M")
    sub = parser.add_subparsers(dest="command", required=True)
    p_pull = sub.add_parser("pull")
    p_pull.add_argument("--stage", choices=STAGES, required=True)
    p_pull.add_argument("--root", default=os.getenv("DAI_DATA_ROOT", "./runtime"))
    p_pull.add_argument("--optional", action="store_true")
    p_pull.add_argument("--require-complete", action="store_true")

    p_tok = sub.add_parser("pull-tokenizer")
    p_tok.add_argument("--root", default=os.getenv("DAI_DATA_ROOT", "./runtime"))
    p_tok.add_argument("--optional", action="store_true")

    p_push_tok = sub.add_parser("push-tokenizer")
    p_push_tok.add_argument("--root", default=os.getenv("DAI_DATA_ROOT", "./runtime"))

    p_pin = sub.add_parser("pin-datasets")
    p_pin.add_argument("--root", default=os.getenv("DAI_DATA_ROOT", "./runtime"))
    p_pin.add_argument("--config", default="configs/datasets.yaml")

    p_pull_revisions = sub.add_parser("pull-dataset-revisions")
    p_pull_revisions.add_argument("--root", default=os.getenv("DAI_DATA_ROOT", "./runtime"))
    p_pull_revisions.add_argument("--optional", action="store_true")

    p_push_revisions = sub.add_parser("push-dataset-revisions")
    p_push_revisions.add_argument("--root", default=os.getenv("DAI_DATA_ROOT", "./runtime"))

    p_push = sub.add_parser("push")
    p_push.add_argument("--stage", choices=STAGES, required=True)
    p_push.add_argument("--root", default=os.getenv("DAI_DATA_ROOT", "./runtime"))

    p_export = sub.add_parser("push-export")
    p_export.add_argument("--stage", choices=STAGES, required=True)
    p_export.add_argument("--root", default=os.getenv("DAI_DATA_ROOT", "./runtime"))

    p_eval = sub.add_parser("push-evaluation")
    p_eval.add_argument("--stage", choices=STAGES, required=True)
    p_eval.add_argument("--root", default=os.getenv("DAI_DATA_ROOT", "./runtime"))

    p_status = sub.add_parser("status")
    p_status.add_argument("--stage", choices=STAGES, required=True)
    p_status.add_argument("--root", default=os.getenv("DAI_DATA_ROOT", "./runtime"))

    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()
    try:
        if args.command == "pull":
            pull_stage(args.stage, root, required=not args.optional, require_complete=args.require_complete)
        elif args.command == "pull-tokenizer":
            pull_tokenizer(root, required=not args.optional)
        elif args.command == "push-tokenizer":
            push_tokenizer(root)
        elif args.command == "pin-datasets":
            pin_datasets(root, Path(args.config))
        elif args.command == "pull-dataset-revisions":
            ok = pull_dataset_revisions(root, required=not args.optional)
            if not ok:
                return 3
        elif args.command == "push-dataset-revisions":
            push_dataset_revisions(root)
        elif args.command == "push":
            push_stage(args.stage, root)
        elif args.command == "push-export":
            push_export(args.stage, root)
        elif args.command == "push-evaluation":
            push_evaluation(args.stage, root)
        elif args.command == "status":
            print(json.dumps(status(args.stage, root), ensure_ascii=False))
        return 0
    except Exception as exc:
        LOG.error("%s", exc)
        return 1


if __name__ == "__main__":
    logging.basicConfig(level=os.getenv("DAI_LOG_LEVEL", "INFO"), format="%(asctime)s | %(levelname)s | %(message)s")
    sys.exit(main())
