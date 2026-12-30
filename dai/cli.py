from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
from pathlib import Path

import torch

from .model import model_from_yaml
from .utils import data_root, load_yaml, setup_logging


def preflight(model_config_path: str, datasets_config_path: str = "configs/datasets.yaml") -> None:
    cfg = load_yaml(model_config_path)
    dataset_cfg = load_yaml(datasets_config_path)
    root = data_root()
    usage = shutil.disk_usage(root)
    free_gb = usage.free / (1024**3)
    cpu_count = os.cpu_count() or 1
    ram_gb = 0.0
    try:
        import psutil
        ram_gb = psutil.virtual_memory().total / (1024**3)
    except Exception:
        pass

    print("DAI-100M PREFLIGHT", flush=True)
    print(f"Python: {sys.version.split()[0]}", flush=True)
    print(f"PyTorch: {torch.__version__}", flush=True)
    print(f"CPU logical cores: {cpu_count}", flush=True)
    print(f"RAM: {ram_gb:.1f} GiB (0 means unavailable)", flush=True)
    print(f"Runtime directory: {root}", flush=True)
    print(f"Free disk: {free_gb:.1f} GiB", flush=True)
    print(f"CUDA available (DAI uses CPU only): {torch.cuda.is_available()}", flush=True)
    print(f"Expected model parameters: {cfg['model']['expected_parameters']:,}", flush=True)

    required = ["datasets", "huggingface_hub", "tokenizers", "yaml", "safetensors", "psutil"]
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        raise SystemExit(f"Missing packages: {', '.join(missing)}. Run `pip install -r requirements.txt`.")
    if free_gb < 4.0:
        raise SystemExit(
            f"Runner has only {free_gb:.1f} GiB free. At least 4 GiB is required before data restore/training. "
            "Use a runner with more disk or reduce max_text_bytes in configs/datasets.yaml."
        )
    if cpu_count < 2:
        raise SystemExit("At least 2 logical CPU cores are required for this training configuration.")

    enabled_sources = [
        source
        for stage_cfg in dataset_cfg.values() if isinstance(stage_cfg, dict)
        for source in stage_cfg.get("sources", [])
        if source.get("enabled", True) and source.get("license_confirmed", False)
    ]
    if not enabled_sources:
        raise SystemExit("No enabled, license-confirmed dataset sources are configured.")
    gated_enabled = [source["name"] for source in enabled_sources if source.get("gated", False)]
    if gated_enabled and not os.getenv("HF_TOKEN"):
        raise SystemExit(
            "HF_TOKEN is required for enabled gated datasets: " + ", ".join(gated_enabled) +
            ". Add a Hugging Face read token as the HF_TOKEN GitHub Actions secret, or disable those sources."
        )
    if os.getenv("HF_MODEL_REPO_ID", "").strip() and not os.getenv("HF_TOKEN"):
        raise SystemExit("HF_MODEL_REPO_ID is set, but HF_TOKEN is empty. Add a token with write access to that model repository, or clear the variable.")
    print("Preflight passed.", flush=True)


def smoke_test(model_config_path: str) -> None:
    cfg = load_yaml(model_config_path)["model"].copy()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    model = model_from_yaml(cfg)
    count = model.num_parameters()
    expected = int(cfg["expected_parameters"])
    assert abs(count - expected) < 1000, (count, expected)
    sample = torch.randint(0, int(cfg["vocab_size"]), (1, 32), dtype=torch.long)
    logits = model(sample)
    assert logits.shape == (1, 32, int(cfg["vocab_size"])), logits.shape
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), sample[:, 1:].reshape(-1))
    loss.backward()
    print(f"SMOKE TEST PASSED | parameters={count:,} | output={tuple(logits.shape)} | loss={loss.item():.4f}", flush=True)


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(prog="dai", description="DAI-100M Persian-first CPU training toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    p_preflight = sub.add_parser("preflight", help="Check Python, dependencies, CPU, RAM and disk")
    p_preflight.add_argument("--datasets-config", default="configs/datasets.yaml")
    sub.add_parser("smoke-test", help="Run a small CPU forward/backward test")

    p_inspect = sub.add_parser("inspect", help="Check access and schema for configured dataset sources")
    p_inspect.add_argument("--stage", required=True, choices=["stage1", "stage2", "stage3"])
    p_inspect.add_argument("--datasets-config", default="configs/datasets.yaml")
    p_inspect.add_argument("--max-rows", type=int, default=2)

    p_prepare = sub.add_parser("prepare", help="Stream, clean, deduplicate and shard a dataset stage")
    p_prepare.add_argument("--stage", required=True, choices=["stage1", "stage2", "stage3"])
    p_prepare.add_argument("--datasets-config", default="configs/datasets.yaml")

    p_tok = sub.add_parser("tokenizer", help="Train the shared Persian/English tokenizer")
    p_tok.add_argument("--stage", default="stage1", choices=["stage1"])

    p_train = sub.add_parser("train", help="Train or resume one CPU training segment")
    p_train.add_argument("--stage", required=True, choices=["stage1", "stage2", "stage3"])
    p_train.add_argument("--max-hours", type=float, default=4.5)
    p_train.add_argument("--max-steps", type=int, default=None)

    p_eval = sub.add_parser("evaluate", help="Evaluate on the held-out validation shard")
    p_eval.add_argument("--stage", required=True, choices=["stage1", "stage2", "stage3"])
    p_eval.add_argument("--max-batches", type=int, default=20)

    p_export = sub.add_parser("export", help="Export stage weights and optionally publish to HF Hub")
    p_export.add_argument("--stage", required=True, choices=["stage1", "stage2", "stage3"])

    p_chat = sub.add_parser("chat", help="Generate one response from a trained DAI checkpoint")
    p_chat.add_argument("--stage", default="stage3", choices=["stage3"])
    p_chat.add_argument("--prompt", required=True)
    p_chat.add_argument("--max-new-tokens", type=int, default=128)
    p_chat.add_argument("--temperature", type=float, default=0.0)
    p_chat.add_argument("--top-k", type=int, default=40)

    args = parser.parse_args()
    if args.command == "preflight":
        preflight("configs/model.yaml", args.datasets_config)
    elif args.command == "smoke-test":
        smoke_test("configs/model.yaml")
    elif args.command == "inspect":
        from .data import inspect_stage
        report = inspect_stage(args.stage, args.datasets_config, max_rows=args.max_rows)
        if report.get("failures"):
            raise SystemExit(f"Source inspection found {len(report['failures'])} failure(s); see runtime/reports/{args.stage}_source_inspection.json")
    elif args.command == "prepare":
        from .data import prepare_stage
        report = prepare_stage(args.stage, args.datasets_config)
        if not report.get("sources"):
            raise SystemExit("No source was prepared. Review enabled/license_confirmed flags and HF access.")
    elif args.command == "tokenizer":
        from .tokenizer import train_tokenizer
        train_tokenizer(args.stage)
    elif args.command == "train":
        from .trainer import train_stage
        if args.max_hours <= 0 or args.max_hours > 5.0:
            raise SystemExit("--max-hours must be > 0 and <= 5.0 to leave time for checkpoint upload and workflow continuation.")
        train_stage(args.stage, max_hours=args.max_hours, max_steps=args.max_steps)
    elif args.command == "evaluate":
        from .trainer import evaluate_stage
        evaluate_stage(args.stage, max_batches=args.max_batches)
    elif args.command == "export":
        from .trainer import export_stage
        export_stage(args.stage)
    elif args.command == "chat":
        from .inference import chat
        answer = chat(
            args.prompt,
            stage=args.stage,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print(answer)


if __name__ == "__main__":
    main()
