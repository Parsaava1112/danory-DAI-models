from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
from pathlib import Path

import torch

from .data import inspect_stage, prepare_stage
from .inference import chat
from .model import model_from_yaml
from .tokenizer import train_tokenizer
from .trainer import evaluate_stage, export_stage, train_stage
from .utils import data_root, load_yaml, setup_logging


def preflight(model_config_path: str) -> None:
    cfg = load_yaml(model_config_path)
    root = data_root()
    usage = shutil.disk_usage(root)
    free_gb = usage.free / (1024**3)
    cpu_count = os.cpu_count() or 1
    ram_gb = 0.0
    try:
        import psutil  # optional
        ram_gb = psutil.virtual_memory().total / (1024**3)
    except Exception:
        pass
    print("DAI-100M PREFLIGHT")
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CPU logical cores: {cpu_count}")
    print(f"RAM: {ram_gb:.1f} GiB (install psutil to detect)")
    print(f"Runtime directory: {root}")
    print(f"Free disk: {free_gb:.1f} GiB")
    print(f"CUDA available (will not be used): {torch.cuda.is_available()}")
    print(f"Expected model parameters: {cfg['model']['expected_parameters']:,}")
    if free_gb < 60:
        print("WARNING: less than 60 GiB free. Full dataset staging and checkpoints may run out of disk.")
    if cpu_count < 4:
        print("WARNING: fewer than 4 logical CPU cores. Training will be very slow.")
    if ram_gb and ram_gb < 16:
        print("WARNING: less than 16 GiB RAM. Reduce sequence_length and batch_size.")
    required = ["datasets", "huggingface_hub", "tokenizers", "yaml", "safetensors"]
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        raise SystemExit(f"Missing packages: {', '.join(missing)}. Run pip install -r requirements.txt")


def smoke_test(model_config_path: str) -> None:
    cfg = load_yaml(model_config_path)["model"].copy()
    torch.set_num_threads(4)
    model = model_from_yaml(cfg)
    count = model.num_parameters()
    expected = int(cfg["expected_parameters"])
    assert abs(count - expected) < 1000, (count, expected)
    sample = torch.randint(0, int(cfg["vocab_size"]), (1, 32), dtype=torch.long)
    logits = model(sample)
    assert logits.shape == (1, 32, int(cfg["vocab_size"])), logits.shape
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), sample[:, 1:].reshape(-1))
    loss.backward()
    print(f"SMOKE TEST PASSED | parameters={count:,} | output={tuple(logits.shape)} | loss={loss.item():.4f}")


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(prog="dai", description="DAI-100M Persian-first CPU training toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("preflight", help="Check Python, CPU and disk")
    sub.add_parser("smoke-test", help="Run a small CPU forward/backward test")

    p_inspect = sub.add_parser("inspect", help="Check access and schema for approved dataset sources")
    p_inspect.add_argument("--stage", required=True, choices=["stage1", "stage2", "stage3"])
    p_inspect.add_argument("--datasets-config", default="configs/datasets.yaml")
    p_inspect.add_argument("--max-rows", type=int, default=2)

    p_prepare = sub.add_parser("prepare", help="Prepare a dataset stage")
    p_prepare.add_argument("--stage", required=True, choices=["stage1", "stage2", "stage3"])
    p_prepare.add_argument("--datasets-config", default="configs/datasets.yaml")

    p_tok = sub.add_parser("tokenizer", help="Train the shared Persian/English tokenizer")
    p_tok.add_argument("--stage", default="stage1", choices=["stage1"])

    p_train = sub.add_parser("train", help="Train or resume one 6-hour segment")
    p_train.add_argument("--stage", required=True, choices=["stage1", "stage2", "stage3"])
    p_train.add_argument("--max-hours", type=float, default=5.75)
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
        preflight("configs/model.yaml")
    elif args.command == "smoke-test":
        smoke_test("configs/model.yaml")
    elif args.command == "inspect":
        report = inspect_stage(args.stage, args.datasets_config, max_rows=args.max_rows)
        if report.get("failures"):
            raise SystemExit(f"Source inspection found {len(report['failures'])} failure(s); read reports/{args.stage}_source_inspection.json")
    elif args.command == "prepare":
        report = prepare_stage(args.stage, args.datasets_config)
        if not report.get("sources"):
            raise SystemExit("No source was prepared. Review license_confirmed flags and HF access in configs/datasets.yaml.")
    elif args.command == "tokenizer":
        train_tokenizer(args.stage)
    elif args.command == "train":
        if args.max_hours <= 0 or args.max_hours > 5.8:
            raise SystemExit("--max-hours must be > 0 and <= 5.8 to leave a safety margin before the GitHub 6-hour limit.")
        train_stage(args.stage, max_hours=args.max_hours, max_steps=args.max_steps)
    elif args.command == "evaluate":
        evaluate_stage(args.stage, max_batches=args.max_batches)
    elif args.command == "export":
        export_stage(args.stage)
    elif args.command == "chat":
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
