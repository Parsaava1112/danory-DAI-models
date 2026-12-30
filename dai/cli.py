from __future__ import annotations

import argparse

from .utils import setup_logging


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(prog="dai", description="DAI-100M Persian-first CPU training toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Inspect configured dataset sources")
    p_inspect.add_argument("--stage", required=True, choices=["stage1", "stage2", "stage3"])
    p_inspect.add_argument("--datasets-config", default="configs/datasets.yaml")
    p_inspect.add_argument("--max-rows", type=int, default=2)

    p_prepare = sub.add_parser("prepare", help="Stream and prepare one dataset stage")
    p_prepare.add_argument("--stage", required=True, choices=["stage1", "stage2", "stage3"])
    p_prepare.add_argument("--datasets-config", default="configs/datasets.yaml")

    p_tok = sub.add_parser("tokenizer", help="Train the shared tokenizer")
    p_tok.add_argument("--stage", default="stage1", choices=["stage1"])

    p_train = sub.add_parser("train", help="Train or resume one stage")
    p_train.add_argument("--stage", required=True, choices=["stage1", "stage2", "stage3"])
    p_train.add_argument("--max-hours", type=float, default=4.5)
    p_train.add_argument("--max-steps", type=int, default=None)

    p_eval = sub.add_parser("evaluate", help="Evaluate a saved checkpoint")
    p_eval.add_argument("--stage", required=True, choices=["stage1", "stage2", "stage3"])
    p_eval.add_argument("--max-batches", type=int, default=20)

    p_export = sub.add_parser("export", help="Export model weights")
    p_export.add_argument("--stage", required=True, choices=["stage1", "stage2", "stage3"])

    p_chat = sub.add_parser("chat", help="Generate a response from a trained checkpoint")
    p_chat.add_argument("--stage", default="stage3", choices=["stage1", "stage2", "stage3"])
    p_chat.add_argument("--prompt", required=True)
    p_chat.add_argument("--max-new-tokens", type=int, default=128)
    p_chat.add_argument("--temperature", type=float, default=0.0)
    p_chat.add_argument("--top-k", type=int, default=40)

    args = parser.parse_args()
    if args.command == "inspect":
        from .data import inspect_stage
        report = inspect_stage(args.stage, args.datasets_config, max_rows=args.max_rows)
        if report.get("failures"):
            raise SystemExit(f"Source inspection found {len(report['failures'])} failure(s).")
    elif args.command == "prepare":
        from .data import prepare_stage
        report = prepare_stage(args.stage, args.datasets_config)
        if not report.get("sources"):
            raise SystemExit("No source was prepared. Review enabled/license_confirmed settings and data access.")
    elif args.command == "tokenizer":
        from .tokenizer import train_tokenizer
        train_tokenizer(args.stage)
    elif args.command == "train":
        from .trainer import train_stage
        if args.max_hours <= 0:
            raise SystemExit("--max-hours must be greater than zero.")
        train_stage(args.stage, max_hours=args.max_hours, max_steps=args.max_steps)
    elif args.command == "evaluate":
        from .trainer import evaluate_stage
        evaluate_stage(args.stage, max_batches=args.max_batches)
    elif args.command == "export":
        from .trainer import export_stage
        export_stage(args.stage)
    elif args.command == "chat":
        from .inference import chat
        print(chat(
            args.prompt,
            stage=args.stage,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        ))


if __name__ == "__main__":
    main()
