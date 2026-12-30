from __future__ import annotations

import json
import logging
import math
import os
import random
import time
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils.data import DataLoader, IterableDataset

from .data import iter_jsonl_records, jsonl_text_files
from .model import DAIForCausalLM, model_from_yaml
from .tokenizer import load_tokenizer
from .utils import data_root, load_yaml, set_seed, write_json

LOG = logging.getLogger("dai.trainer")


class PretrainingStream(IterableDataset):
    def __init__(self, stage: str, tokenizer, sequence_length: int, skip_samples: int = 0):
        super().__init__()
        self.files = jsonl_text_files(stage, "train")
        self.tokenizer = tokenizer
        self.sequence_length = sequence_length
        self.skip_samples = max(0, int(skip_samples))
        self.eos_id = tokenizer.token_to_id("<|eos|>")
        if self.eos_id is None:
            raise ValueError("Tokenizer is missing <|eos|> token")

    def __iter__(self):
        emitted = 0
        while True:
            buffer: list[int] = []
            any_text = False
            for record in iter_jsonl_records(self.files):
                text = record.get("text", "")
                if not isinstance(text, str) or not text:
                    continue
                ids = self.tokenizer.encode(text, add_special_tokens=False).ids
                if not ids:
                    continue
                any_text = True
                buffer.extend(ids)
                buffer.append(self.eos_id)
                block = self.sequence_length + 1
                while len(buffer) >= block:
                    chunk = buffer[:block]
                    del buffer[:self.sequence_length]
                    emitted += 1
                    if emitted <= self.skip_samples:
                        continue
                    yield {
                        "input_ids": torch.tensor(chunk[:-1], dtype=torch.long),
                        "labels": torch.tensor(chunk[1:], dtype=torch.long),
                    }
            if not any_text:
                raise RuntimeError("Prepared dataset contains no usable text documents")
            # Drop a short tail rather than create very short batches.
            LOG.info("Pretraining data pass completed; starting next deterministic pass (samples_seen=%d)", emitted - 1)


class SFTStream(IterableDataset):
    def __init__(self, stage: str, tokenizer, sequence_length: int, skip_samples: int = 0):
        super().__init__()
        self.files = jsonl_text_files(stage, "train")
        self.tokenizer = tokenizer
        self.sequence_length = sequence_length
        self.skip_samples = max(0, int(skip_samples))
        self.special = {name: tokenizer.token_to_id(name) for name in ("<|bos|>", "<|eos|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>")}
        missing = [k for k, v in self.special.items() if v is None]
        if missing:
            raise ValueError(f"Tokenizer is missing required chat tokens: {missing}")

    def _encode_conversation(self, messages: list[dict]) -> tuple[list[int], list[int]]:
        ids: list[int] = [self.special["<|bos|>"]]
        labels: list[int] = [-100]
        role_tokens = {
            "system": self.special["<|system|>"],
            "user": self.special["<|user|>"],
            "assistant": self.special["<|assistant|>"],
        }
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "user")).lower()
            if role not in role_tokens:
                continue
            content = msg.get("content", msg.get("text", ""))
            if not isinstance(content, str) or not content.strip():
                continue
            ids.append(role_tokens[role])
            labels.append(-100)
            content_ids = self.tokenizer.encode(content.strip(), add_special_tokens=False).ids
            ids.extend(content_ids)
            if role == "assistant":
                labels.extend(content_ids)
            else:
                labels.extend([-100] * len(content_ids))
            ids.append(self.special["<|end|>"])
            labels.append(self.special["<|end|>"] if role == "assistant" else -100)
        ids.append(self.special["<|eos|>"])
        labels.append(self.special["<|eos|>"] if len(ids) > 1 else -100)
        # Keep the rightmost training window when a conversation exceeds context.
        if len(ids) > self.sequence_length + 1:
            ids = ids[-(self.sequence_length + 1):]
            labels = labels[-(self.sequence_length + 1):]
        return ids, labels

    def __iter__(self):
        emitted = 0
        while True:
            any_sample = False
            for record in iter_jsonl_records(self.files):
                messages = record.get("messages")
                if not isinstance(messages, list):
                    continue
                ids, labels = self._encode_conversation(messages)
                if len(ids) < 3 or not any(x != -100 for x in labels):
                    continue
                any_sample = True
                emitted += 1
                if emitted <= self.skip_samples:
                    continue
                # Shift tokens for next-token prediction.
                x = ids[:-1]
                y = labels[1:]
                yield {"input_ids": torch.tensor(x, dtype=torch.long), "labels": torch.tensor(y, dtype=torch.long)}
            if not any_sample:
                raise RuntimeError("No usable SFT conversations found; check message schema and dataset conversion")
            LOG.info("SFT data pass completed; starting next deterministic pass (samples_seen=%d)", emitted)


def _collate(batch: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(item["input_ids"].numel() for item in batch)
    xs, ys = [], []
    for item in batch:
        x, y = item["input_ids"], item["labels"]
        pad = max_len - x.numel()
        if pad:
            x = F.pad(x, (0, pad), value=pad_id)
            y = F.pad(y, (0, pad), value=-100)
        xs.append(x)
        ys.append(y)
    return {"input_ids": torch.stack(xs), "labels": torch.stack(ys)}


def _make_scheduler(optimizer, warmup_steps: int, total_steps: int, min_learning_rate: float):
    base_lr = float(optimizer.param_groups[0]["lr"])
    min_scale = min(1.0, max(0.0, float(min_learning_rate) / max(base_lr, 1e-12)))

    def scale(step: int) -> float:
        if step < warmup_steps:
            return max(1e-4, (step + 1) / max(1, warmup_steps))
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_scale + (1.0 - min_scale) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def _atomic_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _load_state_dict_from_previous(model: DAIForCausalLM, previous_stage: str, root: Path) -> None:
    local_ckpt = root / "checkpoints" / previous_stage / "latest.pt"
    if local_ckpt.exists():
        payload = torch.load(local_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model_state"])
        LOG.info("Initialized model weights from local %s checkpoint", previous_stage)
        return
    # Fallback to a published stage directory on Hugging Face Hub.
    repo_id = os.getenv("HF_MODEL_REPO_ID", "").strip()
    token = os.getenv("HF_TOKEN") or None
    if not repo_id:
        raise FileNotFoundError(f"Missing {local_ckpt}. Train/export {previous_stage} first or set HF_MODEL_REPO_ID.")
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    weights = hf_hub_download(repo_id=repo_id, filename=f"{previous_stage}/model.safetensors", repo_type="model", token=token)
    model.load_state_dict(load_file(weights, device="cpu"))
    LOG.info("Initialized model weights from Hub: %s/%s", repo_id, previous_stage)


def _validate_prepared_stage(stage: str, stage_cfg: dict, root: Path) -> dict:
    report_path = root / "processed" / stage / "prepare_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Missing {report_path}. Run `python -m dai.cli prepare --stage {stage}` first.")
    with report_path.open("r", encoding="utf-8") as f:
        report = json.load(f)
    sources = report.get("sources", [])
    accepted_bytes = sum(int(item.get("accepted_text_bytes", 0)) for item in sources)
    minimum = int(stage_cfg.get("min_prepared_text_bytes", 0))
    if accepted_bytes < minimum:
        raise RuntimeError(
            f"Prepared {stage} corpus is only {accepted_bytes / (1024**2):.1f} MiB of accepted text; "
            f"minimum configured threshold is {minimum / (1024**2):.1f} MiB. "
            "Add approved data sources, then rerun prepare. Training is blocked to avoid overfitting a tiny corpus."
        )
    required_languages = set(stage_cfg.get("required_languages", []))
    if required_languages:
        available = {
            str(item.get("language"))
            for item in sources
            if item.get("language") and int(item.get("accepted_text_bytes", 0)) > 0
        }
        missing = sorted(required_languages - available)
        if missing:
            raise RuntimeError(f"Stage {stage} is missing required language data: {', '.join(missing)}. Review stage1 sources and budgets.")
    source_bytes = {str(item.get("name")): int(item.get("accepted_text_bytes", 0)) for item in sources}
    for group in stage_cfg.get("required_source_groups", []):
        names = [str(name) for name in group.get("names", [])]
        group_bytes = sum(source_bytes.get(name, 0) for name in names)
        group_min = int(group.get("min_accepted_bytes", 0))
        if group_bytes < group_min:
            label = group.get("description", ", ".join(names))
            raise RuntimeError(
                f"Stage {stage} is missing required domain data: {group_bytes / (1024**2):.1f} MiB available; "
                f"need {group_min / (1024**2):.1f} MiB ({label}). Add approved source files and rerun prepare."
            )
    LOG.info("Prepared data validation passed: stage=%s accepted_text=%.2f GiB", stage, accepted_bytes / (1024**3))
    return report


def train_stage(stage: str, *, model_config_path: str = "configs/model.yaml", stage_config_path: str = "configs/stages.yaml", max_hours: float | None = None, max_steps: int | None = None) -> Path:
    root = data_root()
    all_model_cfg = load_yaml(model_config_path)
    all_stage_cfg = load_yaml(stage_config_path)["stages"]
    if stage not in all_stage_cfg:
        raise ValueError(f"Unknown stage: {stage}")
    stage_cfg = all_stage_cfg[stage]
    _validate_prepared_stage(stage, stage_cfg, root)
    tcfg = all_model_cfg["training"]
    set_seed(int(tcfg.get("seed", 42)))
    threads = max(1, min(int(tcfg.get("num_threads", 4)), os.cpu_count() or 1))
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(max(1, min(threads, 4)))
    device = torch.device("cpu")

    tokenizer = load_tokenizer()
    pad_id = tokenizer.token_to_id("<|pad|>")
    if pad_id is None:
        raise ValueError("Tokenizer does not define <|pad|>")

    model = model_from_yaml(all_model_cfg["model"]).to(device)
    actual = model.num_parameters()
    expected = int(all_model_cfg["model"].get("expected_parameters", actual))
    LOG.info("DAI-100M parameters: %s (expected target: %s)", f"{actual:,}", f"{expected:,}")
    if abs(actual - expected) > max(1000, int(expected * 0.001)):
        raise RuntimeError(f"Parameter-count guard failed: got {actual}, expected around {expected}")

    ckpt_path = root / "checkpoints" / stage / "latest.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    batch_size = max(1, int(tcfg.get("batch_size", 1)))
    grad_accum = max(1, int(tcfg.get("gradient_accumulation_steps", 1)))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(stage_cfg.get("learning_rate", tcfg["learning_rate"])),
        betas=tuple(tcfg.get("betas", [0.9, 0.95])),
        weight_decay=float(tcfg.get("weight_decay", 0.1)),
        foreach=False,
    )
    min_lr = float(stage_cfg.get("min_learning_rate", tcfg.get("min_learning_rate", 0.0)))
    schedule_total_steps = int(stage_cfg.get("total_steps", tcfg.get("total_steps", 100000)))
    warmup_steps = int(stage_cfg.get("warmup_steps", tcfg.get("warmup_steps", 500)))
    seq_len = min(int(tcfg.get("sequence_length", 512)), int(all_model_cfg["model"]["max_seq_len"]))
    training_plan = {
        "schedule_total_steps": schedule_total_steps,
        "warmup_steps": warmup_steps,
        "learning_rate": float(stage_cfg.get("learning_rate", tcfg["learning_rate"])),
        "min_learning_rate": min_lr,
        "sequence_length": seq_len,
        "batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
    }
    scheduler = _make_scheduler(optimizer, warmup_steps, schedule_total_steps, min_lr)
    start_step = 0
    data_samples_seen = 0
    objective = stage_cfg.get("objective", "causal_lm")
    target_steps = max_steps if max_steps is not None else schedule_total_steps

    if ckpt_path.exists():
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if payload.get("stage") != stage:
            raise RuntimeError(f"Checkpoint stage mismatch: expected {stage}, found {payload.get('stage')}.")
        if payload.get("objective", objective) != objective:
            raise RuntimeError(f"Checkpoint objective mismatch for {stage}; remove or archive its checkpoint before changing objective.")
        saved_plan = payload.get("training_plan")
        if saved_plan and saved_plan != training_plan:
            raise RuntimeError(
                f"Training settings differ from checkpoint for {stage}. Restore the original stage/model config "
                "or start a new run directory; do not silently resume with a changed schedule."
            )
        saved_model_cfg = payload.get("model_config")
        if saved_model_cfg:
            keys = ("vocab_size", "n_layers", "d_model", "n_heads", "d_ff", "max_seq_len", "tie_embeddings")
            mismatch = [key for key in keys if saved_model_cfg.get(key) != all_model_cfg["model"].get(key)]
            if mismatch:
                raise RuntimeError(f"Model architecture changed since checkpoint ({', '.join(mismatch)}). Start a new run directory or restore the original config.")
        model.load_state_dict(payload["model_state"])
        if payload.get("optimizer_state"):
            optimizer.load_state_dict(payload["optimizer_state"])
        if payload.get("scheduler_state"):
            scheduler.load_state_dict(payload["scheduler_state"])
            # A compact resume artifact may intentionally omit AdamW moments.
            # Restore the scheduler's exact last learning rate even when the
            # optimizer itself has been freshly initialized for this run.
            saved_lrs = payload["scheduler_state"].get("_last_lr", [])
            if saved_lrs:
                for group, saved_lr in zip(optimizer.param_groups, saved_lrs):
                    group["lr"] = float(saved_lr)
        if not payload.get("optimizer_state"):
            LOG.info("No AdamW state in the compact checkpoint; optimizer moments start fresh while model/step/scheduler are resumed.")
        start_step = int(payload.get("step", 0))
        data_samples_seen = int(payload.get("data_samples_seen", start_step * grad_accum * batch_size))
        if payload.get("torch_rng_state") is not None:
            torch.set_rng_state(payload["torch_rng_state"])
        if payload.get("python_rng_state") is not None:
            random.setstate(payload["python_rng_state"])
        LOG.info("Resuming %s at optimizer step %d", stage, start_step)
    elif stage_cfg.get("initialize_from"):
        _load_state_dict_from_previous(model, stage_cfg["initialize_from"], root)

    if objective == "sft":
        stream = SFTStream(stage, tokenizer, seq_len, skip_samples=data_samples_seen)
    else:
        stream = PretrainingStream(stage, tokenizer, seq_len, skip_samples=data_samples_seen)
    loader = DataLoader(
        stream,
        batch_size=batch_size,
        num_workers=0,
        collate_fn=lambda batch: _collate(batch, int(pad_id)),
    )
    iterator = iter(loader)

    log_every = max(1, int(tcfg.get("log_every_steps", 10)))
    save_every = max(1, int(tcfg.get("checkpoint_every_steps", 100)))
    save_interval_seconds = max(300, int(tcfg.get("checkpoint_interval_seconds", 1800)))
    max_runtime = (max_hours if max_hours is not None else float(stage_cfg.get("max_runtime_hours", 5.75))) * 3600
    stop_at = time.monotonic() + max_runtime
    log_path = root / "logs" / f"{stage}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def save(step: int, reason: str) -> None:
        payload = {
            "stage": stage,
            "step": step,
            "data_samples_seen": data_samples_seen,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict() if bool(tcfg.get("save_optimizer_state", True)) else None,
            "scheduler_state": scheduler.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "python_rng_state": random.getstate(),
            "model_config": all_model_cfg["model"],
            "training_plan": training_plan,
            "objective": objective,
        }
        _atomic_checkpoint(ckpt_path, payload)
        # Keep the small Release sidecar synchronized with the exact checkpoint.
        # Otherwise a resumed runner could upload a newer .pt file under an older
        # step number and never mark a completed stage as complete.
        write_json(
            ckpt_path.with_name("latest.json"),
            {
                "stage": stage,
                "step": int(step),
                "total_steps": int(schedule_total_steps),
                "completed": bool(int(step) >= int(schedule_total_steps)),
                "data_samples_seen": int(data_samples_seen),
                "objective": objective,
            },
        )
        LOG.info("Checkpoint saved (%s): %s (step %d/%d)", reason, ckpt_path, step, schedule_total_steps)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    step = start_step
    started = time.monotonic()
    running_loss = 0.0
    micro_steps = 0
    last_checkpoint_at = started
    LOG.info("Starting %s: objective=%s seq=%d batch=%d accumulation=%d threads=%d time_budget=%.2fh", stage, objective, seq_len, int(tcfg.get("batch_size", 1)), grad_accum, threads, max_runtime / 3600)

    while step < target_steps and time.monotonic() < stop_at:
        for _ in range(grad_accum):
            if time.monotonic() >= stop_at:
                break
            batch = next(iterator)
            x = batch["input_ids"].to(device)
            y = batch["labels"].to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
            (loss / grad_accum).backward()
            running_loss += float(loss.detach())
            micro_steps += 1
        if time.monotonic() >= stop_at:
            break
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("grad_clip_norm", 1.0)))
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        data_samples_seen += grad_accum * batch_size

        if step % log_every == 0:
            avg_loss = running_loss / max(1, micro_steps)
            elapsed = time.monotonic() - started
            record = {"stage": stage, "step": step, "data_samples_seen": data_samples_seen, "loss": avg_loss, "lr": scheduler.get_last_lr()[0], "elapsed_seconds": elapsed}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            LOG.info("step=%d loss=%.5f lr=%.7g elapsed=%.1f min", step, avg_loss, scheduler.get_last_lr()[0], elapsed / 60)
            running_loss = 0.0
            micro_steps = 0
        now = time.monotonic()
        if step % save_every == 0 or (now - last_checkpoint_at) >= save_interval_seconds:
            save(step, "periodic")
            last_checkpoint_at = time.monotonic()

    save(step, "time-budget-or-step-limit")
    LOG.info("Training segment completed: stage=%s steps=%d duration=%.2f hours", stage, step - start_step, (time.monotonic() - started) / 3600)
    return ckpt_path


def export_stage(stage: str, model_config_path: str = "configs/model.yaml") -> Path:
    root = data_root()
    checkpoint = root / "checkpoints" / stage / "latest.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = load_yaml(model_config_path)["model"]
    model = model_from_yaml(cfg)
    model.load_state_dict(payload["model_state"])
    export_dir = root / "exports" / stage
    export_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(export_dir / "model.safetensors"))
    write_json(export_dir / "config.json", cfg)
    tokenizer_dir = root / "tokenizer"
    if (tokenizer_dir / "tokenizer.json").exists():
        (export_dir / "tokenizer.json").write_bytes((tokenizer_dir / "tokenizer.json").read_bytes())
        if (tokenizer_dir / "tokenizer_meta.json").exists():
            (export_dir / "tokenizer_meta.json").write_bytes((tokenizer_dir / "tokenizer_meta.json").read_bytes())
    card = f"# DAI-100M {stage}\n\nPersian-first, English-second, CPU-trained decoder-only Transformer.\n\nParameter count: {model.num_parameters():,}.\n\nThis export is a research checkpoint; evaluate carefully before deployment.\n"
    (export_dir / "README.md").write_text(card, encoding="utf-8")
    LOG.info("Export prepared at %s", export_dir)

    repo_id = os.getenv("HF_MODEL_REPO_ID", "").strip()
    token = os.getenv("HF_TOKEN") or None
    if repo_id:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(folder_path=str(export_dir), repo_id=repo_id, repo_type="model", path_in_repo=stage, commit_message=f"Add DAI-100M {stage} export")
        LOG.info("Published %s to https://huggingface.co/%s/tree/main/%s", stage, repo_id, stage)
    else:
        LOG.warning("HF_MODEL_REPO_ID not set; export saved locally only")
    return export_dir


def evaluate_stage(stage: str, model_config_path: str = "configs/model.yaml", max_batches: int = 20) -> dict:
    root = data_root()
    ckpt_path = root / "checkpoints" / stage / "latest.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = load_yaml(model_config_path)
    model = model_from_yaml(model_cfg["model"])
    model.load_state_dict(payload["model_state"])
    model.eval()
    tokenizer = load_tokenizer()
    pad_id = tokenizer.token_to_id("<|pad|>")
    seq_len = min(int(model_cfg["training"].get("sequence_length", 512)), int(model_cfg["model"]["max_seq_len"]))
    try:
        val_files = jsonl_text_files(stage, "valid")
    except FileNotFoundError:
        LOG.warning("No validation shard is available for %s", stage)
        return {"stage": stage, "status": "no_validation_data"}
    if stage == "stage3":
        stream = SFTStream(stage, tokenizer, seq_len)
    else:
        stream = PretrainingStream(stage, tokenizer, seq_len)
    stream.files = val_files
    loader = DataLoader(stream, batch_size=1, num_workers=0, collate_fn=lambda b: _collate(b, int(pad_id)))
    losses = []
    with torch.no_grad():
        for idx, batch in enumerate(loader):
            logits = model(batch["input_ids"])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch["labels"].reshape(-1), ignore_index=-100)
            losses.append(float(loss))
            if idx + 1 >= max_batches:
                break
    mean_loss = sum(losses) / max(1, len(losses))
    result = {"stage": stage, "validation_loss": mean_loss, "validation_perplexity": math.exp(min(20.0, mean_loss)), "batches": len(losses)}
    write_json(root / "reports" / f"{stage}_evaluation.json", result)
    LOG.info("Evaluation: %s", result)
    return result
