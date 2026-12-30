from __future__ import annotations

import os
from pathlib import Path

import torch

from .model import model_from_yaml
from .tokenizer import load_tokenizer
from .utils import data_root, load_yaml


def chat(
    prompt: str,
    *,
    stage: str = "stage3",
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_k: int = 40,
    model_config_path: str = "configs/model.yaml",
) -> str:
    """Generate one assistant response from a trained DAI stage-3 checkpoint."""
    if not prompt.strip():
        raise ValueError("Prompt must not be empty")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if temperature < 0:
        raise ValueError("temperature cannot be negative")

    root = data_root()
    checkpoint = root / "checkpoints" / stage / "latest.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    cfg = load_yaml(model_config_path)
    threads = max(1, int(cfg["training"].get("num_threads", os.cpu_count() or 1)))
    torch.set_num_threads(threads)
    model = model_from_yaml(cfg["model"]).to(torch.device("cpu"))
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state"])
    model.eval()

    tokenizer = load_tokenizer()
    special_names = ("<|bos|>", "<|user|>", "<|assistant|>", "<|end|>", "<|eos|>")
    special = {name: tokenizer.token_to_id(name) for name in special_names}
    missing = [name for name, token_id in special.items() if token_id is None]
    if missing:
        raise RuntimeError(f"Tokenizer is missing chat tokens: {missing}")

    prompt_ids = tokenizer.encode(prompt.strip(), add_special_tokens=False).ids
    ids = [
        int(special["<|bos|>"]),
        int(special["<|user|>"]),
        *prompt_ids,
        int(special["<|end|>"]),
        int(special["<|assistant|>"]),
    ]
    generated: list[int] = []
    stop_ids = {int(special["<|end|>"]), int(special["<|eos|>"])}
    max_context = int(cfg["model"]["max_seq_len"])

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            context = torch.tensor([ids[-max_context:]], dtype=torch.long)
            next_logits = model(context)[0, -1, :]
            if temperature <= 0:
                next_id = int(torch.argmax(next_logits).item())
            else:
                logits = next_logits / max(temperature, 1e-5)
                if top_k > 0 and top_k < logits.numel():
                    values, _ = torch.topk(logits, top_k)
                    cutoff = values[-1]
                    logits = logits.masked_fill(logits < cutoff, float("-inf"))
                probabilities = torch.softmax(logits, dim=-1)
                next_id = int(torch.multinomial(probabilities, num_samples=1).item())
            if next_id in stop_ids:
                break
            ids.append(next_id)
            generated.append(next_id)

    return tokenizer.decode(generated, skip_special_tokens=True).strip()
