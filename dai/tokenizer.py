from __future__ import annotations

import gzip
import json
import logging
from pathlib import Path
from typing import Iterator

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .data import jsonl_text_files
from .utils import data_root, load_yaml

LOG = logging.getLogger("dai.tokenizer")


def _iter_text(stage: str, limit: int) -> Iterator[str]:
    count = 0
    for path in jsonl_text_files(stage, "train"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = item.get("text", "") if isinstance(item, dict) else ""
                if isinstance(text, str) and text:
                    yield text
                    count += 1
                    if count >= limit:
                        return


def train_tokenizer(stage: str = "stage1", model_config_path: str = "configs/model.yaml") -> Path:
    cfg = load_yaml(model_config_path)
    tcfg = cfg["tokenizer"]
    vocab_size = int(tcfg["vocab_size"])
    specials = list(tcfg["special_tokens"])
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=int(tcfg.get("min_frequency", 2)),
        special_tokens=specials,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    LOG.info("Training a %d-token byte-level BPE tokenizer from %s", vocab_size, stage)
    sample_lines = int(tcfg.get("sample_lines", 500000))
    tokenizer.train_from_iterator(
        _iter_text(stage, sample_lines),
        trainer=trainer,
        length=sample_lines,
    )
    actual_vocab = tokenizer.get_vocab_size(with_added_tokens=True)
    if actual_vocab != vocab_size:
        raise RuntimeError(
            f"Tokenizer built {actual_vocab} tokens, but model config expects {vocab_size}. "
            "Increase tokenizer sample_lines or use a larger prepared stage1 corpus."
        )
    output = data_root() / "tokenizer"
    output.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output / "tokenizer.json"))
    meta = {"vocab_size": tokenizer.get_vocab_size(), "special_tokens": specials, "training_stage": stage}
    with (output / "tokenizer_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    LOG.info("Tokenizer saved: %s (vocab=%d)", output, tokenizer.get_vocab_size())
    return output


def load_tokenizer() -> Tokenizer:
    path = data_root() / "tokenizer" / "tokenizer.json"
    if not path.exists():
        raise FileNotFoundError("Tokenizer is missing. Run: python -m dai.cli tokenizer --stage stage1")
    return Tokenizer.from_file(str(path))
