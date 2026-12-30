from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Unit tests exercise local policy logic only. The actual GitHub workflow installs
# `datasets`; provide a tiny import stub when running this test suite offline.
if importlib.util.find_spec("datasets") is None:
    datasets_stub = ModuleType("datasets")

    def _unexpected_dataset_load(*args, **kwargs):
        raise RuntimeError("Hugging Face datasets are not installed in this local unit-test environment")

    datasets_stub.load_dataset = _unexpected_dataset_load
    sys.modules["datasets"] = datasets_stub
