from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import scripts.github_release_state as state


def test_prepared_data_is_uploaded_in_verified_chunks_and_restored(tmp_path, monkeypatch):
    config = tmp_path / "datasets.yaml"
    config.write_text("stage1: {}\n", encoding="utf-8")

    source_root = tmp_path / "source"
    source_folder = source_root / "processed" / "stage1"
    source_folder.mkdir(parents=True)
    (source_folder / "naab.train.jsonl.gz").write_bytes(b"prepared-data-" * 31)
    (source_folder / "prepare_report.json").write_text('{"stage":"stage1"}\n', encoding="utf-8")

    assets: dict[str, bytes] = {}

    def fake_run_gh(args, *, check=True, capture=False):
        if args[:2] == ["release", "upload"]:
            file_path = Path(args[3])
            assets[file_path.name] = file_path.read_bytes()
        elif args[:2] == ["release", "delete-asset"]:
            assets.pop(args[3], None)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def fake_download(asset_name, destination):
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / asset_name
        path.write_bytes(assets[asset_name])
        return path

    monkeypatch.setattr(state, "PREPARED_CHUNK_BYTES", 17)
    monkeypatch.setattr(state, "ensure_release", lambda: None)
    monkeypatch.setattr(state, "run_gh", fake_run_gh)
    monkeypatch.setattr(state, "release_asset_names", lambda optional=False: sorted(assets))
    monkeypatch.setattr(state, "_download_asset", fake_download)

    state.push_prepared("stage1", source_root, config)
    assert "stage1-prepared-manifest.json" in assets
    assert any(name.endswith(".part") for name in assets)

    restored_root = tmp_path / "restored"
    assert state.pull_prepared("stage1", restored_root, required=True, config_path=config)
    restored_folder = restored_root / "processed" / "stage1"
    assert (restored_folder / "naab.train.jsonl.gz").read_bytes() == (source_folder / "naab.train.jsonl.gz").read_bytes()
    assert (restored_folder / "prepare_report.json").read_text(encoding="utf-8") == '{"stage":"stage1"}\n'


def test_prepared_manifest_rejects_changed_dataset_configuration(tmp_path, monkeypatch):
    config_a = tmp_path / "a.yaml"
    config_b = tmp_path / "b.yaml"
    config_a.write_text("stage1: {max_text_bytes: 100}\n", encoding="utf-8")
    config_b.write_text("stage1: {max_text_bytes: 200}\n", encoding="utf-8")

    source_root = tmp_path / "source"
    folder = source_root / "processed" / "stage1"
    folder.mkdir(parents=True)
    (folder / "prepare_report.json").write_text('{"stage":"stage1"}\n', encoding="utf-8")
    assets: dict[str, bytes] = {}

    def fake_run_gh(args, *, check=True, capture=False):
        if args[:2] == ["release", "upload"]:
            file_path = Path(args[3])
            assets[file_path.name] = file_path.read_bytes()
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def fake_download(asset_name, destination):
        path = Path(destination) / asset_name
        path.write_bytes(assets[asset_name])
        return path

    monkeypatch.setattr(state, "PREPARED_CHUNK_BYTES", 32)
    monkeypatch.setattr(state, "ensure_release", lambda: None)
    monkeypatch.setattr(state, "run_gh", fake_run_gh)
    monkeypatch.setattr(state, "release_asset_names", lambda optional=False: sorted(assets))
    monkeypatch.setattr(state, "_download_asset", fake_download)

    state.push_prepared("stage1", source_root, config_a)
    assert not state.pull_prepared("stage1", tmp_path / "restored", required=False, config_path=config_b)


def test_instruction_dataset_column_fallbacks():
    from dai.data import extract_messages

    messages = extract_messages(
        {"prompt": "Write a useful answer to this question.", "response": "This is a sufficiently detailed answer."},
        {"format": "instruction", "input_field": "inputs", "output_field": "outputs"},
    )
    assert messages == [
        {"role": "user", "content": "Write a useful answer to this question."},
        {"role": "assistant", "content": "This is a sufficiently detailed answer."},
    ]
