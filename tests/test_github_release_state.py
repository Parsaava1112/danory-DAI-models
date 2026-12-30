from scripts.github_release_state import ASSET_RE, _latest_asset


def test_checkpoint_asset_names_and_latest_selection():
    names = [
        "stage1-step-000000100.pt",
        "stage1-step-000000100.json",
        "stage1-step-000000200.pt",
        "stage1-step-000000200.json",
        "stage2-step-000000050.pt",
        "tokenizer.json",
    ]
    assert ASSET_RE.match("stage1-step-000000200.pt")
    assert _latest_asset("stage1", names) == (200, "stage1-step-000000200.pt")
    assert _latest_asset("stage2", names) == (50, "stage2-step-000000050.pt")
    assert _latest_asset("stage3", names) is None


def test_pinned_source_registry_includes_only_approved_hf_sources(tmp_path):
    import yaml
    from scripts.github_release_state import _approved_hf_sources

    config = {
        "stage1": {"sources": [
            {"name": "approved", "kind": "hf_dataset", "repo_id": "org/data", "enabled": True, "license_confirmed": True},
            {"name": "blocked", "kind": "hf_dataset", "repo_id": "org/blocked", "enabled": True, "license_confirmed": False},
            {"name": "local", "kind": "local_glob", "path": "raw/*", "enabled": True, "license_confirmed": True},
        ]},
        "stage2": {"sources": []},
    }
    path = tmp_path / "datasets.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert _approved_hf_sources(path) == [("approved", "org/data", "main")]


def test_pin_datasets_writes_immutable_commit_manifest(tmp_path, monkeypatch):
    import json
    import huggingface_hub
    from scripts.github_release_state import pin_datasets

    class FakeInfo:
        sha = "b" * 40

    class FakeHfApi:
        def __init__(self, token=None):
            self.token = token

        def dataset_info(self, repo_id, revision=None, token=None):
            assert repo_id == "org/data"
            assert revision == "main"
            return FakeInfo()

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHfApi)
    config_path = tmp_path / "datasets.yaml"
    config_path.write_text(
        "stage1:\n  sources:\n    - name: approved\n      kind: hf_dataset\n      repo_id: org/data\n      enabled: true\n      license_confirmed: true\n      revision: main\n",
        encoding="utf-8",
    )
    target = pin_datasets(tmp_path, config_path)
    manifest = json.loads(target.read_text(encoding="utf-8"))
    assert manifest["sources"]["approved"]["revision"] == "b" * 40
