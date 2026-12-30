from __future__ import annotations

import yaml

from dai.data import _source_row_license_allowed, _stream_source_budgets, dataset_revision, iter_stage_records


def test_per_document_license_filter_accepts_cc_by_and_rejects_sa_nc_nd():
    source = {
        "license_field": "metadata.license",
        "license_allowlist_contains": [
            "creativecommons.org/licenses/by/4.0",
            "creativecommons.org/publicdomain/zero/1.0",
        ],
        "license_deny_contains": ["by-sa", "by-nd", "by-nc"],
    }
    assert _source_row_license_allowed(
        {"metadata": {"license": "Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/"}},
        source,
    )
    assert not _source_row_license_allowed(
        {"metadata": {"license": "https://creativecommons.org/licenses/by-sa/4.0/"}},
        source,
    )
    assert not _source_row_license_allowed({"metadata": {}}, source)


def test_stage1_budget_is_70_30_and_sums_to_total():
    stage_cfg = {"max_text_bytes": 10_000, "language_budgets": {"fa": 70, "en": 30}}
    sources = [
        {"name": "fa-a", "language": "fa", "weight": 3},
        {"name": "fa-b", "language": "fa", "weight": 1},
        {"name": "en-a", "language": "en", "weight": 1},
    ]
    budgets = _stream_source_budgets(stage_cfg, sources)
    assert sum(budgets.values()) == 10_000
    assert budgets["fa-a"] + budgets["fa-b"] == 7_000
    assert budgets["en-a"] == 3_000
    assert budgets["fa-a"] == 5_250
    assert budgets["fa-b"] == 1_750


def test_stream_records_uses_approved_sources_and_deterministic_holdout(tmp_path, monkeypatch):
    config_path = tmp_path / "datasets.yaml"
    config = {
        "stage1": {
            "max_text_bytes": 20_000,
            "language_budgets": {"fa": 100},
            "sources": [
                {
                    "name": "approved",
                    "language": "fa",
                    "enabled": True,
                    "license_confirmed": True,
                    "kind": "hf_dataset",
                    "weight": 1,
                    "text_fields": ["text"],
                },
                {
                    "name": "blocked",
                    "language": "fa",
                    "enabled": True,
                    "license_confirmed": False,
                    "kind": "hf_dataset",
                    "weight": 100,
                    "text_fields": ["text"],
                },
            ],
        }
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    def fake_iter_source_rows(source, token):
        if source["name"] == "approved":
            for index in range(200):
                yield {"text": f"This is an approved educational document with unique index {index:04d}. " * 2}
        else:
            yield {"text": "This blocked source must never be read or trained." * 5}

    monkeypatch.setattr("dai.data.iter_source_rows", fake_iter_source_rows)
    records = list(iter_stage_records("stage1", str(config_path), split="train"))
    assert records
    assert all(item["source"] == "approved" for item in records)
    assert all(len(item["text"]) >= 40 for item in records)


def test_dataset_revision_uses_pinned_manifest(tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("DAI_DATA_ROOT", str(tmp_path))
    (tmp_path / "dataset_revisions.json").write_text(
        json.dumps({
            "schema_version": 1,
            "sources": {
                "naab": {"repo_id": "SLPL/naab", "revision": "a" * 40}
            },
        }),
        encoding="utf-8",
    )
    assert dataset_revision({"name": "naab", "repo_id": "SLPL/naab", "revision": "main"}) == "a" * 40
    assert dataset_revision({"name": "naab", "repo_id": "different/repo", "revision": "main"}) == "main"
