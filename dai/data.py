from __future__ import annotations

import glob
import gzip
from html.parser import HTMLParser
import hashlib
import json
import logging
import os
import re
import sqlite3
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterable, Iterator

from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_url

from .utils import clean_document, data_root, load_yaml, normalize_persian, write_json

LOG = logging.getLogger("dai.data")


def _clean_message(value: str) -> str:
    value = re.sub(r"<[^>]{1,500}>", " ", value)
    value = re.sub(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", " [EMAIL] ", value)
    value = re.sub(r"https?://\S+|www\.\S+", " [URL] ", value, flags=re.I)
    value = re.sub(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)", " [PHONE] ", value)
    value = normalize_persian(value)
    return value if len(value) >= 2 else ""


def _get_nested(row: dict[str, Any], key: str) -> Any:
    value: Any = row
    for part in key.split("."):
        if isinstance(value, dict):
            value = value.get(part)
        else:
            return None
    return value


def _flatten(value: Any) -> list[str]:
    out: list[str] = []
    if isinstance(value, str):
        if value.strip():
            out.append(value.strip())
    elif isinstance(value, dict):
        ignored = {
            "author", "name", "url", "src", "date", "id", "platform", "type",
            "texttype", "major", "minor", "subminor", "original", "metadata",
        }
        for key, child in value.items():
            if str(key).lower() not in ignored:
                out.extend(_flatten(child))
    elif isinstance(value, (list, tuple)):
        for child in value:
            out.extend(_flatten(child))
    return out


class _PlainTextHTMLParser(HTMLParser):
    """Extract readable HTML text while ignoring script/style/svg content."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        if tag in {"script", "style", "noscript", "svg"}:
            self._skip_depth += 1
        elif tag in {"p", "div", "br", "li", "h1", "h2", "h3", "tr"} and not self._skip_depth:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"script", "style", "noscript", "svg"} and self._skip_depth:
            self._skip_depth -= 1
        elif tag in {"p", "div", "li", "h1", "h2", "h3", "tr"} and not self._skip_depth:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth and data.strip():
            self.parts.append(data.strip())


def _xml_local_name(tag: Any) -> str:
    return tag.rsplit("}", 1)[-1].lower() if isinstance(tag, str) else ""


def extract_messages(row: dict[str, Any], source: dict[str, Any]) -> list[dict[str, str]]:
    """Convert supported instruction/chat dataset schemas to role/content messages."""
    fmt = source.get("format", "text")
    if fmt in {"messages", "conversations"}:
        raw_messages = row.get(source.get("messages_field", "messages"), [])
        messages: list[dict[str, str]] = []
        if isinstance(raw_messages, dict):
            raw_messages = raw_messages.get("messages", [])
        if isinstance(raw_messages, list):
            for msg in raw_messages:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role", msg.get("from", msg.get("speaker", "user")))).lower()
                role = {"human": "user", "gpt": "assistant", "bot": "assistant"}.get(role, role)
                content = msg.get("content", msg.get("text", msg.get("value", "")))
                if role not in {"system", "user", "assistant"} or not isinstance(content, str):
                    continue
                content = _clean_message(content)
                if content:
                    messages.append({"role": role, "content": content})
        return messages

    if fmt == "instruction":
        input_fields = source.get("input_fields", [source.get("input_field", "input")])
        output_fields = source.get("output_fields", [source.get("output_field", "output")])
        if isinstance(input_fields, str):
            input_fields = [input_fields]
        if isinstance(output_fields, str):
            output_fields = [output_fields]
        prompt_values = [row.get("instruction", "")]
        prompt_values.extend(row.get(str(field), "") for field in input_fields)
        answer_value = next((row.get(str(field)) for field in output_fields if row.get(str(field)) not in (None, "")), None)
        # Dataset collections use several equivalent names for prompt/response columns.
        if not any(value is not None and str(value).strip() for value in prompt_values):
            prompt_values.extend(row.get(field, "") for field in ("prompt", "question", "query"))
        if answer_value in (None, ""):
            answer_value = next((row.get(field) for field in ("response", "answer", "completion", "target") if row.get(field) not in (None, "")), "")
        prompt_parts = [str(value).strip() for value in prompt_values if value is not None and str(value).strip()]
        prompt = _clean_message("\n\n".join(prompt_parts)) if prompt_parts else ""
        answer = _clean_message(str(answer_value)) if answer_value is not None and str(answer_value).strip() else ""
        if prompt and answer:
            return [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    return []


def extract_text(row: dict[str, Any], source: dict[str, Any]) -> str:
    fmt = source.get("format", "text")
    if fmt in {"messages", "conversations", "instruction"}:
        return "\n".join(f"{m['role']}: {m['content']}" for m in extract_messages(row, source))

    fields = source.get("text_fields", ["text", "content"])
    values: list[str] = []
    for field in fields:
        value = _get_nested(row, str(field))
        if value is not None:
            values.extend(_flatten(value))
    if source.get("extract_nested_content"):
        for key in source.get("nested_fields", ["content", "comments", "qa", "tags"]):
            values.extend(_flatten(_get_nested(row, str(key))))
    if not values:
        for key in ("text", "content", "body", "article", "abstract", "question", "answer"):
            values.extend(_flatten(row.get(key)))

    unique: list[str] = []
    seen: set[str] = set()
    for value in values:
        value = value.strip()
        if value and value not in seen:
            unique.append(value)
            seen.add(value)
    return "\n\n".join(unique)


def _source_row_license_allowed(row: dict[str, Any], source: dict[str, Any]) -> bool:
    """Apply optional per-record license allow/deny lists."""
    license_field = source.get("license_field")
    allowlist = [str(x).lower() for x in source.get("license_allowlist_contains", [])]
    denylist = [str(x).lower() for x in source.get("license_deny_contains", [])]
    if not license_field and not allowlist and not denylist:
        return True
    raw = _get_nested(row, str(license_field)) if license_field else None
    value = str(raw or "").strip().lower()
    if not value:
        return not bool(source.get("require_license_metadata", False)) and not bool(allowlist)
    if any(term in value for term in denylist):
        return False
    if allowlist and not any(term in value for term in allowlist):
        return False
    return True


def dataset_revision(source: dict[str, Any]) -> str:
    """Return the pinned immutable revision if it matches the configured dataset."""
    fallback = str(source.get("revision") or "main")
    manifest_path = data_root() / "dataset_revisions.json"
    if not manifest_path.is_file():
        return fallback
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entry = manifest.get("sources", {}).get(str(source.get("name", "")), {})
        if entry.get("repo_id") == source.get("repo_id") and entry.get("revision"):
            return str(entry["revision"])
    except (OSError, json.JSONDecodeError, AttributeError, TypeError):
        LOG.warning("Could not read dataset revision manifest; falling back to %s", fallback)
    return fallback


def _hf_file_urls(
    repo_id: str,
    suffix: str | list[str],
    directories: list[str] | None,
    token: str | None,
    revision: str = "main",
) -> list[str]:
    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=revision)
    suffixes = [suffix] if isinstance(suffix, str) else list(suffix)
    dirs = tuple(str(x).strip("/") for x in (directories or []) if str(x).strip("/"))
    selected: list[str] = []
    for name in files:
        low = name.lower()
        if not any(low.endswith(item.lower()) for item in suffixes):
            continue
        if dirs and not any(name.startswith(directory + "/") for directory in dirs):
            continue
        selected.append(hf_hub_url(repo_id=repo_id, filename=name, repo_type="dataset", revision=revision))
    if not selected:
        raise RuntimeError(
            f"No files matching {suffixes} found in dataset {repo_id}@{revision}; check repository path, format and access."
        )
    return selected


def _iter_local_files(pattern: str) -> Iterator[dict[str, Any]]:
    paths = sorted(glob.glob(pattern, recursive=True))
    files = [Path(path) for path in paths if Path(path).is_file()]
    if not files:
        raise FileNotFoundError(f"No local dataset files matched: {pattern}")

    for p in files:
        lower_name = p.name.lower()
        if lower_name.endswith((".txt", ".txt.gz", ".md", ".md.gz")):
            opener = gzip.open if lower_name.endswith(".gz") else open
            with opener(p, "rt", encoding="utf-8", errors="replace") as handle:
                chunk: list[str] = []
                chars = 0
                for line in handle:
                    chunk.append(line)
                    chars += len(line)
                    if chars >= 128_000:
                        yield {"text": "".join(chunk)}
                        chunk, chars = [], 0
                if chunk:
                    yield {"text": "".join(chunk)}
        elif lower_name.endswith((".jsonl", ".jsonl.gz")):
            opener = gzip.open if lower_name.endswith(".gz") else open
            with opener(p, "rt", encoding="utf-8", errors="replace") as handle:
                for line_number, line in enumerate(handle, 1):
                    try:
                        value = json.loads(line)
                    except json.JSONDecodeError:
                        LOG.warning("Skipping invalid JSONL record %s:%d", p, line_number)
                        continue
                    if isinstance(value, dict):
                        yield value
        elif p.suffix.lower() == ".json":
            with p.open("r", encoding="utf-8", errors="replace") as handle:
                try:
                    value = json.load(handle)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"Invalid JSON dataset file: {p}") from exc
            if isinstance(value, list):
                yield from (item for item in value if isinstance(item, dict))
            elif isinstance(value, dict):
                yield value
        elif p.suffix.lower() == ".parquet":
            dataset = load_dataset("parquet", data_files=str(p), split="train", streaming=True)
            yield from dataset
        elif lower_name.endswith((".xml", ".xml.gz", ".nxml", ".nxml.gz")):
            opener = gzip.open if lower_name.endswith(".gz") else open
            with opener(p, "rb") as handle:
                for _, element in ET.iterparse(handle, events=("end",)):
                    tag = _xml_local_name(element.tag)
                    if tag in {"article-title", "p"}:
                        value = " ".join(part.strip() for part in element.itertext() if part and part.strip())
                        if value:
                            yield {"text": value}
                        element.clear()
                    elif tag in {"abstract", "article"}:
                        element.clear()
        elif p.suffix.lower() in {".html", ".htm"}:
            parser = _PlainTextHTMLParser()
            with p.open("r", encoding="utf-8", errors="replace") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), ""):
                    parser.feed(chunk)
            parser.close()
            value = " ".join(parser.parts)
            if value.strip():
                yield {"text": value}
        elif p.suffix.lower() == ".pdf":
            try:
                import fitz
            except ImportError as exc:
                raise RuntimeError("PDF sources require PyMuPDF. Reinstall dependencies from requirements.txt.") from exc
            with fitz.open(p) as pdf:
                for page in pdf:
                    value = page.get_text("text")
                    if value.strip():
                        yield {"text": value}
        else:
            LOG.debug("Ignoring unsupported local file: %s", p)


def iter_source_rows(source: dict[str, Any], token: str | None) -> Iterable[dict[str, Any]]:
    kind = str(source["kind"])
    repo_id = str(source.get("repo_id", ""))
    revision = dataset_revision(source) if repo_id else "main"

    if kind == "hf_dataset":
        kwargs: dict[str, Any] = {
            "split": source.get("split", "train"),
            "streaming": True,
            "token": token,
            "revision": revision,
        }
        if source.get("config"):
            kwargs["name"] = source["config"]
        return load_dataset(repo_id, **kwargs)

    if kind == "hf_text_glob":
        api = HfApi(token=token)
        names = api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=revision)
        prefix = str(source.get("path_prefix", "data/train-"))
        suffix = str(source.get("file_suffix", ".txt"))
        urls = [
            hf_hub_url(repo_id=repo_id, filename=name, repo_type="dataset", revision=revision)
            for name in names if name.startswith(prefix) and name.endswith(suffix)
        ]
        if not urls:
            raise RuntimeError(f"No text shards matching {prefix}*{suffix} found in {repo_id}@{revision}")
        return load_dataset("text", data_files={"train": urls}, split="train", streaming=True, token=token)

    if kind in {"hf_json_glob", "hf_parquet_glob"}:
        default_suffix = [".jsonl.gz", ".jsonl", ".json.gz", ".json"] if kind == "hf_json_glob" else [".parquet"]
        suffixes = source.get("file_suffixes", source.get("file_suffix", default_suffix))
        urls = _hf_file_urls(repo_id, suffixes, source.get("directories"), token, revision=revision)
        loader = "json" if kind == "hf_json_glob" else "parquet"
        return load_dataset(
            loader,
            data_files={"train": urls},
            split="train",
            streaming=True,
            token=token,
        )

    if kind == "local_glob":
        root = data_root()
        pattern = str(source["path"])
        if not Path(pattern).is_absolute():
            pattern = str(root / pattern)
        return _iter_local_files(pattern)

    raise ValueError(f"Unsupported dataset source kind: {kind}")


def _eligible_sources(stage_cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    eligible: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for source in stage_cfg.get("sources", []):
        name = str(source.get("name", "unnamed-source"))
        if not source.get("enabled", True):
            skipped.append({"name": name, "reason": "disabled in dataset configuration"})
        elif not source.get("license_confirmed", False):
            skipped.append({"name": name, "reason": "license_confirmed=false; source is blocked pending review"})
        else:
            eligible.append(dict(source))
    return eligible, skipped


def _stream_source_budgets(stage_cfg: dict[str, Any], sources: list[dict[str, Any]]) -> dict[str, int]:
    """Allocate byte limits among enabled sources, respecting language percentages."""
    total = max(0, int(stage_cfg.get("max_text_bytes", 10 * 1024**3)))
    budgets: dict[str, int] = {str(source["name"]): 0 for source in sources}
    language_budgets = stage_cfg.get("language_budgets") or {}

    if language_budgets:
        language_items = list(language_budgets.items())
        for language, percentage in language_items:
            group = [source for source in sources if source.get("language") == language]
            if not group:
                continue
            group_total = int(total * float(percentage) / 100.0)
            weight_sum = sum(max(0.0, float(source.get("weight", 1))) for source in group) or 1.0
            allocated = 0
            for source_index, source in enumerate(group):
                weight = max(0.0, float(source.get("weight", 1)))
                if source_index == len(group) - 1:
                    amount = group_total - allocated
                else:
                    amount = int(group_total * weight / weight_sum)
                budgets[str(source["name"])] = max(0, amount)
                allocated += amount
        return budgets

    weight_sum = sum(max(0.0, float(source.get("weight", 1))) for source in sources) or 1.0
    allocated = 0
    for index, source in enumerate(sources):
        if index == len(sources) - 1:
            amount = total - allocated
        else:
            amount = int(total * max(0.0, float(source.get("weight", 1))) / weight_sum)
        budgets[str(source["name"])] = max(0, amount)
        allocated += amount
    return budgets


def _make_record(stage: str, row: dict[str, Any], source: dict[str, Any]) -> dict[str, Any] | None:
    if stage == "stage3":
        if source.get("reject_qc_flagged", False) and row.get("qc_flags"):
            return None
        messages = extract_messages(row, source)
        text = "\n".join(f"{message['role']}: {message['content']}" for message in messages)
        roles = {message["role"] for message in messages}
        assistant_chars = sum(len(message["content"]) for message in messages if message["role"] == "assistant")
        max_chars = int(source.get("max_sample_chars", 30_000))
        if (
            not {"user", "assistant"}.issubset(roles)
            or len(text) < 40
            or len(text) > max_chars
            or assistant_chars < 8
        ):
            return None
        return {"messages": messages, "text": text, "source": source["name"]}

    raw = row.get("text", "") if source["name"] == "naab" and isinstance(row.get("text"), str) else extract_text(row, source)
    text = clean_document(raw, scrub_pii=True)
    if not text:
        return None
    return {"text": text, "source": source["name"]}


def _is_validation_record(text: str) -> bool:
    digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).digest()
    return int.from_bytes(digest[:2], "big") % 100 == 0


def iter_stage_records(
    stage: str,
    datasets_config_path: str = "configs/datasets.yaml",
    *,
    split: str = "train",
) -> Iterator[dict[str, Any]]:
    """Stream cleaned stage records; used by tests and lightweight inspection tools."""
    if split not in {"train", "valid"}:
        raise ValueError("split must be 'train' or 'valid'")
    config = load_yaml(datasets_config_path)
    if stage not in config:
        raise ValueError(f"Unknown dataset stage: {stage}")
    sources, _ = _eligible_sources(config[stage])
    budgets = _stream_source_budgets(config[stage], sources)
    token = os.getenv("HF_TOKEN") or None
    seen: set[str] = set()

    for source in sources:
        used = 0
        allowance = budgets.get(str(source["name"]), 0)
        LOG.info("Streaming %s/%s with a %s MiB limit", stage, source["name"], allowance // (1024 * 1024))
        for row in iter_source_rows(source, token):
            if not isinstance(row, dict) or not _source_row_license_allowed(row, source):
                continue
            record = _make_record(stage, row, source)
            if not record:
                continue
            text = str(record["text"])
            size = len(text.encode("utf-8"))
            if used + size > allowance:
                break
            used += size
            digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            is_valid = _is_validation_record(text)
            if (split == "valid") == is_valid:
                yield record


def inspect_stage(stage: str, datasets_config_path: str = "configs/datasets.yaml", max_rows: int = 2) -> dict[str, Any]:
    config = load_yaml(datasets_config_path)
    if stage not in config:
        raise ValueError(f"Unknown dataset stage: {stage}")
    token = os.getenv("HF_TOKEN") or None
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    for source in config[stage].get("sources", []):
        if not source.get("enabled", True) or not source.get("license_confirmed", False):
            continue
        try:
            iterator = iter(iter_source_rows(source, token))
            samples: list[dict[str, Any]] = []
            while len(samples) < max(1, max_rows):
                try:
                    row = next(iterator)
                except StopIteration:
                    break
                if isinstance(row, dict) and _source_row_license_allowed(row, source):
                    samples.append(row)
            if not samples:
                raise RuntimeError("No rows returned from the configured split/files")
            key_sets = [sorted(str(key) for key in row.keys()) for row in samples]
            if stage == "stage3":
                sizes = [sum(len(message.get("content", "")) for message in extract_messages(row, source)) for row in samples]
                usable = sum(size > 0 for size in sizes)
            else:
                sizes = [len(extract_text(row, source)) for row in samples]
                usable = sum(size > 0 for size in sizes)
            result = {
                "name": source["name"],
                "sampled_rows": len(samples),
                "usable_rows": usable,
                "sample_text_chars": sizes,
                "columns": key_sets,
                "status": "ok" if usable else "no_usable_text",
            }
            results.append(result)
            LOG.info("Inspect %s: status=%s rows=%d/%d columns=%s", source["name"], result["status"], usable, len(samples), key_sets[0])
            if not usable:
                failures.append({"name": source["name"], "error": "No usable text/messages found in sample; review field mapping."})
        except Exception as exc:
            LOG.exception("Dataset inspection failed for %s", source["name"])
            failures.append({"name": source["name"], "error": str(exc)})

    report = {"stage": stage, "sources": results, "failures": failures}
    report_path = data_root() / "reports" / f"{stage}_source_inspection.json"
    write_json(report_path, report)
    LOG.info("Inspection report saved: %s", report_path)
    return report


def _is_duplicate(conn: sqlite3.Connection, text: str) -> bool:
    digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
    cur = conn.execute("INSERT OR IGNORE INTO seen(hash) VALUES (?)", (digest,))
    return cur.rowcount == 0


def prepare_stage(stage: str, datasets_config_path: str = "configs/datasets.yaml") -> dict[str, Any]:
    config = load_yaml(datasets_config_path)
    if stage not in config:
        raise ValueError(f"Unknown dataset stage: {stage}")
    stage_cfg = config[stage]
    root = data_root()
    out_dir = root / "processed" / stage
    out_dir.mkdir(parents=True, exist_ok=True)
    token = os.getenv("HF_TOKEN") or None
    total_budget = int(stage_cfg.get("max_text_bytes", 10 * 1024**3))

    eligible, skipped = _eligible_sources(stage_cfg)
    if not eligible:
        report = {"stage": stage, "total_budget_bytes": total_budget, "sources": [], "skipped": skipped}
        write_json(out_dir / "prepare_report.json", report)
        raise RuntimeError(f"No enabled and license-confirmed sources are available for {stage}.")

    # A fresh build must never mix old and new shards.
    for stale in (*out_dir.glob("*.train.jsonl.gz"), *out_dir.glob("*.valid.jsonl.gz")):
        stale.unlink(missing_ok=True)
    (out_dir / "prepare_report.json").unlink(missing_ok=True)

    budgets = _stream_source_budgets(stage_cfg, eligible)
    db_path = out_dir / "dedupe.sqlite3"
    # Do not inherit a dedupe index left by an interrupted earlier preparation.
    db_path.unlink(missing_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("CREATE TABLE IF NOT EXISTS seen (hash TEXT PRIMARY KEY)")
    conn.commit()
    reports: list[dict[str, Any]] = []

    try:
        for source in eligible:
            name = str(source["name"])
            allowance = max(1, budgets.get(name, 0))
            train_path = out_dir / f"{name}.train.jsonl.gz"
            valid_path = out_dir / f"{name}.valid.jsonl.gz"
            used = accepted_bytes = written = duplicate = rejected = 0
            LOG.info("Preparing source=%s repo=%s budget=%.1f MiB", name, source.get("repo_id", source.get("path", "local")), allowance / (1024**2))

            try:
                rows = iter_source_rows(source, token)
                with gzip.open(train_path, "wt", encoding="utf-8") as train_file, gzip.open(valid_path, "wt", encoding="utf-8") as valid_file:
                    for row_index, row in enumerate(rows, 1):
                        if not isinstance(row, dict) or not _source_row_license_allowed(row, source):
                            rejected += 1
                            continue
                        record = _make_record(stage, row, source)
                        if not record:
                            rejected += 1
                            continue
                        text = str(record["text"])
                        size = len(text.encode("utf-8", errors="ignore"))
                        if used + size > allowance:
                            break
                        used += size
                        if _is_duplicate(conn, text):
                            duplicate += 1
                            continue
                        accepted_bytes += size
                        target = valid_file if _is_validation_record(text) else train_file
                        target.write(json.dumps(record, ensure_ascii=False) + "\n")
                        written += 1
                        if written % 10_000 == 0:
                            conn.commit()
                            LOG.info("%s: accepted=%d duplicate=%d rejected=%d text=%.1f MiB", name, written, duplicate, rejected, used / (1024**2))
                conn.commit()
                if written == 0:
                    raise RuntimeError(f"Source {name} produced zero accepted records; check its schema, access and budget.")
                LOG.info("Finished %s: accepted=%d duplicate=%d rejected=%d accepted_text=%.1f MiB", name, written, duplicate, rejected, accepted_bytes / (1024**2))
            except Exception as exc:
                LOG.exception("Dataset source %s failed", name)
                raise RuntimeError(f"Dataset source '{name}' failed. Verify HF_TOKEN, repository access, file patterns, schema and license. Details: {exc}") from exc

            reports.append({
                "name": name,
                "language": source.get("language"),
                "repo_id": source.get("repo_id"),
                "revision": dataset_revision(source) if source.get("repo_id") else None,
                "bytes_read_as_text": used,
                "accepted_text_bytes": accepted_bytes,
                "accepted_documents": written,
                "duplicates": duplicate,
                "rejected": rejected,
                "train_file": train_path.name,
                "valid_file": valid_path.name,
            })
    finally:
        conn.close()
        db_path.unlink(missing_ok=True)

    report = {
        "stage": stage,
        "total_budget_bytes": total_budget,
        "sources": reports,
        "skipped": skipped,
        "total_accepted_text_bytes": sum(int(item["accepted_text_bytes"]) for item in reports),
        "total_documents": sum(int(item["accepted_documents"]) for item in reports),
    }
    write_json(out_dir / "prepare_report.json", report)
    LOG.info("Prepared %s: documents=%d accepted_text=%.2f GiB", stage, report["total_documents"], report["total_accepted_text_bytes"] / (1024**3))
    LOG.info("Dataset preparation report saved: %s", out_dir / "prepare_report.json")
    return report


def jsonl_text_files(stage: str, split: str = "train") -> list[Path]:
    if split not in {"train", "valid"}:
        raise ValueError("split must be 'train' or 'valid'")
    folder = data_root() / "processed" / stage
    files = sorted(folder.glob(f"*.{split}.jsonl.gz"))
    if not files:
        raise FileNotFoundError(f"No prepared {split} data found in {folder}. Run: python -m dai.cli prepare --stage {stage}")
    return files


def iter_jsonl_records(paths: list[Path]) -> Iterator[dict[str, Any]]:
    """Round-robin source shards so one large corpus cannot dominate training."""
    ordered = sorted(paths, key=lambda path: path.name)
    handles = [gzip.open(path, "rt", encoding="utf-8") for path in ordered]
    active = list(handles)
    try:
        while active:
            next_active = []
            for handle in active:
                line = handle.readline()
                if not line:
                    handle.close()
                    continue
                next_active.append(handle)
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    LOG.warning("Skipping malformed prepared JSONL record")
                    continue
                if isinstance(value, dict):
                    yield value
            active = next_active
    finally:
        for handle in active:
            try:
                handle.close()
            except Exception:
                pass
