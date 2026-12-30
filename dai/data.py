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
    # Mask common phone-number patterns while retaining the surrounding sentence.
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
        for key, child in value.items():
            if key.lower() in {
                "author", "name", "url", "src", "date", "id", "platform",
                "type", "texttype", "major", "minor", "subminor", "original",
            }:
                continue
            out.extend(_flatten(child))
    elif isinstance(value, (list, tuple)):
        for child in value:
            out.extend(_flatten(child))
    return out


class _PlainTextHTMLParser(HTMLParser):
    """Small stdlib HTML text extractor; ignores script/style blocks."""
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg"}:
            self._skip_depth += 1
        elif tag.lower() in {"p", "div", "br", "li", "h1", "h2", "h3", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg"} and self._skip_depth:
            self._skip_depth -= 1
        elif tag.lower() in {"p", "div", "li", "h1", "h2", "h3", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth and data.strip():
            self.parts.append(data.strip())


def _xml_local_name(tag: Any) -> str:
    return tag.rsplit("}", 1)[-1].lower() if isinstance(tag, str) else ""


def extract_messages(row: dict[str, Any], source: dict[str, Any]) -> list[dict[str, str]]:
    """Convert supported SFT schemas to a minimal role/content message format."""
    fmt = source.get("format", "text")
    if fmt in {"messages", "conversations"}:
        raw_messages = row.get(source.get("messages_field", "messages"), [])
        messages: list[dict[str, str]] = []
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
        instruction = row.get("instruction", "")
        inp = row.get(source.get("input_field", "input"), "")
        out = row.get(source.get("output_field", "output"), "")
        prompt = "\n\n".join(str(x).strip() for x in (instruction, inp) if x and str(x).strip())
        answer = str(out).strip() if out is not None else ""
        prompt = _clean_message(prompt) if prompt else ""
        answer = _clean_message(answer) if answer else ""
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
        value = _get_nested(row, field)
        if value is not None:
            values.extend(_flatten(value))
    if source.get("extract_nested_content"):
        nested_fields = source.get("nested_fields", ["content", "comments", "qa", "tags"])
        for key in nested_fields:
            values.extend(_flatten(_get_nested(row, str(key))))
    if not values:
        for key in ("text", "content", "body", "article", "abstract", "question", "answer"):
            values.extend(_flatten(row.get(key)))
    seen = set()
    unique = []
    for value in values:
        value = value.strip()
        if value and value not in seen:
            unique.append(value)
            seen.add(value)
    return "\n\n".join(unique)


def _hf_file_urls(repo_id: str, suffix: str, directories: list[str] | None, token: str | None) -> list[str]:
    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    dirs = tuple(directories or [])
    selected = []
    for name in files:
        low = name.lower()
        if not low.endswith(suffix.lower()):
            continue
        if dirs and not any(name.startswith(d.rstrip("/") + "/") for d in dirs):
            continue
        selected.append(hf_hub_url(repo_id=repo_id, filename=name, repo_type="dataset"))
    if not selected:
        raise RuntimeError(f"No {suffix} files found in {repo_id}; check repository access/configuration")
    return selected


def _iter_local_files(pattern: str) -> Iterator[dict[str, Any]]:
    paths = sorted(glob.glob(pattern, recursive=True))
    for path in paths:
        p = Path(path)
        if not p.is_file():
            continue
        if p.name.endswith(".txt") or p.name.endswith(".txt.gz"):
            opener = gzip.open if p.name.endswith(".gz") else open
            with opener(p, "rt", encoding="utf-8", errors="replace") as f:
                chunk: list[str] = []
                chars = 0
                for line in f:
                    chunk.append(line)
                    chars += len(line)
                    if chars >= 128_000:
                        yield {"text": "".join(chunk)}
                        chunk, chars = [], 0
                if chunk:
                    yield {"text": "".join(chunk)}
        elif p.name.endswith(".jsonl") or p.name.endswith(".jsonl.gz"):
            opener = gzip.open if p.name.endswith(".gz") else open
            with opener(p, "rt", encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
        elif p.suffix == ".json":
            with p.open("r", encoding="utf-8", errors="replace") as f:
                try:
                    value = json.load(f)
                    if isinstance(value, list):
                        yield from (x for x in value if isinstance(x, dict))
                    elif isinstance(value, dict):
                        yield value
                except json.JSONDecodeError:
                    continue
        elif p.suffix == ".parquet":
            ds = load_dataset("parquet", data_files=str(p), split="train", streaming=True)
            yield from ds
        elif p.name.lower().endswith((".xml", ".xml.gz", ".nxml", ".nxml.gz")):
            # Clear only complete paragraphs/titles; clearing child nodes first
            # would erase nested italic/bold text before the parent is emitted.
            opener = gzip.open if p.name.lower().endswith(".gz") else open
            with opener(p, "rb") as f:
                for _, element in ET.iterparse(f, events=("end",)):
                    tag = _xml_local_name(element.tag)
                    # Emit leaf paragraphs and article titles. Do not emit the
                    # abstract container as well as its nested <p> children,
                    # otherwise the abstract text is duplicated in the corpus.
                    if tag in {"article-title", "p"}:
                        value = " ".join(part.strip() for part in element.itertext() if part and part.strip())
                        if value:
                            yield {"text": value}
                        element.clear()
                    elif tag == "abstract":
                        element.clear()
                    elif tag == "article":
                        element.clear()
        elif p.suffix.lower() in {".html", ".htm"}:
            parser = _PlainTextHTMLParser()
            with p.open("r", encoding="utf-8", errors="replace") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), ""):
                    parser.feed(chunk)
            parser.close()
            value = " ".join(parser.parts)
            if value.strip():
                yield {"text": value}
        elif p.suffix.lower() == ".pdf":
            try:
                import fitz
            except ImportError as exc:
                raise RuntimeError("PDF science books require PyMuPDF. Install requirements.txt again.") from exc
            with fitz.open(p) as pdf:
                for page in pdf:
                    value = page.get_text("text")
                    if value.strip():
                        yield {"text": value}


def iter_source_rows(source: dict[str, Any], token: str | None) -> Iterable[dict[str, Any]]:
    kind = source["kind"]
    if kind == "hf_dataset":
        kwargs: dict[str, Any] = {"split": source.get("split", "train"), "streaming": True, "token": token}
        if source.get("config"):
            kwargs["name"] = source["config"]
        ds = load_dataset(source["repo_id"], **kwargs)
        return ds
    if kind == "hf_text_glob":
        api = HfApi(token=token)
        names = api.list_repo_files(repo_id=source["repo_id"], repo_type="dataset")
        prefix = source.get("path_prefix", "data/train-")
        suffix = source.get("file_suffix", ".txt")
        urls = [hf_hub_url(repo_id=source["repo_id"], filename=name, repo_type="dataset")
                for name in names if name.startswith(prefix) and name.endswith(suffix)]
        if not urls:
            raise RuntimeError(f"No text shards found in {source['repo_id']}")
        ds = load_dataset("text", data_files={"train": urls}, split="train", streaming=True, token=token)
        return ds
    if kind in {"hf_json_glob", "hf_parquet_glob"}:
        suffix = ".jsonl.gz" if kind == "hf_json_glob" else ".parquet"
        urls = _hf_file_urls(source["repo_id"], suffix, source.get("directories"), token)
        loader = "json" if kind == "hf_json_glob" else "parquet"
        ds = load_dataset(loader, data_files={"train": urls}, split="train", streaming=True, token=token)
        return ds
    if kind == "local_glob":
        root = data_root()
        pattern = source["path"]
        if not Path(pattern).is_absolute():
            pattern = str(root / pattern)
        return _iter_local_files(pattern)
    raise ValueError(f"Unsupported dataset source kind: {kind}")


def inspect_stage(stage: str, datasets_config_path: str = "configs/datasets.yaml", max_rows: int = 2) -> dict[str, Any]:
    """Read a few records from each approved source to verify access and schema."""
    all_cfg = load_yaml(datasets_config_path)
    if stage not in all_cfg:
        raise ValueError(f"Unknown stage: {stage}")
    token = os.getenv("HF_TOKEN") or None
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for source in all_cfg[stage].get("sources", []):
        if not source.get("enabled", True):
            continue
        if not source.get("license_confirmed", False):
            LOG.info("Inspect skipped: %s (license_confirmed=false)", source["name"])
            continue
        try:
            iterator = iter(iter_source_rows(source, token))
            sample_rows = []
            for _ in range(max(1, max_rows)):
                try:
                    row = next(iterator)
                except StopIteration:
                    break
                if isinstance(row, dict):
                    sample_rows.append(row)
            if not sample_rows:
                raise RuntimeError("No rows returned from the configured split/files")
            key_sets = [sorted(str(k) for k in row.keys()) for row in sample_rows]
            if stage == "stage3":
                sizes = [sum(len(m.get("content", "")) for m in extract_messages(row, source)) for row in sample_rows]
                usable = sum(bool(extract_messages(row, source)) for row in sample_rows)
            else:
                sizes = [len(extract_text(row, source)) for row in sample_rows]
                usable = sum(size > 0 for size in sizes)
            result = {
                "name": source["name"],
                "sampled_rows": len(sample_rows),
                "usable_rows": usable,
                "sample_text_chars": sizes,
                "columns": key_sets,
                "status": "ok" if usable else "no_usable_text",
            }
            results.append(result)
            LOG.info("Inspect %s: status=%s rows=%d/%d columns=%s", source["name"], result["status"], usable, len(sample_rows), key_sets[0])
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
    all_cfg = load_yaml(datasets_config_path)
    if stage not in all_cfg:
        raise ValueError(f"Unknown stage: {stage}")
    stage_cfg = all_cfg[stage]
    root = data_root()
    out_dir = root / "processed" / stage
    out_dir.mkdir(parents=True, exist_ok=True)
    token = os.getenv("HF_TOKEN") or None
    total_budget = int(stage_cfg.get("max_text_bytes", 10 * 1024**3))

    eligible = []
    skipped = []
    for source in stage_cfg.get("sources", []):
        if not source.get("enabled", True):
            skipped.append({"name": source["name"], "reason": "disabled in config"})
            continue
        if not source.get("license_confirmed", False):
            skipped.append({"name": source["name"], "reason": "license_confirmed=false; review terms and set true in configs/datasets.yaml"})
            continue
        eligible.append(source)

    if not eligible:
        LOG.warning("No sources are currently approved for %s. Review configs/datasets.yaml and the dataset licenses.", stage)
        report = {"stage": stage, "total_budget_bytes": total_budget, "sources": [], "skipped": skipped}
        write_json(out_dir / "prepare_report.json", report)
        return report

    # Every explicit prepare run is a full rebuild. Remove stale shards first so
    # disabled/removed sources cannot silently remain in a later training mix.
    for stale in out_dir.glob("*.train.jsonl.gz"):
        stale.unlink()
    for stale in out_dir.glob("*.valid.jsonl.gz"):
        stale.unlink()
    old_report = out_dir / "prepare_report.json"
    if old_report.exists():
        old_report.unlink()

    language_budgets = stage_cfg.get("language_budgets")
    if language_budgets:
        budgets: dict[str, int] = {}
        for lang, percentage in language_budgets.items():
            group = [s for s in eligible if s.get("language") == lang]
            if group:
                group_weight = sum(max(0.0, float(s.get("weight", 1))) for s in group) or 1.0
                group_budget = int(total_budget * float(percentage) / 100.0)
                for source in group:
                    budgets[source["name"]] = int(group_budget * float(source.get("weight", 1)) / group_weight)
        for source in eligible:
            source.setdefault("_budget_bytes", budgets.get(source["name"], 0))
    else:
        weight_sum = sum(max(0.0, float(s.get("weight", 1))) for s in eligible) or 1.0
        for source in eligible:
            source["_budget_bytes"] = max(1, int(total_budget * float(source.get("weight", 1)) / weight_sum))
    db_path = out_dir / "dedupe.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE IF NOT EXISTS seen (hash TEXT PRIMARY KEY)")
    conn.commit()
    report_sources = []

    try:
        for source in eligible:
            allowance = max(1, int(source.get("_budget_bytes", 1)))
            train_path = out_dir / f"{source['name']}.train.jsonl.gz"
            valid_path = out_dir / f"{source['name']}.valid.jsonl.gz"
            # Start each explicit prepare run from a clean shard for this source.
            for path in (train_path, valid_path):
                if path.exists():
                    path.unlink()
            used = accepted_bytes = written = duplicate = rejected = 0
            LOG.info("Preparing source=%s repo=%s budget=%s MiB", source["name"], source.get("repo_id", source.get("path", "local")), allowance // (1024 * 1024))
            try:
                rows = iter_source_rows(source, token)
                with gzip.open(train_path, "wt", encoding="utf-8") as train_f, gzip.open(valid_path, "wt", encoding="utf-8") as valid_f:
                    for row in rows:
                        if not isinstance(row, dict):
                            continue
                        if stage == "stage3":
                            if source.get("reject_qc_flagged", False) and row.get("qc_flags"):
                                rejected += 1
                                continue
                            messages = extract_messages(row, source)
                            text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
                            roles = {m["role"] for m in messages}
                            assistant_chars = sum(len(m["content"]) for m in messages if m["role"] == "assistant")
                            max_chars = int(source.get("max_sample_chars", 30000))
                            if (
                                not {"user", "assistant"}.issubset(roles)
                                or len(text) < 40
                                or len(text) > max_chars
                                or assistant_chars < 8
                            ):
                                rejected += 1
                                continue
                            record = {"messages": messages, "text": text, "source": source["name"]}
                        else:
                            if source["name"] == "naab" and isinstance(row.get("text"), str):
                                raw = row["text"]
                            else:
                                raw = extract_text(row, source)
                            text = clean_document(raw, scrub_pii=True)
                            if not text:
                                rejected += 1
                                continue
                            record = {"text": text, "source": source["name"]}
                        size = len(text.encode("utf-8"))
                        if used + size > allowance:
                            break
                        used += size
                        if _is_duplicate(conn, text):
                            duplicate += 1
                            continue
                        accepted_bytes += size
                        digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).digest()
                        if int.from_bytes(digest[:2], "big") % 100 == 0:
                            valid_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        else:
                            train_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        written += 1
                        if written % 10000 == 0:
                            conn.commit()
                            LOG.info("%s: accepted=%d duplicate=%d rejected=%d text=%d MiB", source["name"], written, duplicate, rejected, used // (1024 * 1024))
                conn.commit()
                if written == 0:
                    raise RuntimeError(f"Source {source['name']} produced zero accepted records; check its data schema and access permissions")
                LOG.info("Finished %s: accepted=%d duplicate=%d rejected=%d", source["name"], written, duplicate, rejected)
            except Exception as exc:
                LOG.exception("Source %s failed: %s", source["name"], exc)
                # Do not silently call an incomplete dataset preparation successful.
                raise RuntimeError(f"Dataset source {source['name']} failed. Check HF_TOKEN, gated access, split/config and source schema.") from exc
            report_sources.append({
                "name": source["name"],
                "language": source.get("language"),
                "bytes_read_as_text": used,
                "accepted_text_bytes": accepted_bytes,
                "accepted_documents": written,
                "duplicates": duplicate,
                "rejected": rejected,
                "train_file": train_path.name, "valid_file": valid_path.name,
            })
    finally:
        conn.close()
        try:
            db_path.unlink()
        except OSError:
            pass

    report = {"stage": stage, "total_budget_bytes": total_budget, "sources": report_sources, "skipped": skipped}
    write_json(out_dir / "prepare_report.json", report)
    LOG.info("Dataset preparation report: %s", out_dir / "prepare_report.json")
    return report


def jsonl_text_files(stage: str, split: str = "train") -> list[Path]:
    folder = data_root() / "processed" / stage
    files = sorted(folder.glob(f"*.{split}.jsonl.gz"))
    if not files:
        raise FileNotFoundError(f"No prepared {split} data found in {folder}. Run: python -m dai.cli prepare --stage {stage}")
    return files


def iter_jsonl_records(paths: list[Path]) -> Iterator[dict[str, Any]]:
    """Round-robin across source shards so a single corpus cannot dominate a long run."""
    # Keep a stable order so data_samples_seen can resume at the same stream position.
    ordered = sorted(paths, key=lambda p: p.name)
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
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    yield obj
            active = next_active
    finally:
        for handle in active:
            try:
                handle.close()
            except Exception:
                pass
