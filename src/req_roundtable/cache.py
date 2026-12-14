"""Round-0 scoring caches and backfill from run logs."""

import argparse
import gzip
import json
import os
import re
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .io_utils import ensure_dir
from .json_repair import validate_scoring_payload


def safe_path_component(value: str) -> str:
    text = str(value or "").strip()
    text = re.sub(r'[<>:"/\\|?*]+', "_", text)
    text = re.sub(r"\s+", " ", text).strip().rstrip(".")
    return text or "NA"


def round0_cache_payload_path(cache_dir: str | Path, rater_name: str, item: str) -> str:
    rater_dir = os.path.join(cache_dir, safe_path_component(rater_name))
    return os.path.join(rater_dir, f"{safe_path_component(item)}.json")


def round0_cache_error_path(cache_dir: str | Path, rater_name: str, item: str) -> str:
    rater_dir = os.path.join(cache_dir, safe_path_component(rater_name))
    return os.path.join(rater_dir, f"{safe_path_component(item)}.error.json")


ScoreKey = tuple[str, str]
CacheEntry = tuple[str, dict[str, Any] | None]


def load_replay_cache_index(path: str | Path) -> dict[ScoreKey, dict[str, Any]]:
    """Index original cache records, retaining timestamps and failure markers."""
    index = {}
    with gzip.open(path, "rt", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key = row["rater"], row["item"]
                record = row["content"]
                kind = row["kind"]
                if not all(isinstance(part, str) and part.strip() for part in key):
                    raise ValueError("missing rater or item")
                if (
                    kind not in ("payload", "error")
                    or not isinstance(record, dict)
                    or kind not in record
                ):
                    raise ValueError("invalid cache record")
                if key != (record.get("rater", key[0]), record.get("item", key[1])):
                    raise ValueError("inconsistent rater or item")
                if key in index:
                    raise ValueError(f"duplicate key {key}")
                index[key] = record
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"Invalid replay cache {path}:{line_number}: {exc}") from exc
    return index


class ReplayCacheArchive:
    """Read a compressed Round-0 cache once per collection. Never modify the archive."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.index = load_replay_cache_index(path)

    @property
    def raters(self) -> list[str]:
        return sorted({rater for rater, _ in self.index})

    def lookup(self, rater: str, item: str) -> CacheEntry:
        record = self.index.get((rater, item))
        if record is None:
            return "miss", None
        if "payload" in record:
            return "hit", validate_scoring_payload(record["payload"], rater)
        return "skip", record


def extract_replay_cache_to_dir(path: str | Path, destination: str | Path) -> Path:
    """Unpack into a fresh directory using safe cache keys, never archive paths."""
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=True)
    for (rater, item), record in load_replay_cache_index(path).items():
        make_path = round0_cache_payload_path if "payload" in record else round0_cache_error_path
        target = Path(make_path(str(root), rater, item)).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"Invalid cache target {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False)
    return root


def load_round0_cache_entry(
    cache_dir: str | Path | ReplayCacheArchive, rater_name: str, item: str
) -> CacheEntry:
    if isinstance(cache_dir, ReplayCacheArchive):
        return cache_dir.lookup(rater_name, item)
    if str(cache_dir).lower().endswith(".jsonl.gz"):
        return ReplayCacheArchive(cache_dir).lookup(rater_name, item)
    payload_path = round0_cache_payload_path(cache_dir, rater_name, item)
    error_path = round0_cache_error_path(cache_dir, rater_name, item)

    if os.path.exists(payload_path):
        with open(payload_path, encoding="utf-8") as f:
            cached = json.load(f)
        payload = cached.get("payload", cached) if isinstance(cached, dict) else cached
        payload = validate_scoring_payload(payload, rater_name)
        return "hit", payload

    if os.path.exists(error_path):
        with open(error_path, encoding="utf-8") as f:
            cached_err = json.load(f)
        return "skip", cached_err if isinstance(cached_err, dict) else {"error": str(cached_err)}

    return "miss", None


def save_round0_cache_payload(
    cache_dir: str | Path, rater_name: str, item: str, payload: dict[str, Any]
) -> str:
    path = round0_cache_payload_path(cache_dir, rater_name, item)
    ensure_dir(os.path.dirname(path))
    record = {
        "schema_version": 1,
        "rater": rater_name,
        "item": item,
        "cached_at": datetime.now(timezone.utc).isoformat(),
        "payload": payload,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    err_path = round0_cache_error_path(cache_dir, rater_name, item)
    if os.path.exists(err_path):
        os.remove(err_path)
    return path


def save_round0_cache_error(
    cache_dir: str | Path, rater_name: str, item: str, error_text: str
) -> str:
    path = round0_cache_error_path(cache_dir, rater_name, item)
    ensure_dir(os.path.dirname(path))
    record = {
        "schema_version": 1,
        "rater": rater_name,
        "item": item,
        "cached_at": datetime.now(timezone.utc).isoformat(),
        "error": str(error_text),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    payload_path = round0_cache_payload_path(cache_dir, rater_name, item)
    if os.path.exists(payload_path):
        os.remove(payload_path)
    return path


def load_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL in {path}:{lineno}: {exc}") from exc
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def extract_success_payloads(
    run_summary_rows: Iterable[dict[str, Any]],
) -> dict[ScoreKey, dict[str, Any]]:
    payloads: dict[ScoreKey, dict[str, Any]] = {}
    for rec in run_summary_rows:
        if rec.get("stage") != "score":
            continue
        rater = str(rec.get("rater", "")).strip()
        item = str(rec.get("item", "")).strip()
        raw = rec.get("raw")
        if not rater or not item or not isinstance(raw, dict):
            continue
        payloads[(rater, item)] = validate_scoring_payload(raw, rater)
    return payloads


def extract_failure_markers(
    raw_log_rows: Iterable[dict[str, Any]],
    success_keys: Iterable[ScoreKey],
) -> dict[ScoreKey, str]:
    success = set(success_keys)
    states: dict[ScoreKey, dict[str, Any]] = {}
    for rec in raw_log_rows:
        if rec.get("stage") != "score":
            continue
        rater = str(rec.get("rater", "")).strip()
        item = str(rec.get("item", "")).strip()
        kind = str(rec.get("kind", "")).strip()
        if not rater or not item:
            continue
        key = (rater, item)
        state = states.setdefault(key, {"success": False, "last_error": ""})
        if kind in ("parsed_ok", "fixed_parsed_ok"):
            state["success"] = True
        elif kind == "error":
            state["last_error"] = str(rec.get("error", "")).strip()

    failed: dict[ScoreKey, str] = {}
    for key, state in states.items():
        if key in success:
            continue
        if state["success"]:
            continue
        if state["last_error"]:
            failed[key] = state["last_error"]
    return failed


def backfill_case(case_dir: str, cache_root: str, overwrite: bool = False) -> dict[str, Any]:
    case_name = os.path.basename(os.path.normpath(case_dir))
    logs_dir = os.path.join(case_dir, "logs")
    run_summary_path = os.path.join(logs_dir, "run_summary.jsonl")
    raw_logs_path = os.path.join(logs_dir, "raw_logs.jsonl")
    if not os.path.exists(run_summary_path):
        raise FileNotFoundError(f"Missing run_summary.jsonl: {run_summary_path}")
    if not os.path.exists(raw_logs_path):
        raise FileNotFoundError(f"Missing raw_logs.jsonl: {raw_logs_path}")

    cache_case_dir = os.path.join(cache_root, case_name)
    run_summary_rows = load_jsonl(run_summary_path)
    raw_log_rows = load_jsonl(raw_logs_path)
    payloads = extract_success_payloads(run_summary_rows)
    failures = extract_failure_markers(raw_log_rows, payloads.keys())

    written_payloads = 0
    written_errors = 0
    skipped_existing = 0

    for (rater, item), payload in sorted(payloads.items()):
        if not overwrite:
            status, _ = load_round0_cache_entry(cache_case_dir, rater, item)
            if status == "hit":
                skipped_existing += 1
                continue
        save_round0_cache_payload(cache_case_dir, rater, item, payload)
        written_payloads += 1

    for (rater, item), error_text in sorted(failures.items()):
        if not overwrite:
            status, _ = load_round0_cache_entry(cache_case_dir, rater, item)
            if status in ("hit", "skip"):
                skipped_existing += 1
                continue
        save_round0_cache_error(cache_case_dir, rater, item, error_text)
        written_errors += 1

    return {
        "case": case_name,
        "success_payloads_found": len(payloads),
        "failure_markers_found": len(failures),
        "written_payloads": written_payloads,
        "written_errors": written_errors,
        "skipped_existing": skipped_existing,
        "cache_dir": cache_case_dir,
    }


def discover_case_dirs(source_root: str, selected_cases: list[str] | None = None) -> list[str]:
    wanted = {name.strip() for name in (selected_cases or []) if str(name).strip()}
    cases: list[str] = []
    for name in sorted(os.listdir(source_root)):
        path = os.path.join(source_root, name)
        if not os.path.isdir(path):
            continue
        if wanted and name not in wanted:
            continue
        if os.path.isdir(os.path.join(path, "logs")):
            cases.append(path)
    missing = wanted - {os.path.basename(p) for p in cases}
    if missing:
        raise FileNotFoundError(f"Selected cases not found under {source_root}: {sorted(missing)}")
    return cases


def backfill_main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source_root", required=True, help="existing Full Method outputs root")
    ap.add_argument("--cache_root", required=True, help="destination round-0 cache root")
    ap.add_argument(
        "--case",
        action="append",
        default=[],
        help="optional case name filter; can be passed multiple times",
    )
    ap.add_argument("--overwrite", action="store_true", help="overwrite existing cache files")
    args = ap.parse_args()

    source_root = os.path.abspath(args.source_root)
    cache_root = os.path.abspath(args.cache_root)
    if not os.path.isdir(source_root):
        raise FileNotFoundError(f"Source root not found: {source_root}")
    os.makedirs(cache_root, exist_ok=True)

    case_dirs = discover_case_dirs(source_root, selected_cases=args.case)
    if not case_dirs:
        raise RuntimeError(f"No case directories with logs found under {source_root}")

    totals = {
        "cases": 0,
        "success_payloads_found": 0,
        "failure_markers_found": 0,
        "written_payloads": 0,
        "written_errors": 0,
        "skipped_existing": 0,
    }

    for case_dir in case_dirs:
        summary = backfill_case(case_dir, cache_root=cache_root, overwrite=bool(args.overwrite))
        totals["cases"] += 1
        totals["success_payloads_found"] += summary["success_payloads_found"]
        totals["failure_markers_found"] += summary["failure_markers_found"]
        totals["written_payloads"] += summary["written_payloads"]
        totals["written_errors"] += summary["written_errors"]
        totals["skipped_existing"] += summary["skipped_existing"]
        print(
            f"[{summary['case']}] payloads={summary['written_payloads']}/{summary['success_payloads_found']} "
            f"errors={summary['written_errors']}/{summary['failure_markers_found']} "
            f"skipped_existing={summary['skipped_existing']}"
        )

    print(
        "Backfill complete: "
        f"cases={totals['cases']}, "
        f"payloads={totals['written_payloads']}/{totals['success_payloads_found']}, "
        f"errors={totals['written_errors']}/{totals['failure_markers_found']}, "
        f"skipped_existing={totals['skipped_existing']}, "
        f"cache_root={cache_root}"
    )
