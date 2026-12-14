"""Backfill a Round-0 cache from existing run logs."""

from req_roundtable.cache import ScoreKey as ScoreKey
from req_roundtable.cache import backfill_case as backfill_case
from req_roundtable.cache import backfill_main as main
from req_roundtable.cache import discover_case_dirs as discover_case_dirs
from req_roundtable.cache import extract_failure_markers as extract_failure_markers
from req_roundtable.cache import extract_success_payloads as extract_success_payloads
from req_roundtable.cache import load_jsonl as load_jsonl
from req_roundtable.cache import load_round0_cache_entry as load_round0_cache_entry
from req_roundtable.cache import round0_cache_error_path as round0_cache_error_path
from req_roundtable.cache import round0_cache_payload_path as round0_cache_payload_path
from req_roundtable.cache import safe_path_component as safe_path_component
from req_roundtable.cache import save_round0_cache_error as save_round0_cache_error
from req_roundtable.cache import save_round0_cache_payload as save_round0_cache_payload
from req_roundtable.json_repair import validate_scoring_payload as validate_scoring_payload

if __name__ == "__main__":
    main()
