"""Run from repo root:  python3 -m pytest code/tests -q"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from campaignpilot.engine import _meets  # noqa: E402
from campaignpilot.pipeline import COLUMNS, process_case  # noqa: E402
from campaignpilot.repo import Repo  # noqa: E402


@pytest.fixture(scope="module")
def repo():
    return Repo(ROOT / "dataset")


@pytest.fixture(scope="module")
def samples():
    return pd.read_csv(ROOT / "dataset" / "sample_marketing_requests.csv").to_dict("records")


def test_limit_is_inclusive_for_both_operators():
    assert _meets(10, 100, "<=", 10.0) and not _meets(11, 100, "<=", 10.0)
    assert _meets(94, 100, ">=", 94.0) and not _meets(93, 100, ">=", 94.0)


def test_sample_allocations_match_worked_plans(repo, samples):
    gold = pd.read_csv(ROOT / "dataset" / "sample_output.csv").set_index("case_id")
    for req in samples:
        row, _ = process_case(repo, req)
        g = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in json.loads(gold.loc[req["case_id"], "allocations_json"])}
        m = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in json.loads(row["allocations_json"])}
        assert g == m, req["case_id"]
        assert float(row["unallocated_budget_usd"]) == float(gold.loc[req["case_id"], "unallocated_budget_usd"])


def test_budget_never_exceeded_and_reconciles(repo, samples):
    for req in samples:
        row, _ = process_case(repo, req)
        total = sum(a["allocation_usd"] for a in json.loads(row["allocations_json"]))
        assert total <= req["budget_usd"] + 1e-9
        assert abs(total + float(row["unallocated_budget_usd"]) - req["budget_usd"]) < 1e-6


def test_no_funding_on_pending_or_failed_secondary(repo, samples):
    for req in samples:
        _, ledger = process_case(repo, req)
        for c in ledger["candidates"]:
            if c["allocation"]:
                assert c["sec_status"] == "confirmed" and c["meets"] is True and c["outcome_status"] == "confirmed"


def test_cutoff_changes_nothing_for_later_reports(repo, samples):
    """case_01: the Seattle text report lands 2026-06-08; at 2026-06-05 it must stay pending and unfunded."""
    req = dict(next(r for r in samples if r["case_id"] == "case_01"))
    _, ledger = process_case(repo, req)
    pend = [c for c in ledger["candidates"] if c["ad_id"] == "ad_12" and c["scope_id"] == "scope_29"][0]
    assert pend["sec_status"] == "pending" and pend["allocation"] == 0
    req["as_of"] = "2026-06-09"
    _, later = process_case(repo, req)
    assert [c for c in later["candidates"] if c["ad_id"] == "ad_12" and c["scope_id"] == "scope_29"][0]["sec_status"] == "confirmed"


def test_output_columns_exact(repo, samples):
    row, _ = process_case(repo, samples[0])
    assert list(row) == COLUMNS
