#!/usr/bin/env python3
"""Independent evaluator. Re-derives evidence from raw SQLite (not from the engine) and checks every case.

Usage (repo root):  python3 code/evaluation/main.py [--output output.csv] [--requests dataset/marketing_requests.csv]
Writes code/evaluation/evaluation.md (one verdict per case) and code/evaluation/usage_report.md.
"""
import argparse
import json
import math
import re
import sqlite3
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
ROOT = CODE.parent
sys.path.insert(0, str(CODE))

import pandas as pd  # noqa: E402

from campaignpilot.engine import parse_unit_values  # noqa: E402  (only the text-parsing helper is shared)

COLUMNS = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
           "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]
JSON_COLS = [c for c in COLUMNS if c.endswith("_json")]


class DB:
    def __init__(self, d: Path):
        self.c = {n: sqlite3.connect(d / f"{n}.sqlite") for n in
                  ["ads", "case_scopes", "ad_limits", "delivery_report", "outcome_reports",
                   "secondary_reports", "ab_tests", "video_segment_metrics"]}

    def q(self, db, sql, args=()):
        return self.c[db].execute(sql, args).fetchall()


def isnan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def raw_eval(db: DB, req: dict, ad_id: str, scope_id: str):
    """Independent recomputation of spend/outcomes/secondary for one (ad, scope) at as_of."""
    as_of = req["as_of"]
    dl = db.q("delivery_report", "select delivery_id, spend_usd from delivery_report where scope_id=? and ad_id=? and delivery_date<=?",
              (scope_id, ad_id, as_of))
    spend = sum(s for _, s in dl)
    outcomes, oc_ok = 0, bool(dl)
    num = den = 0
    sec_ok = bool(dl)
    for did, _ in dl:
        r = db.q("outcome_reports", "select count from outcome_reports where delivery_id=? and event=? and reported_on<=? "
                 "order by reported_on desc, report_id desc limit 1", (did, req["success_event"], as_of))
        if not r or isnan(r[0][0]):
            oc_ok = False
        else:
            outcomes += int(r[0][0])
        s = db.q("secondary_reports", "select numerator, denominator from secondary_reports where delivery_id=? and metric=? and reported_on<=? "
                 "order by reported_on desc, report_id desc limit 1", (did, req["secondary_metric"], as_of))
        if not s or isnan(s[0][0]):
            sec_ok = False
        else:
            num += int(s[0][0])
            den += int(s[0][1])
    return {"spend": spend, "outcomes": outcomes if oc_ok else None, "num": num if sec_ok else None, "den": den if sec_ok else None}


def passes(num, den, op, limit):
    rate = Fraction(100 * num, den)
    lim = Fraction(str(limit))
    return rate <= lim if op == "<=" else rate >= lim


def source_exists(db: DB, sid: str, cases: set[str], scopes: set[str]):
    """returns (exists, reported_on_or_None)."""
    if sid in cases or sid in scopes:
        return True, None
    tables = {"outcome-report_": ("outcome_reports", "outcome_reports", "report_id", "reported_on"),
              "secondary-report_": ("secondary_reports", "secondary_reports", "report_id", "reported_on"),
              "ad-limit_": ("ad_limits", "ad_limits", "limit_id", "reported_on"),
              "ab-test_": ("ab_tests", "ab_tests", "comparison_id", "reported_on"),
              "video-segment_": ("video_segment_metrics", "video_segment_metrics", "segment_report_id", "reported_on")}
    for pref, (dbn, t, col, dcol) in tables.items():
        if sid.startswith(pref):
            r = db.q(dbn, f"select min({dcol}) from {t} where {col}=?", (sid,))
            return (r[0][0] is not None), r[0][0]
    return False, None


def source_in_case(db: DB, sid: str, scope_ids: set[str]) -> bool:
    """Reports/limits/segments/tests cited must hang off a delivery or scope that belongs to this case."""
    def scope_of_delivery(did):
        r = db.q("delivery_report", "select scope_id from delivery_report where delivery_id=?", (did,))
        return r[0][0] if r else None
    if sid.startswith("outcome-report_"):
        r = db.q("outcome_reports", "select delivery_id from outcome_reports where report_id=?", (sid,))
    elif sid.startswith("secondary-report_"):
        r = db.q("secondary_reports", "select delivery_id from secondary_reports where report_id=?", (sid,))
    elif sid.startswith("video-segment_"):
        r = db.q("video_segment_metrics", "select delivery_id from video_segment_metrics where segment_report_id=?", (sid,))
    elif sid.startswith("ad-limit_"):
        r = db.q("ad_limits", "select scope_id from ad_limits where limit_id=?", (sid,))
        return bool(r) and r[0][0] in scope_ids
    elif sid.startswith("ab-test_"):
        r = db.q("ab_tests", "select delivery_id from ab_tests where comparison_id=?", (sid,))
        return any(scope_of_delivery(d) in scope_ids for (d,) in r)
    else:
        return True
    return bool(r) and scope_of_delivery(r[0][0]) in scope_ids


def evaluate_case(db: DB, req: dict, row: dict, valid_ad_ids: set[str]) -> dict:
    ev, rs, dc = [], [], []
    as_of, budget = req["as_of"], float(req["budget_usd"])

    # ---------- parse
    try:
        alloc = json.loads(row["allocations_json"])
        metrics = json.loads(row["decision_metrics_json"])
        creative = json.loads(row["creative_recommendations_json"])
        comps = json.loads(row["comparisons_json"])
        refs = json.loads(row["evidence_refs_json"])
    except Exception as e:  # noqa: BLE001
        return {"Evidence": [f"unparseable JSON: {e}"], "Reasoning": [], "Decision": []}
    unalloc = float(row["unallocated_budget_usd"])

    # ---------- Evidence
    brief = [r for r in db.q("ads", "select 1 from ads where campaign_id=? limit 1", (req["campaign_id"],))]
    if not brief:
        ev.append("no ads for campaign")
    scopes = db.q("case_scopes", "select scope_id, eligible, max_spend_usd from case_scopes where case_id=?", (req["case_id"],))
    scope_info = {s: (e, m) for s, e, m in scopes}
    if not scope_info:
        ev.append("no case scopes retrieved")
    cases, scope_ids = {req["case_id"]}, set(scope_info)
    for r in refs:
        ok, rep = source_exists(db, r.get("source_id", ""), cases, scope_ids)
        if not ok:
            ev.append(f"unknown or out-of-case source {r.get('source_id')}")
        elif rep and rep > as_of:
            ev.append(f"cutoff violation: {r['source_id']} published {rep} > {as_of}")
        elif not source_in_case(db, r["source_id"], scope_ids):
            ev.append(f"{r['source_id']} does not belong to this case's scopes")
    for m in metrics:
        if m["scope"]["scope_id"] not in scope_ids:
            ev.append(f"metric row uses scope outside case: {m['scope']['scope_id']}")

    # ---------- Reasoning (recompute metrics)
    for m in metrics:
        raw = raw_eval(db, req, m["ad_variant_id"], m["scope"]["scope_id"])
        p, s = m["primary"], m["secondary"]
        if p["status"] == "projected" and p["value"] is not None and raw["outcomes"] and raw["spend"]:
            lims = db.q("ad_limits", "select reason, max_spend_usd from ad_limits where scope_id=? and ad_id=? and effective_on<=? and reported_on<=? "
                        "order by effective_on, limit_id", (m["scope"]["scope_id"], m["ad_variant_id"], as_of, as_of))
            found = None
            for reason, mx in lims:
                mm = re.search(r"ontribution (?:is |of )?\$(\d+(?:\.\d+)?)", reason)
                if mm and "not approved" not in reason.lower():
                    found = (float(mm.group(1)), mx)
            if not found:
                rs.append("projected value without signed contribution terms")
            else:
                inc = 0.0 if isnan(req["incentive_cost_usd"]) else float(req["incentive_cost_usd"])
                proj = int(Fraction(str(found[1])) * raw["outcomes"] / Fraction(str(raw["spend"])) // 1)
                exp = proj * (found[0] - inc) - found[1]
                if abs(exp - p["value"]) > 0.011:
                    rs.append(f"projected net mismatch {m['ad_variant_id']}: got {p['value']}, recomputed {exp:.2f}")
        if p["status"] == "confirmed" and p["value"] is not None and raw["outcomes"]:
            if req["objective"] == "cost_per_outcome":
                exp = raw["spend"] / raw["outcomes"]
            elif req["objective"] == "max_confirmed_outcomes":
                exp = raw["outcomes"]
            else:
                v = req["outcome_value_usd"]
                v = parse_unit_values(req["question"]).get(m["ad_variant_id"]) if isnan(v) else float(v)
                inc = 0.0 if isnan(req["incentive_cost_usd"]) else float(req["incentive_cost_usd"])
                exp = None if v is None else raw["outcomes"] * (v - inc) - raw["spend"]
            if exp is not None and abs(exp - p["value"]) > 0.011:
                rs.append(f"primary mismatch {m['ad_variant_id']}/{m['scope']['scope_id']}: got {p['value']}, recomputed {exp:.2f}")
        if s["status"] == "confirmed" and raw["den"]:
            exp_rate = 100.0 * raw["num"] / raw["den"]
            if abs(exp_rate - s["value"]) > 0.011:
                rs.append(f"secondary mismatch {m['ad_variant_id']}/{m['scope']['scope_id']}: got {s['value']}, recomputed {exp_rate:.2f}")
            if s["meets_limit"] != passes(raw["num"], raw["den"], req["secondary_operator"], req["secondary_limit_pct"]):
                rs.append(f"meets_limit wrong for {m['ad_variant_id']}/{m['scope']['scope_id']}")
        if s["status"] in ("pending", "unavailable") and s["meets_limit"] is not None:
            rs.append("meets_limit must be null when secondary is not settled")
    for c in comps:
        if c.get("status") == "analyzed":
            arms = {a for (a,) in db.q("ab_tests", "select distinct arm_id from ab_tests where comparison_id=?", (c["comparison_id"],))}
            if not arms or not set(c["arms"]) <= arms:
                rs.append(f"analyzed comparison {c.get('comparison_id')} arms not found in ab_tests")
        elif c.get("status") == "proposed":
            if not all(c.get(k) for k in ("arms", "varied", "held_fixed", "decision_rule")):
                rs.append("proposed test missing arms/varied/held_fixed/decision_rule")
            if "estimated_cost_usd" in c:
                if abs(c["available_for_test_usd"] - unalloc) > 0.011:
                    rs.append("test available_for_test_usd does not equal unallocated rollout budget")
                if bool(c["fits_budget"]) != (c["estimated_cost_usd"] <= c["available_for_test_usd"]):
                    rs.append("fits_budget inconsistent with cost")
        else:
            rs.append("comparison status must be analyzed or proposed")
    for cr in creative:
        sid = cr.get("source_id")
        if sid:
            ok, rep = source_exists(db, sid, cases, scope_ids)
            if not ok:
                rs.append(f"creative source {sid} not found")
            elif rep and rep > as_of:
                rs.append(f"creative source {sid} after cutoff")
        if cr.get("ad_variant_id") not in valid_ad_ids and cr.get("ad_variant_id") is not None:
            rs.append(f"creative rec for unknown ad {cr.get('ad_variant_id')}")

    # ---------- Decision
    total = sum(a["allocation_usd"] for a in alloc)
    if any(a["allocation_usd"] <= 0 for a in alloc):
        dc.append("non-positive allocation")
    if total > budget + 0.01:
        dc.append(f"over budget: {total} > {budget}")
    if abs(total + unalloc - budget) > 0.011:
        dc.append(f"budget does not reconcile: {total}+{unalloc} != {budget}")
    by_scope: dict[str, float] = {}
    for a in alloc:
        sid, ad = a["scope"]["scope_id"], a["ad_variant_id"]
        by_scope[sid] = by_scope.get(sid, 0) + a["allocation_usd"]
        if sid not in scope_info:
            dc.append(f"allocation to scope outside case {sid}")
            continue
        if scope_info[sid][0] != 1:
            dc.append(f"allocation to ineligible scope {sid}")
        ad_row = db.q("ads", "select campaign_id, ad_source from ads where ad_id=?", (ad,))
        if not ad_row or ad_row[0][0] != req["campaign_id"] or ad_row[0][1] != "campaign":
            dc.append(f"ad {ad} is not a client ad for this campaign")
        lims = [x for (x,) in db.q("ad_limits", "select max_spend_usd from ad_limits where scope_id=? and ad_id=? and effective_on<=? and reported_on<=? "
                                     "and max_spend_usd is not null", (sid, ad, as_of, as_of))]
        if lims and a["allocation_usd"] > min(lims) + 0.01:
            dc.append(f"ad limit exceeded {ad}/{sid}: {a['allocation_usd']} > {min(lims)}")
        raw = raw_eval(db, req, ad, sid)
        if raw["outcomes"] in (None, 0):
            dc.append(f"funded {ad}/{sid} without confirmed outcomes")
        if raw["den"] in (None, 0):
            dc.append(f"funded {ad}/{sid} without settled secondary metric")
        elif not passes(raw["num"], raw["den"], req["secondary_operator"], req["secondary_limit_pct"]):
            dc.append(f"funded {ad}/{sid} violates secondary limit")
    for sid, amt in by_scope.items():
        cap = scope_info.get(sid, (None, None))[1]
        if not isnan(cap) and cap is not None and amt > cap + 0.01:
            dc.append(f"scope cap exceeded {sid}: {amt} > {cap}")
    return {"Evidence": ev, "Reasoning": rs, "Decision": dc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(ROOT / "output.csv"))
    ap.add_argument("--requests", default=str(ROOT / "dataset" / "marketing_requests.csv"))
    ap.add_argument("--dataset", default=str(ROOT / "dataset"))
    ap.add_argument("--report", default=str(HERE / "evaluation.md"))
    ap.add_argument("--usage", default=str(CODE / "traces" / "usage.json"))
    ap.add_argument("--usage-report", default=str(HERE / "usage_report.md"))
    ap.add_argument("--skip-sample-gold", action="store_true")
    a = ap.parse_args()

    db = DB(Path(a.dataset))
    reqs = pd.read_csv(a.requests)
    out = pd.read_csv(a.output, dtype={"case_id": str})
    valid_ads = {r[0] for r in db.q("ads", "select ad_id from ads")}

    glob = []
    if list(out.columns) != COLUMNS:
        glob.append(f"header mismatch: {list(out.columns)}")
    if len(out) != len(reqs):
        glob.append(f"row count {len(out)} != {len(reqs)} requests")
    if out.case_id.duplicated().any():
        glob.append("duplicate case_ids")
    if set(reqs.case_id) != set(out.case_id):
        glob.append("case_id coverage differs from requests")
    for col in JSON_COLS:
        for cid, v in zip(out.case_id, out[col]):
            try:
                if not isinstance(json.loads(v), list):
                    glob.append(f"{cid}.{col} is not a JSON array")
            except Exception:  # noqa: BLE001
                glob.append(f"{cid}.{col} invalid JSON")

    rowmap = out.set_index("case_id").to_dict("index")
    results = {}
    for req in reqs.to_dict("records"):
        row = rowmap.get(req["case_id"])
        results[req["case_id"]] = (evaluate_case(db, req, row, valid_ads) if row else
                                   {"Evidence": ["missing row"], "Reasoning": [], "Decision": []})

    # optional: agreement with the worked sample plans (development signal only)
    gold_line = ""
    if not a.skip_sample_gold:
        from campaignpilot.pipeline import process_case
        from campaignpilot.repo import Repo
        repo = Repo(a.dataset)
        sreq = pd.read_csv(Path(a.dataset) / "sample_marketing_requests.csv")
        gold = pd.read_csv(Path(a.dataset) / "sample_output.csv").set_index("case_id")
        ok_alloc = 0
        for r in sreq.to_dict("records"):
            row, _ = process_case(repo, r, None)
            g = {(x["ad_variant_id"], x["scope"]["scope_id"]): x["allocation_usd"] for x in json.loads(gold.loc[r["case_id"], "allocations_json"])}
            m = {(x["ad_variant_id"], x["scope"]["scope_id"]): x["allocation_usd"] for x in json.loads(row["allocations_json"])}
            ok_alloc += (g == m and abs(float(row["unallocated_budget_usd"]) - float(gold.loc[r["case_id"], "unallocated_budget_usd"])) < 0.01)
        gold_line = f"Agreement with the 37 worked sample plans (allocations and unallocated budget): **{ok_alloc}/{len(sreq)}**."

    n = len(results)
    cat_fail = {k: sum(1 for v in results.values() if v[k]) for k in ("Evidence", "Reasoning", "Decision")}
    passed = sum(1 for v in results.values() if not any(v.values()))
    lines = ["# Evaluation report", "",
             f"Cases evaluated: **{n}**. PASS: **{passed}**. FAIL: **{n - passed}**.", "",
             "Method: an independent evaluator re-derives spend, qualifying outcomes and secondary rates from the raw SQLite files "
             "(latest report published on or before `as_of`) and checks each output row. It does not reuse the agent's metric code.", "",
             f"Cases with failing checks: Evidence {cat_fail['Evidence']}, Reasoning {cat_fail['Reasoning']}, Decision {cat_fail['Decision']}.", ""]
    if gold_line:
        lines += [gold_line, ""]
    lines += ["Global contract checks (header, row count, case coverage, JSON arrays): " + ("PASS" if not glob else "FAIL: " + "; ".join(glob[:10])), "",
              "Checks. Evidence: ads/scopes retrieved, every cited source exists, nothing cited was published after `as_of`. "
              "Reasoning: primary and secondary values recomputed, `meets_limit` correct, completed comparisons exist, proposed-test cost/budget consistent. "
              "Decision: budget reconciles, no overspend, funded placements are eligible client ads within scope and ad limits, "
              "funded results are confirmed and meet the secondary limit.", "",
              "| case_id | verdict | Evidence | Reasoning | Decision |", "|---|---|---|---|---|"]
    for cid in reqs.case_id:
        v = results[cid]
        verdict = "PASS" if not any(v.values()) else "FAIL"
        cell = lambda k: "ok" if not v[k] else "; ".join(v[k])[:160].replace("|", "/")  # noqa: E731
        lines.append(f"| {cid} | {verdict} | {cell('Evidence')} | {cell('Reasoning')} | {cell('Decision')} |")
    Path(a.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"evaluation: {passed}/{n} PASS; global issues: {len(glob)}; report -> {a.report}")

    write_usage_report(Path(a.usage), Path(a.usage_report))
    sys.exit(0 if passed == n and not glob else 1)


def write_usage_report(usage_path: Path, dest: Path):
    if not usage_path.exists():
        dest.write_text("# Token usage report\n\nNo run metadata found. Re-run `python3 code/main.py` first.\n")
        return
    u = json.loads(usage_path.read_text())
    n = u["requests"]
    L = ["# Token usage and cost report", "",
         f"Source: final full-dataset run that produced `output.csv` ({n} requests, {u['seconds']} s wall time).", ""]
    llm = u.get("llm")
    if not llm or (llm["calls"] == 0 and llm["cache_hits"] == 0):
        L += ["## Result", "", "This run made **0 model calls**. All allocations, metrics, comparisons and rationales were produced by deterministic code, "
              "so there are no input/output tokens and the estimated cost is **$0.00** (cost per request $0.00).", "",
              "| Provider | Model | Calls | Input tokens | Output tokens | Total tokens | Avg tokens / request | Est. cost (USD) |", "|---|---|---|---|---|---|---|---|",
              f"| none | none | 0 | 0 | 0 | 0 | 0 | 0.00 |"]
    else:
        price_in = float(__import__("os").environ.get("PRICE_IN_PER_M", 0.0))
        price_out = float(__import__("os").environ.get("PRICE_OUT_PER_M", 0.0))
        tot = llm["input_tokens"] + llm["output_tokens"]
        cost = llm["input_tokens"] / 1e6 * price_in + llm["output_tokens"] / 1e6 * price_out
        L += ["| Provider | Model | Calls | Cache hits | Failed calls | Input tokens | Output tokens | Total tokens | Avg tokens / request | Est. cost (USD) | Cost / request |",
              "|---|---|---|---|---|---|---|---|---|---|---|",
              f"| {llm['provider']} | {llm['model']} | {llm['calls']} | {llm['cache_hits']} | {llm['failed_calls']} | {llm['input_tokens']} | {llm['output_tokens']} | "
              f"{tot} | {tot / n:.1f} | {cost:.4f} | {cost / n:.6f} |", "",
              f"Cases enriched by the model: {u['llm_enriched_cases']} of {n}. Pricing assumption: ${price_in}/M input and ${price_out}/M output tokens "
              "(set PRICE_IN_PER_M / PRICE_OUT_PER_M; the free tier is $0). Token counts come from the API's usageMetadata."]
    dest.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
