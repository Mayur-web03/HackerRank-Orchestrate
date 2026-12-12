"""Per-case orchestration: brief -> evidence -> engine -> render -> (optional LLM) -> row + ledger."""
from __future__ import annotations

import json
from pathlib import Path

from . import render
from .engine import build_candidates, score_and_allocate
from .llm import Gemini, enrich
from .repo import Repo

COLUMNS = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
           "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]


def dumps(x) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def process_case(repo: Repo, req: dict, llm: Gemini | None = None) -> tuple[dict, dict]:
    brief_name, _ = repo.brief_for(req["campaign_id"])
    cands, ctx = build_candidates(repo, req)
    res = score_and_allocate(req, cands)
    unalloc = res["unallocated"]

    comparisons = render.analyzed_comparisons(repo, req, cands)
    creative = render.video_creative_recs(repo, req, cands)
    test = render.proposed_test(req, cands, unalloc, creative)
    if test:
        comparisons.append(test)
    rationale = render.rationale(req, cands, unalloc)

    llm_used = False
    if llm and llm.enabled:
        funded = [c for c in cands if c.allocation] or cands[:2]
        facts = {"allocations": render.allocations(cands), "unallocated_budget_usd": unalloc,
                 "metrics": render.decision_metrics(req, cands)[:6],
                 "exclusions": {f"{c.ad_id}/{c.scope_id}": c.exclusion for c in cands if c.exclusion},
                 "objective": req["objective"], "secondary": f"{req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%"}
        copy = {}
        for c in funded:
            ad = repo.ad(c.ad_id)
            if ad:
                copy[c.ad_id] = {"copy": ad["ad_copy"], "cta": ad["cta"]}
        image = None
        for c in funded:
            ad = repo.ad(c.ad_id)
            if ad and str(ad["media_path"]).lower().endswith((".jpg", ".jpeg", ".png")):
                image = repo.dir / ad["media_path"]
                break
        e = enrich(llm, req, facts, copy, {c.ad_id for c in cands}, image)
        if e:
            llm_used = True
            rationale = e.get("rationale", rationale)
            if not creative and e.get("creative_recommendations"):
                creative = e["creative_recommendations"]

    row = {
        "case_id": req["case_id"],
        "allocations_json": dumps(render.allocations(cands)),
        "unallocated_budget_usd": int(unalloc) if float(unalloc).is_integer() else round(unalloc, 2),
        "decision_metrics_json": dumps(render.decision_metrics(req, cands)),
        "creative_recommendations_json": dumps(creative),
        "comparisons_json": dumps(comparisons),
        "evidence_refs_json": dumps(render.evidence_refs(repo, req, cands, comparisons, creative)),
        "rationale": rationale,
    }
    ledger = {
        "case_id": req["case_id"], "campaign_id": req["campaign_id"], "as_of": req["as_of"], "brief": brief_name,
        "objective": req["objective"], "budget_usd": req["budget_usd"], "scopes_considered": list(ctx["scopes"]),
        "deliveries_considered": ctx["n_deliveries"], "excluded_deliveries": ctx["excluded_deliveries"],
        "candidates": [{"ad_id": c.ad_id, "scope_id": c.scope_id, "deliveries": c.delivery_ids, "spend": c.spend,
                        "outcome_status": c.outcome_status, "outcomes": c.outcomes, "cpo": c.cpo,
                        "sec_status": c.sec_status, "sec_value": c.sec_value, "meets": c.meets,
                        "exclusion": c.exclusion, "allocation": c.allocation,
                        "caps": {k: v for k, v in c.caps.items() if k != "limits"},
                        "limit_ids": [l["limit_id"] for l in c.caps.get("limits", [])]} for c in cands],
        "funding_order": res["eligible_order"], "unallocated_usd": unalloc, "llm_used": llm_used,
    }
    return row, ledger
