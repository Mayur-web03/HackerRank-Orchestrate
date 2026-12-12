"""Turn engine results into the exact output.csv JSON columns (deterministic baseline)."""
from __future__ import annotations

import math
import re

from .engine import Candidate, _fill_outcome, _fill_secondary
from .repo import Repo

TEST_WORDS = re.compile(r"\b(test|experiment|a/b|follow-up|opening|variant test)\b", re.I)


def _num(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), 2)


def _mmss(ms: int) -> str:
    s = int(round(ms / 1000))
    return f"{s // 60:02d}:{s % 60:02d}"


def primary_block(req: dict, c: Candidate) -> dict:
    obj = req["objective"]
    if c.proj_net is not None:
        return {"name": obj, "value": _num(c.proj_net), "unit": "USD", "status": "projected"}
    unit = {"cost_per_outcome": "USD", "net_value": "USD", "max_confirmed_outcomes": "count"}[obj]
    if c.outcome_status != "confirmed" or not c.outcomes:
        val, status = None, (c.outcome_status if c.outcome_status != "confirmed" else "unavailable")
    elif obj == "cost_per_outcome":
        val, status = _num(c.cpo), "confirmed"
    elif obj == "max_confirmed_outcomes":
        val, status = c.outcomes, "confirmed"
    else:
        val, status = (_num(c.net_per_usd * c.spend) if c.net_per_usd is not None else None), "confirmed"
        if val is None:
            status = "unavailable"
    return {"name": obj, "value": val, "unit": unit, "status": status}


def secondary_block(req: dict, c: Candidate) -> dict:
    return {
        "name": req["secondary_metric"], "value": _num(c.sec_value), "unit": "percent",
        "status": c.sec_status, "operator": req["secondary_operator"],
        "limit": float(req["secondary_limit_pct"]), "meets_limit": c.meets,
    }


def decision_metrics(req: dict, cands: list[Candidate]) -> list[dict]:
    out = []
    for c in sorted(cands, key=lambda c: (-c.allocation, c.scope_id, c.ad_id)):
        row = {
            "ad_variant_id": c.ad_id, "scope": {"scope_id": c.scope_id},
            "spend_usd": _num(c.spend), "qualifying_outcomes": c.outcomes,
            "primary": primary_block(req, c), "secondary": secondary_block(req, c),
        }
        if c.proj_net is not None:
            row.update({"reservation_price_usd": _num(c.price), "contribution_per_order_usd": _num(c.contrib),
                        "projected_outcomes": c.proj_outcomes})
        out.append(row)
    return out


def allocations(cands: list[Candidate]) -> list[dict]:
    return [{"ad_variant_id": c.ad_id, "scope": {"scope_id": c.scope_id}, "allocation_usd": c.allocation}
            for c in sorted(cands, key=lambda c: (-c.allocation, c.scope_id, c.ad_id)) if c.allocation]


def evidence_refs(repo: Repo, req: dict, cands: list[Candidate], comparisons: list[dict], creative: list[dict]) -> list[dict]:
    refs = [{"source_id": req["case_id"],
             "detail": f"{req['objective'].replace('_', ' ')} for {req['success_event'].replace('_', ' ')}. "
                       f"Budget ${req['budget_usd']:g}, evidence cutoff {req['as_of']}, "
                       f"{req['secondary_metric'].replace('_', ' ')} {req['secondary_operator']} {req['secondary_limit_pct']:g}%."}]
    seen = set()
    for c in cands:
        if c.scope_id not in seen:
            seen.add(c.scope_id)
            s = c.scope_row
            cap = s.get("max_spend_usd")
            where = s.get("region") or s.get("country")
            refs.append({"source_id": c.scope_id, "detail":
                         f"{'Eligible' if s.get('eligible') == 1 else 'Ineligible'} placement in {where}."
                         + (f" Spend cap ${cap:g}." if cap is not None and not _isnan(cap) else "")})
    for c in cands:
        for rid in c.outcome_refs:
            refs.append({"source_id": rid, "detail": f"Outcome report for {c.ad_id} in {c.scope_id}"
                         + (" (count pending at cutoff)" if c.outcome_status == "pending" else "")})
        for rid in c.sec_refs:
            tail = f"{c.sec_num} of {c.sec_den} over window" if c.sec_status in ("confirmed", "partial_window") else "not settled at cutoff"
            refs.append({"source_id": rid, "detail": f"{req['secondary_metric'].replace('_', ' ')} for {c.ad_id} in {c.scope_id}: {tail}"})
        for lim in c.caps.get("limits", []):
            refs.append({"source_id": lim["limit_id"], "detail": f"{c.ad_id} in {c.scope_id}: {lim['reason']} "
                         + (f"Max spend ${lim['max_spend_usd']:g}." if lim.get("max_spend_usd") is not None and not _isnan(lim["max_spend_usd"]) else "")})
    for cmp in comparisons:
        if cmp.get("comparison_id"):
            refs.append({"source_id": cmp["comparison_id"], "detail": "Completed comparison design and arm assignments"})
    for cr in creative:
        if cr.get("source_id"):
            refs.append({"source_id": cr["source_id"], "detail": cr.get("reason", "Creative evidence")})
    # de-duplicate, keep order
    uniq, keys = [], set()
    for r in refs:
        k = (r["source_id"], r["detail"])
        if k not in keys:
            keys.add(k)
            uniq.append(r)
    return uniq


def _isnan(x) -> bool:
    return isinstance(x, float) and math.isnan(x)


# ---- completed A/B tests ---------------------------------------------------
def analyzed_comparisons(repo: Repo, req: dict, cands: list[Candidate]) -> list[dict]:
    dids = [d for c in cands for d in c.delivery_ids]
    hits = repo.ab_for(dids, req["as_of"])
    out = []
    for cid in sorted(hits.comparison_id.unique()):
        t = repo.ab_all(cid)
        t = t[t.reported_on <= req["as_of"]]
        arms, arm_txt, varied, fixed = [], [], [], []
        for arm_id, g in t.groupby("arm_id"):
            arms.append(arm_id)
            tmp = Candidate("", "", g.delivery_id.tolist(), 0.0, {})
            tmp.spend = float(repo.delivery[repo.delivery.delivery_id.isin(tmp.delivery_ids)].spend_usd.sum())
            _fill_outcome(repo, tmp, req["success_event"], req["as_of"])
            _fill_secondary(repo, tmp, req["secondary_metric"], req["as_of"], None, req["secondary_operator"], float(req["secondary_limit_pct"]))
            cpo = f"${tmp.cpo:.2f} per outcome" if tmp.cpo else "cost per outcome unavailable"
            sec = (f"{tmp.sec_value:.2f}% ({'meets' if tmp.meets else 'misses'} limit)" if tmp.sec_value is not None
                   else f"{tmp.sec_status}")
            oc = tmp.outcomes if tmp.outcomes is not None else tmp.outcome_status
            arm_txt.append(f"{arm_id} ({', '.join(g.delivery_id)}): spend ${tmp.spend:.0f}, outcomes {oc}, {cpo}, "
                           f"{req['secondary_metric'].replace('_', ' ')} {sec}")
            varied.append(_first_sentences(g.iloc[0]["changed_element"], 2))
            fixed.append(_first_sentences(g.iloc[0]["held_fixed"], 1))
        out.append({
            "status": "analyzed", "comparison_id": cid, "arms": arms,
            "varied": list(dict.fromkeys(varied))[:2], "held_fixed": list(dict.fromkeys(fixed))[:1],
            "finding": " | ".join(arm_txt),
        })
    return out


def _first_sentences(text: str, n: int) -> str:
    """Compact an arm description: drop the 'This is the X arm in Y.' lead-in, cut at a word boundary."""
    t = text.strip()
    t = re.sub(r"^This is [^.]{0,120}\.\s*", "", t)
    if len(t) <= 280:
        return t
    return t[:280].rsplit(" ", 1)[0] + "..."


# ---- creative recommendation from video segments ----------------------------
CREATIVE_WORDS = re.compile(r"opening|creative|copy|video|headline|image|wording|message|timestamp|\btest\b|experiment|"
                            r"\bedit\b|brief|angle|framing|\bCTA\b|poster|scene", re.I)


def video_creative_recs(repo: Repo, req: dict, cands: list[Candidate]) -> list[dict]:
    recs, done = [], set()
    if not CREATIVE_WORDS.search(req["question"]):
        return recs
    ranked = sorted(cands, key=lambda c: (-c.allocation, c.scope_id, c.ad_id))
    for c in ranked:
        if c.ad_id in done:
            continue
        ad = repo.ad(c.ad_id)
        if not ad or not str(ad["media_path"]).endswith(".mp4"):
            continue
        for did in c.delivery_ids:
            seg = repo.video_segments(did, req["as_of"])
            if len(seg) < 2:
                continue
            seg = seg.assign(rate=100.0 * seg.cta_clicks.fillna(0) / seg.playbacks_at_start.clip(lower=1))
            first, best = seg.iloc[0], seg.loc[seg.rate.idxmax()]
            if best.segment_start_ms > 0 and best.rate > first.rate:
                ref = f"{_mmss(best.segment_start_ms)}–{_mmss(best.segment_end_ms)}"
                recs.append({
                    "ad_variant_id": c.ad_id, "element": "video opening", "reference": ref,
                    "proposed_change": f"Test opening the video with the {ref} moment instead of the current opening.",
                    "reason": f"CTA clicks per 100 playbacks were {best.rate:.1f} in {ref} versus {first.rate:.1f} in the first "
                              f"{_mmss(first.segment_end_ms)}. Engagement is a lead for a test, not proof of outcome lift.",
                    "source_id": best.segment_report_id,
                })
                done.add(c.ad_id)
                break
    return recs[:2]


# ---- proposed test --------------------------------------------------------
def proposed_test(req: dict, cands: list[Candidate], unallocated: float, creative: list[dict]) -> dict | None:
    q = req["question"]
    if not TEST_WORDS.search(q) or not re.search(r"\b(test|experiment|a/b)\b", q, re.I):
        return None
    sec = f"{req['secondary_metric'].replace('_', ' ')} stays {req['secondary_operator']} {float(req['secondary_limit_pct']):g}%"
    prim = {"cost_per_outcome": "cost per qualifying outcome", "net_value": "net value per dollar",
            "max_confirmed_outcomes": "confirmed outcomes"}[req["objective"]]
    if creative:
        arms = ["current opening", f"{creative[0]['reference']} moment shown first"]
        varied = ["opening scene"]
    else:
        arms, varied = ["current creative", "edited creative"], ["one creative element (headline, offer line or CTA)"]
    t = {"status": "proposed", "comparison_id": None, "arms": arms, "varied": varied,
         "held_fixed": ["audience", "copy", "CTA", "offer", "placement", "spend per arm"],
         "decision_rule": f"Switch if the edit lowers {prim} and {sec} after both arms settle."}
    m = re.search(r"\$(\d+(?:\.\d+)?)\s*(?:of media\s*)?(?:for|per)\s+each\s+arm", q, re.I) or \
        re.search(r"\$(\d+(?:\.\d+)?)\s*(?:minimum\s*)?per\s+arm", q, re.I)
    if m:
        per_arm = float(m.group(1))
        fees = sum(float(x) for x in re.findall(r"\$(\d+(?:\.\d+)?)\s*(?:one-time|setup|production)[a-z\s-]*fee", q, re.I))
        est = 2 * per_arm + fees
        t.update({"estimated_cost_usd": est, "available_for_test_usd": round(unallocated, 2), "fits_budget": est <= unallocated})
    return t


# ---- rationale --------------------------------------------------------------
def rationale(req: dict, cands: list[Candidate], unallocated: float) -> str:
    funded = sorted([c for c in cands if c.allocation], key=lambda c: -c.allocation)
    sec_name = req["secondary_metric"].replace("_", " ")
    lim = f"{req['secondary_operator']} {float(req['secondary_limit_pct']):g}%"
    parts = []
    if funded:
        bits = []
        for c in funded:
            m = f"${c.allocation} to {c.ad_id} in {c.scope_id}"
            if c.proj_net is not None:
                m += (f" (projected {c.proj_outcomes} orders at ${c.contrib:g} each, net ${c.proj_net:.2f} after the ${c.price:g} price, "
                      f"{sec_name} {c.sec_value:.1f}%)")
            elif req["objective"] == "net_value" and c.net_per_usd is not None:
                m += f" (net ${c.net_per_usd:.2f} per $1 spent, {sec_name} {c.sec_value:.1f}%)"
            elif c.cpo:
                m += f" (${c.cpo:.2f} per outcome, {sec_name} {c.sec_value:.1f}%)"
            bits.append(m)
        parts.append("Fund " + "; ".join(bits) + ".")
    else:
        parts.append("Hold the spend: no placement has confirmed results that clear the secondary limit.")
    why = {}
    for c in cands:
        if not c.allocation and c.exclusion:
            why.setdefault(c.exclusion, []).append(f"{c.ad_id}/{c.scope_id}")
    for r_, who in list(why.items())[:3]:
        parts.append(f"Not funded ({r_}): {', '.join(who[:3])}.")
    if unallocated > 0:
        parts.append(f"${unallocated:g} stays unallocated because no further eligible placement has room or evidence at {req['as_of']}.")
    parts.append(f"The {sec_name} limit is {lim}.")
    return " ".join(parts)
