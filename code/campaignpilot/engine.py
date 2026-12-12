"""Deterministic decision engine: evidence -> metrics -> eligibility -> allocation.

Everything that touches numbers (joins, rates, caps, budget) lives here so no LLM
can break a limit. Only data visible at `as_of` is used as evidence.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from fractions import Fraction

from .repo import Repo


@dataclass
class Candidate:
    scope_id: str
    ad_id: str
    delivery_ids: list[str]
    spend: float
    scope_row: dict
    # primary evidence
    outcome_status: str = "unavailable"      # confirmed | pending | unavailable
    outcomes: int | None = None
    outcome_refs: list[str] = field(default_factory=list)
    outcome_pending_until: str | None = None
    # secondary evidence
    sec_status: str = "unavailable"          # confirmed | pending | partial_window | unavailable
    sec_num: int | None = None
    sec_den: int | None = None
    sec_refs: list[str] = field(default_factory=list)
    sec_pending_until: str | None = None
    meets: bool | None = None
    # derived
    cpo: float | None = None
    net_per_usd: float | None = None
    # constraints / outcome of selection
    caps: dict = field(default_factory=dict)
    exclusion: str | None = None
    allocation: int = 0
    # full-budget-alternative (projected net value) mode
    price: float | None = None
    contrib: float | None = None
    proj_outcomes: int | None = None
    proj_net: float | None = None

    @property
    def sec_value(self) -> float | None:
        if self.sec_num is None or not self.sec_den:
            return None
        return 100.0 * self.sec_num / self.sec_den


def _meets(num: int, den: int, op: str, limit: float) -> bool:
    rate = Fraction(100 * num, den)
    lim = Fraction(str(limit))
    return rate <= lim if op == "<=" else rate >= lim


def parse_unit_values(question: str) -> dict[str, float]:
    """Net-value cases sometimes state per-ad signed contribution only in the question text."""
    vals: dict[str, float] = {}
    for m in re.finditer(r"\$(\d+(?:\.\d+)?)\s+(?:per [a-z ]+? )?for (ad_\d+)", question):
        vals[m.group(2)] = float(m.group(1))
    for m in re.finditer(r"(ad_\d+)[^.$]{0,40}\$(\d+(?:\.\d+)?)", question):
        vals.setdefault(m.group(1), float(m.group(2)))
    for m in re.finditer(r"\$(\d+(?:\.\d+)?)\s+(?:for|and)\s+(?:ad_\d+\s+and\s+\$\d+(?:\.\d+)?\s+for\s+)?(ad_\d+)", question):
        vals.setdefault(m.group(2), float(m.group(1)))
    return vals


def build_candidates(repo: Repo, req: dict) -> tuple[list[Candidate], dict]:
    case_id, as_of, campaign = req["case_id"], req["as_of"], req["campaign_id"]
    event, metric = req["success_event"], req["secondary_metric"]
    scopes = repo.case_scopes(case_id)
    scope_rows = {r["scope_id"]: r for r in scopes.to_dict("records")}
    deliveries = repo.case_deliveries(list(scope_rows), as_of)
    ctx = {"scopes": scope_rows, "n_deliveries": len(deliveries), "excluded_deliveries": []}

    # expected review window for the metric = longest window published for this case's deliveries
    sec_all = repo.secondary[repo.secondary.delivery_id.isin(deliveries.delivery_id) & (repo.secondary.metric == metric)]
    expected_window = int(sec_all.window_days.max()) if not sec_all.empty else None

    cands: dict[tuple[str, str], Candidate] = {}
    for d in deliveries.to_dict("records"):
        ad = repo.ad(d["ad_id"])
        if not ad or ad["ad_source"] != "campaign" or ad["campaign_id"] != campaign:
            ctx["excluded_deliveries"].append((d["delivery_id"], "not a campaign ad for this brief"))
            continue
        key = (d["scope_id"], d["ad_id"])
        c = cands.setdefault(key, Candidate(d["scope_id"], d["ad_id"], [], 0.0, scope_rows[d["scope_id"]]))
        c.delivery_ids.append(d["delivery_id"])
        c.spend += float(d["spend_usd"])

    for c in cands.values():
        _fill_outcome(repo, c, event, as_of)
        _fill_secondary(repo, c, metric, as_of, expected_window, req["secondary_operator"], float(req["secondary_limit_pct"]))
        for lim in repo.ad_limits(c.scope_id, c.ad_id, as_of):
            c.caps.setdefault("limits", []).append(lim)
    return sorted(cands.values(), key=lambda x: (x.scope_id, x.ad_id)), ctx


def _fill_outcome(repo: Repo, c: Candidate, event: str, as_of: str) -> None:
    total, status, pend = 0, "confirmed", None
    for did in c.delivery_ids:
        rep = repo.latest_outcome(did, event, as_of)
        if rep is None:
            status = "unavailable"
            break
        c.outcome_refs.append(rep["report_id"])
        if rep["count"] is None or (isinstance(rep["count"], float) and math.isnan(rep["count"])):
            status = "pending" if status != "unavailable" else status
            pend = rep.get("settles_on")
        else:
            total += int(rep["count"])
    c.outcome_status = status
    c.outcomes = total if status == "confirmed" else None
    c.outcome_pending_until = pend if status == "pending" else None
    if c.outcomes:
        c.cpo = c.spend / c.outcomes


def _fill_secondary(repo: Repo, c: Candidate, metric: str, as_of: str, expected_window: int | None,
                    op: str, limit: float) -> None:
    num_t, den_t, status, pend = 0, 0, "confirmed", None
    for did in c.delivery_ids:
        rep = repo.latest_secondary(did, metric, as_of)
        if rep is None:
            status = "unavailable"
            break
        c.sec_refs.append(rep["report_id"])
        num, den = rep["numerator"], rep["denominator"]
        if num is None or (isinstance(num, float) and math.isnan(num)):
            status = "pending"
            pend = rep.get("settles_on")
            continue
        if expected_window and rep["window_days"] < expected_window and status == "confirmed":
            status = "partial_window"
        num_t += int(num)
        den_t += int(den)
    if status in ("confirmed", "partial_window") and den_t == 0:
        status = "unavailable"
    c.sec_status = status
    if status in ("confirmed", "partial_window"):
        c.sec_num, c.sec_den = num_t, den_t
    if status == "confirmed":
        c.meets = _meets(num_t, den_t, op, limit)
    c.sec_pending_until = pend if status == "pending" else None


def score_and_allocate(req: dict, cands: list[Candidate]) -> dict:
    """Rank eligible candidates and fill budget greedily within scope/ad/capacity caps."""
    budget = float(req["budget_usd"])
    objective = req["objective"]
    unit_vals = parse_unit_values(req["question"])
    value = req.get("outcome_value_usd")
    value = None if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)
    inc = req.get("incentive_cost_usd")
    inc = 0.0 if inc is None or (isinstance(inc, float) and math.isnan(inc)) else float(inc)

    full_alt = objective == "net_value" and "full-budget alternatives" in req["question"]
    if full_alt:
        return _allocate_full_alternatives(req, cands, inc)

    for c in cands:
        v = value if value is not None else unit_vals.get(c.ad_id)
        if objective == "net_value" and v is not None and c.outcomes and c.spend > 0:
            c.net_per_usd = (c.outcomes * (v - inc) - c.spend) / c.spend

    def reason(c: Candidate) -> str | None:
        if c.scope_row.get("eligible") != 1:
            return "scope is not eligible for this client"
        if c.outcome_status == "pending":
            return "primary outcome report still pending at cutoff"
        if c.outcome_status != "confirmed":
            return "no usable outcome report at cutoff"
        if not c.outcomes:
            return "no qualifying outcomes recorded"
        if c.sec_status == "pending":
            return "secondary metric report still pending at cutoff"
        if c.sec_status == "partial_window":
            return "secondary metric covers only part of the review window"
        if c.sec_status != "confirmed":
            return "no usable secondary metric at cutoff"
        if c.meets is not True:
            return "fails the secondary metric limit"
        if objective == "net_value" and (c.net_per_usd is None or c.net_per_usd <= 0):
            return "no positive net contribution"
        return None

    for c in cands:
        c.exclusion = reason(c)
    eligible = [c for c in cands if c.exclusion is None]
    if objective == "net_value" and all(c.net_per_usd is not None for c in eligible):
        eligible.sort(key=lambda c: (-c.net_per_usd, c.scope_id, c.ad_id))
    else:
        eligible.sort(key=lambda c: (c.cpo, c.scope_id, c.ad_id))

    scope_left = {c.scope_id: c.scope_row.get("max_spend_usd") for c in cands}
    remaining = budget
    for c in eligible:
        caps = {"budget": remaining}
        sl = scope_left[c.scope_id]
        if sl is not None and not (isinstance(sl, float) and math.isnan(sl)):
            caps["scope_cap"] = sl
        for lim in c.caps.get("limits", []):
            if lim.get("max_spend_usd") is not None and not _isnan(lim["max_spend_usd"]):
                caps["ad_limit"] = min(caps.get("ad_limit", 1e18), float(lim["max_spend_usd"]))
            if lim.get("remaining_capacity") is not None and not _isnan(lim["remaining_capacity"]) and c.cpo:
                caps["capacity"] = min(caps.get("capacity", 1e18), float(lim["remaining_capacity"]) * c.cpo)
        amt = int(math.floor(min(caps.values()) + 1e-9))
        c.exclusion = None
        if amt <= 0:
            c.exclusion = "no room left under budget or caps"
            continue
        c.allocation = amt
        remaining -= amt
        if scope_left[c.scope_id] is not None and not _isnan(scope_left[c.scope_id]):
            scope_left[c.scope_id] -= amt
    return {"unallocated": round(remaining, 2), "eligible_order": [(c.scope_id, c.ad_id) for c in eligible]}


def _isnan(x) -> bool:
    return isinstance(x, float) and math.isnan(x)


CONTRIB_RE = re.compile(r"[Cc]ontribution (?:is |of )?\$(\d+(?:\.\d+)?)")


def _contribution(c: Candidate):
    """Signed per-order contribution + reservation price from the latest ad limit effective at the cutoff."""
    best = None
    for lim in sorted(c.caps.get("limits", []), key=lambda l: (l["effective_on"], l["limit_id"])):
        m = CONTRIB_RE.search(lim["reason"])
        if m and "not approved" not in lim["reason"].lower():
            best = (lim, float(m.group(1)))
    return best


def _allocate_full_alternatives(req: dict, cands: list[Candidate], inc: float) -> dict:
    """Net-value cases where each ad has one full-budget reservation: pick at most one with positive projected net value."""
    budget = float(req["budget_usd"])
    for c in cands:
        found = _contribution(c)
        c.exclusion = None
        if c.scope_row.get("eligible") != 1:
            c.exclusion = "scope is not eligible for this client"
        elif c.outcome_status != "confirmed" or not c.outcomes or c.spend <= 0:
            c.exclusion = "no usable historical outcome evidence at cutoff"
        elif c.sec_status != "confirmed":
            c.exclusion = "secondary metric not settled at cutoff"
        elif c.meets is not True:
            c.exclusion = "fails the secondary metric limit"
        elif not found or found[0].get("max_spend_usd") is None:
            c.exclusion = "no signed contribution terms effective at cutoff"
        if found and found[0].get("max_spend_usd") is not None and c.outcomes and c.spend > 0:
            lim, contrib = found
            c.price, c.contrib = float(lim["max_spend_usd"]), contrib
            c.proj_outcomes = int(Fraction(str(c.price)) * c.outcomes / Fraction(str(c.spend)) // 1)
            c.proj_net = c.proj_outcomes * (contrib - inc) - c.price
    ok = [c for c in cands if c.exclusion is None and c.proj_net is not None and c.proj_net > 0 and c.price <= budget]
    for c in cands:
        if c.exclusion is None and c not in ok:
            c.exclusion = "projected net value is not positive" if (c.proj_net is not None and c.proj_net <= 0) else "reservation exceeds budget"
    ok.sort(key=lambda c: (-c.proj_net, c.scope_id, c.ad_id))
    remaining = budget
    if ok:
        best = ok[0]
        cap = best.scope_row.get("max_spend_usd")
        if cap is None or _isnan(cap) or best.price <= cap:
            best.allocation = int(best.price)
            remaining -= best.allocation
        for c in ok[1:]:
            c.exclusion = "full-budget alternative; a better reservation was chosen"
    return {"unallocated": round(remaining, 2), "eligible_order": [(c.scope_id, c.ad_id) for c in ok]}
