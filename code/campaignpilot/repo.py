"""Data access layer. Loads the SQLite sources once and exposes as_of-aware lookups."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


class Repo:
    def __init__(self, dataset_dir: str | Path):
        d = Path(dataset_dir)
        self.dir = d

        def load(db: str, table: str) -> pd.DataFrame:
            con = sqlite3.connect(d / f"{db}.sqlite")
            try:
                return pd.read_sql(f"select * from {table}", con)
            finally:
                con.close()

        self.ads = load("ads", "ads")
        self.scopes = load("case_scopes", "case_scopes")
        self.limits = load("ad_limits", "ad_limits")
        self.delivery = load("delivery_report", "delivery_report")
        self.outcomes = load("outcome_reports", "outcome_reports")
        self.secondary = load("secondary_reports", "secondary_reports")
        self.ab = load("ab_tests", "ab_tests")
        self.video = load("video_segment_metrics", "video_segment_metrics")
        self.briefs = {p.stem: p.read_text(encoding="utf-8") for p in (d / "campaign_briefs").glob("*.md")}

    # ---- brief -----------------------------------------------------------
    def brief_for(self, campaign_id: str) -> tuple[str, str] | tuple[None, None]:
        for name, text in self.briefs.items():
            if f"`{campaign_id}`" in text:
                return name, text
        return None, None

    # ---- scopes / deliveries --------------------------------------------
    def case_scopes(self, case_id: str) -> pd.DataFrame:
        return self.scopes[self.scopes.case_id == case_id].copy()

    def case_deliveries(self, scope_ids: list[str], as_of: str) -> pd.DataFrame:
        d = self.delivery[self.delivery.scope_id.isin(scope_ids)]
        return d[d.delivery_date <= as_of].copy()

    def ad(self, ad_id: str) -> dict | None:
        r = self.ads[self.ads.ad_id == ad_id]
        return None if r.empty else r.iloc[0].to_dict()

    # ---- reports visible at the cutoff ------------------------------------
    def latest_outcome(self, delivery_id: str, event: str, as_of: str) -> dict | None:
        o = self.outcomes[(self.outcomes.delivery_id == delivery_id) & (self.outcomes.event == event)
                          & (self.outcomes.reported_on <= as_of)]
        if o.empty:
            return None
        return o.sort_values(["reported_on", "report_id"]).iloc[-1].to_dict()

    def latest_funnel(self, delivery_id: str, as_of: str) -> list[dict]:
        o = self.outcomes[(self.outcomes.delivery_id == delivery_id) & (self.outcomes.stage == "funnel")
                          & (self.outcomes.reported_on <= as_of)]
        if o.empty:
            return []
        o = o.sort_values(["reported_on", "report_id"]).groupby("event").tail(1)
        return o.to_dict("records")

    def latest_secondary(self, delivery_id: str, metric: str, as_of: str) -> dict | None:
        s = self.secondary[(self.secondary.delivery_id == delivery_id) & (self.secondary.metric == metric)
                           & (self.secondary.reported_on <= as_of)]
        if s.empty:
            return None
        return s.sort_values(["reported_on", "report_id"]).iloc[-1].to_dict()

    def pending_secondary_later(self, delivery_id: str, metric: str, as_of: str) -> dict | None:
        """Report published after the cutoff. Used ONLY to explain why something is pending, never as evidence."""
        s = self.secondary[(self.secondary.delivery_id == delivery_id) & (self.secondary.metric == metric)
                           & (self.secondary.reported_on > as_of)]
        return None if s.empty else s.sort_values("reported_on").iloc[0][["reported_on"]].to_dict()

    def ad_limits(self, scope_id: str, ad_id: str, as_of: str) -> list[dict]:
        l = self.limits[(self.limits.scope_id == scope_id) & (self.limits.ad_id == ad_id)
                        & (self.limits.reported_on <= as_of) & (self.limits.effective_on <= as_of)]
        return l.to_dict("records")

    def ab_for(self, delivery_ids: list[str], as_of: str) -> pd.DataFrame:
        a = self.ab[self.ab.delivery_id.isin(delivery_ids) & (self.ab.reported_on <= as_of)]
        return a.copy()

    def ab_all(self, comparison_id: str) -> pd.DataFrame:
        return self.ab[self.ab.comparison_id == comparison_id].copy()

    def video_segments(self, delivery_id: str, as_of: str) -> pd.DataFrame:
        v = self.video[(self.video.delivery_id == delivery_id) & (self.video.reported_on <= as_of)]
        return v.sort_values("segment_start_ms").copy()
