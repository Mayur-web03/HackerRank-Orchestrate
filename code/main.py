#!/usr/bin/env python3
"""CampaignPilot entrypoint.  Run from the repository root:  python3 code/main.py

Deterministic by default. Add --llm (needs GEMINI_API_KEY) to enrich rationale/creative notes via Gemini.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402

from campaignpilot.llm import Gemini  # noqa: E402
from campaignpilot.pipeline import COLUMNS, process_case  # noqa: E402
from campaignpilot.repo import Repo  # noqa: E402


def load_env():
    env = HERE / ".env"
    if env.exists():
        import os
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def main():
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default=str(ROOT / "dataset" / "marketing_requests.csv"))
    ap.add_argument("--out", default=str(ROOT / "output.csv"))
    ap.add_argument("--dataset", default=str(ROOT / "dataset"))
    ap.add_argument("--traces", default=str(HERE / "traces"))
    ap.add_argument("--llm", action="store_true", help="enrich rationale/creative notes with Gemini")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    repo = Repo(a.dataset)
    reqs = pd.read_csv(a.requests)
    if a.limit:
        reqs = reqs.head(a.limit)
    traces = Path(a.traces)
    traces.mkdir(parents=True, exist_ok=True)
    llm = Gemini(traces / "llm_cache") if a.llm else None
    if a.llm and not llm.enabled:
        print("GEMINI_API_KEY not set; running deterministic only", file=sys.stderr)

    t0 = time.time()
    rows, ledgers = [], []
    for i, req in enumerate(reqs.to_dict("records"), 1):
        row, ledger = process_case(repo, req, llm)
        rows.append(row)
        ledgers.append(ledger)
        if i % 50 == 0:
            print(f"{i}/{len(reqs)} cases", file=sys.stderr)

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with open(traces / "decisions.jsonl", "w", encoding="utf-8") as f:
        for l in ledgers:
            f.write(json.dumps(l, ensure_ascii=False) + "\n")
    usage = {"requests": len(rows), "seconds": round(time.time() - t0, 1),
             "llm": llm.usage() if llm else None, "llm_enriched_cases": sum(l["llm_used"] for l in ledgers)}
    (traces / "usage.json").write_text(json.dumps(usage, indent=2))
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
