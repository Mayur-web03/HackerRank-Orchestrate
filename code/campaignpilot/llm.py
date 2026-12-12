"""Optional Gemini enrichment (free tier friendly).

The LLM never touches numbers, allocations or limits. It only rewrites the rationale so it answers the
specific question asked, and may add creative recommendations grounded in the supplied copy/segments.
Anything malformed is dropped and the deterministic baseline is kept.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path


class Gemini:
    def __init__(self, cache_dir: Path, model: str | None = None, min_interval: float | None = None):
        self.key = os.environ.get("GEMINI_API_KEY", "")
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        self.min_interval = float(os.environ.get("GEMINI_MIN_INTERVAL", min_interval if min_interval is not None else 6.5))
        self.cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self.cache_hits = 0
        self.failures = 0
        self.in_tokens = 0
        self.out_tokens = 0
        self._last = 0.0

    @property
    def enabled(self) -> bool:
        return bool(self.key)

    def _post(self, body: dict) -> dict:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "x-goog-api-key": self.key})
        with urllib.request.urlopen(req, timeout=90) as r:
            return json.loads(r.read())

    def generate_json(self, prompt: str, image_path: Path | None = None) -> dict | None:
        h = hashlib.sha256((self.model + prompt + (str(image_path) if image_path else "")).encode()).hexdigest()[:24]
        cf = self.cache_dir / f"{h}.json"
        if cf.exists():
            self.cache_hits += 1
            return json.loads(cf.read_text())
        parts = [{"text": prompt}]
        if image_path and image_path.exists() and image_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            parts.append({"inline_data": {"mime_type": "image/jpeg" if image_path.suffix.lower() != ".png" else "image/png",
                                          "data": base64.b64encode(image_path.read_bytes()).decode()}})
        body = {"contents": [{"parts": parts}],
                "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"}}
        for attempt in range(4):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                resp = self._post(body)
                self.calls += 1
                um = resp.get("usageMetadata", {})
                self.in_tokens += um.get("promptTokenCount", 0)
                self.out_tokens += um.get("candidatesTokenCount", 0) + um.get("thoughtsTokenCount", 0)
                text = resp["candidates"][0]["content"]["parts"][0]["text"]
                data = json.loads(re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip())
                cf.write_text(json.dumps(data))
                return data
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 503):
                    time.sleep(10 * (attempt + 1))
                    continue
                break
            except Exception:
                break
        self.failures += 1
        return None

    def usage(self) -> dict:
        return {"provider": "Google", "model": self.model, "calls": self.calls, "cache_hits": self.cache_hits,
                "failed_calls": self.failures, "input_tokens": self.in_tokens, "output_tokens": self.out_tokens}


PROMPT = """You are a marketing analyst writing part of a campaign budget plan.
FACTS below are final and computed by code. Do NOT change numbers, allocations or limits and do not invent data.

REQUEST: {question}
FACTS: {facts}
AD COPY (funded/considered ads): {copy}

Return JSON with keys:
- "rationale": 2-4 plain sentences (max 650 characters) that answer what the request asks, using only the FACTS.
  Mention what would change the plan when a result is pending or a limit binds.
- "creative_recommendations": list (max 2) of {{"ad_variant_id","element","proposed_change","reference","reason"}}.
  Only if a specific line of copy or image detail visible to you could change the decision; "reference" must be the exact
  quoted copy line or image detail. Use [] if nothing is justified.
"""


def enrich(llm: Gemini, req: dict, facts: dict, copy: dict, valid_ads: set[str], image: Path | None = None) -> dict | None:
    if not llm or not llm.enabled:
        return None
    data = llm.generate_json(PROMPT.format(question=req["question"], facts=json.dumps(facts, ensure_ascii=False),
                                           copy=json.dumps(copy, ensure_ascii=False)), image)
    if not isinstance(data, dict):
        return None
    out = {}
    r = data.get("rationale")
    if isinstance(r, str) and 20 <= len(r) <= 1200:
        out["rationale"] = r.strip()
    recs = []
    for x in data.get("creative_recommendations") or []:
        if (isinstance(x, dict) and x.get("ad_variant_id") in valid_ads
                and all(isinstance(x.get(k), str) and x[k] for k in ("element", "proposed_change"))):
            recs.append({k: x[k] for k in ("ad_variant_id", "element", "proposed_change", "reference", "reason") if isinstance(x.get(k), str)})
    out["creative_recommendations"] = recs[:2]
    return out
