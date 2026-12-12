#!/usr/bin/env python3
"""Brier calibration ledger for probabilistic predictions.

Wires probabilistic predictions (session calls, model/strategy specs)
into an append-only prediction ledger and scores them honestly:
  Brier = mean((p - outcome)^2), log loss, calibration bins, ECE,
  Brier skill vs base-rate climatology, breakdowns by source/session/
  symbol/event, and a down-only calibrated probability suggestion
  (calibration may only shrink a stated probability, never raise it).

Invariants (fail-closed):
  * probability must be a finite real in [0,1]; bool/NaN/inf/str rejected.
  * every prediction needs: kind (session|spec), event, probability,
    source, resolve_by (ISO). War games also need session+symbol;
    spec verdicts also need spec_id. Missing -> ValueError, nothing written.
  * ids are content hashes; re-registering identical prediction is idempotent.
  * outcomes resolve exactly once; second resolve raises. Outcome must be
    0/1 (bool accepted as 0/1? NO — bool rejected, must be int 0/1 or float 0.0/1.0).
  * ledger is append-only JSONL under flock; corrupt line -> raise, never skip
    silently (a skipped line would flatter the score).
  * thin samples are labelled, never presented as calibrated: n<10 thin,
    10-39 developing, >=40 established (n>=40 before calibration claims).
  * no network, no terminal writes, stdlib only.
"""
from __future__ import annotations
import argparse, fcntl, hashlib, json, math, os, sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

KINDS = ("session", "spec")
SESSIONS = ("asia", "london", "ny1", "ny2", "morning")
EPS = 1e-6

def _prob(v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"probability must be numeric, got {type(v).__name__}")
    p = float(v)
    if not math.isfinite(p) or p < 0.0 or p > 1.0:
        raise ValueError(f"probability out of [0,1]: {v!r}")
    return p

def _req_str(d: Dict[str, Any], k: str) -> str:
    v = d.get(k)
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"missing required field: {k}")
    return v.strip()

def _parse_iso(s: str) -> datetime:
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        raise ValueError(f"bad ISO timestamp: {s!r}")
    if dt.tzinfo is None:
        raise ValueError(f"timestamp must carry timezone: {s!r}")
    return dt

def validate_prediction(d: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(d, dict):
        raise ValueError("prediction must be an object")
    kind = _req_str(d, "kind").lower()
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    rec: Dict[str, Any] = {
        "kind": kind,
        "event": _req_str(d, "event"),
        "probability": _prob(d.get("probability")),
        "source": _req_str(d, "source"),
        "resolve_by": _parse_iso(_req_str(d, "resolve_by")).isoformat(),
    }
    if kind == "session":
        sess = _req_str(d, "session").lower()
        if sess not in SESSIONS:
            raise ValueError(f"session must be one of {SESSIONS}")
        rec["session"] = sess
        rec["symbol"] = _req_str(d, "symbol").upper()
    else:
        rec["spec_id"] = _req_str(d, "spec_id")
    n = d.get("sample_n")
    if n is not None:
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError("sample_n must be a non-negative int")
        rec["sample_n"] = n
    if d.get("note") is not None:
        rec["note"] = str(d["note"])[:500]
    # Identity excludes note/sample_n: rewording a call cannot inflate n.
    ident = {k: rec[k] for k in rec if k not in ("note", "sample_n")}
    rec["prediction_id"] = hashlib.sha256(
        json.dumps(ident, sort_keys=True).encode()).hexdigest()[:16]
    supplied = d.get("prediction_id")
    if supplied is not None and supplied != rec["prediction_id"]:
        raise ValueError("prediction_id mismatch: forged or stale id refused")
    return rec

def _identity_key(rec: Dict[str, Any]) -> tuple:
    return (rec.get("kind"), rec.get("event"), rec.get("session"),
            rec.get("symbol"), rec.get("spec_id"), rec.get("resolve_by"))

# ---- adapters: wire existing verdict shapes in, fail-closed ----
def from_session_verdict(v: Dict[str, Any]) -> Dict[str, Any]:
    """War-game verdict card -> prediction. Expects probability fields:
    {session, symbol, event, probability, sample_n?, resolve_by, source?}"""
    if not isinstance(v, dict):
        raise ValueError("session verdict must be an object")
    return validate_prediction({
        "kind": "session", "session": v.get("session"), "symbol": v.get("symbol"),
        "event": v.get("event"), "probability": v.get("probability"),
        "sample_n": v.get("sample_n"), "resolve_by": v.get("resolve_by"),
        "source": v.get("source") or "session-call", "note": v.get("bias"),
        "prediction_id": v.get("prediction_id")})

def from_strategy_spec(s: Dict[str, Any]) -> Dict[str, Any]:
    """Strategy spec (PENDING_HUMAN_GATE) -> prediction that it survives
    validation. Requires explicit predicted_pass_probability — never invents one."""
    if not isinstance(s, dict):
        raise ValueError("strategy spec must be an object")
    if "predicted_pass_probability" not in s:
        raise ValueError("strategy spec lacks predicted_pass_probability; refusing to invent one")
    return validate_prediction({
        "kind": "spec", "spec_id": s.get("spec_id") or s.get("id"),
        "event": s.get("event") or "survives_validation",
        "probability": s.get("predicted_pass_probability"),
        "sample_n": s.get("sample_n"), "resolve_by": s.get("resolve_by"),
        "source": s.get("source") or "strategy-spec",
        "prediction_id": s.get("prediction_id")})

class BrierLedger:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    @staticmethod
    def _validate_rows(rows):
        preds, keys, resolved = {}, {}, set()
        for i, r in enumerate(rows, 1):
            if not isinstance(r, dict) or r.get("type") not in ("prediction", "resolution"):
                raise ValueError(f"invalid ledger row {i}; refusing partial ledger")
            if r["type"] == "prediction":
                rec = validate_prediction(r)  # always; recomputes + checks id
                if rec["prediction_id"] != r.get("prediction_id"):
                    raise ValueError(f"forged prediction_id ledger row {i}")
                reg = _parse_iso(_req_str(r, "registered_at"))
                if reg >= _parse_iso(rec["resolve_by"]):
                    raise ValueError(f"hindsight prediction ledger row {i}")
                k = _identity_key(rec)
                if rec["prediction_id"] in preds or k in keys:
                    raise ValueError(f"duplicate prediction ledger row {i}")
                preds[rec["prediction_id"]] = {**rec, "registered_at": r["registered_at"]}
                keys[k] = rec["prediction_id"]
            else:
                pid = r.get("prediction_id")
                if pid not in preds:
                    raise ValueError(f"resolution for unknown prediction row {i}")
                if pid in resolved:
                    raise ValueError(f"duplicate resolution ledger row {i}")
                if isinstance(r.get("outcome"), bool) or r.get("outcome") not in (0, 1):
                    raise ValueError(f"invalid outcome ledger row {i}")
                res_at = _parse_iso(_req_str(r, "resolved_at"))
                late = res_at > _parse_iso(preds[pid]["resolve_by"])
                if r.get("late") is not late:
                    raise ValueError(f"late flag mismatch ledger row {i}")
                resolved.add(pid)
        return rows

    @staticmethod
    def _parse_lines(lines):
        rows = []
        for i, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                raise ValueError(f"corrupt ledger line {i}; refusing to score partial ledger")
        return BrierLedger._validate_rows(rows)

    def _rows(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.path):
            return []
        with open(self.path, encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            return self._parse_lines(f.readlines())

    def _locked_update(self, fn):
        # Exclusive lock held across read-check-append: no check-then-append race.
        with open(self.path, "a+", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            rows = self._parse_lines(f.readlines())
            row, result = fn(rows)
            if row is not None:
                f.seek(0, os.SEEK_END)
                f.write(json.dumps(row, sort_keys=True) + "\n")
                f.flush(); os.fsync(f.fileno())
            return result

    def register(self, pred: Dict[str, Any], *, now: Optional[datetime] = None) -> Dict[str, Any]:
        rec = validate_prediction(pred)  # never trust supplied prediction_id
        now = now or datetime.now(timezone.utc)
        if now.tzinfo is None:
            raise ValueError("now must carry timezone")
        if now >= _parse_iso(rec["resolve_by"]):
            raise ValueError("hindsight registration refused: at/after resolve_by")
        def fn(rows):
            for r in rows:
                if r.get("type") != "prediction":
                    continue
                if _identity_key(r) == _identity_key(rec):
                    if r["probability"] != rec["probability"]:
                        raise ValueError("conflicting probability for same prediction identity")
                    return None, {**r, "duplicate": True}
            row = {"type": "prediction", **rec, "registered_at": now.isoformat()}
            return row, row
        return self._locked_update(fn)

    def resolve(self, prediction_id: str, outcome: Any, *,
                now: Optional[datetime] = None, evidence: str = "") -> Dict[str, Any]:
        if isinstance(outcome, bool) or outcome not in (0, 1, 0.0, 1.0):
            raise ValueError("outcome must be 0 or 1")
        now = now or datetime.now(timezone.utc)
        if now.tzinfo is None:
            raise ValueError("now must carry timezone")
        def fn(rows):
            preds = {r["prediction_id"]: r for r in rows if r.get("type") == "prediction"}
            if prediction_id not in preds:
                raise ValueError(f"unknown prediction_id {prediction_id}")
            if any(r.get("type") == "resolution" and r["prediction_id"] == prediction_id for r in rows):
                raise ValueError("already resolved; outcomes are immutable")
            row = {"type": "resolution", "prediction_id": prediction_id,
                   "outcome": int(outcome), "resolved_at": now.isoformat(),
                   "late": now > _parse_iso(preds[prediction_id]["resolve_by"]),
                   "evidence": str(evidence)[:500]}
            return row, row
        return self._locked_update(fn)

    def scored(self) -> List[Dict[str, Any]]:
        rows = self._rows()
        preds = {r["prediction_id"]: r for r in rows if r.get("type") == "prediction"}
        return [{**preds[r["prediction_id"]], "outcome": r["outcome"], "late": r["late"]}
                for r in rows if r.get("type") == "resolution"]

    def pending(self, *, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
        rows = self._rows()
        done = {r["prediction_id"] for r in rows if r.get("type") == "resolution"}
        now = now or datetime.now(timezone.utc)
        return [{**r, "overdue": now > _parse_iso(r["resolve_by"])}
                for r in rows if r.get("type") == "prediction"
                and r["prediction_id"] not in done]

def _label(n: int) -> str:
    return "thin" if n < 10 else "developing" if n < 40 else "established"

def _bin_idx(p: float) -> int:
    return min(int(_prob(p) * 10), 9)

def _valid_scored(rows):
    out=[]
    for r in rows:
        if not isinstance(r, dict): raise ValueError("scored row must be object")
        o=r.get("outcome")
        if isinstance(o,bool) or o not in (0,1,0.0,1.0): raise ValueError("outcome must be 0 or 1")
        out.append({**r,"probability":_prob(r.get("probability")),"outcome":int(o)})
    return out

def score_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    rows=_valid_scored(rows); n = len(rows)
    if n == 0:
        return {"n": 0, "label": "thin", "brier": None}
    brier = sum((r["probability"] - r["outcome"]) ** 2 for r in rows) / n
    base = sum(r["outcome"] for r in rows) / n
    clim = sum((base - r["outcome"]) ** 2 for r in rows) / n
    ll = -sum(r["outcome"] * math.log(max(r["probability"], EPS)) +
              (1 - r["outcome"]) * math.log(max(1 - r["probability"], EPS))
              for r in rows) / n
    bins = []
    for idx in range(10):
        lo, hi = idx / 10, (idx + 1) / 10
        b = [r for r in rows if _bin_idx(r["probability"]) == idx]
        if b:
            bins.append({"lo": round(lo, 1), "hi": round(hi, 1), "n": len(b),
                         "mean_p": round(sum(r["probability"] for r in b) / len(b), 4),
                         "observed": round(sum(r["outcome"] for r in b) / len(b), 4)})
    ece = sum(b["n"] / n * abs(b["mean_p"] - b["observed"]) for b in bins)
    return {"n": n, "label": _label(n), "brier": round(brier, 6),
            "base_rate": round(base, 4),
            "brier_skill_vs_climatology": round(1 - brier / clim, 4) if clim > 0 else None,
            "log_loss": round(ll, 6), "ece": round(ece, 4), "bins": bins,
            "late_resolutions": sum(1 for r in rows if r.get("late"))}

def report(ledger: BrierLedger) -> Dict[str, Any]:
    rows = ledger.scored()
    rep: Dict[str, Any] = {"overall": score_rows(rows), "by": {}}
    for key in ("kind", "source", "session", "symbol", "event"):
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            if r.get(key) is not None:
                groups.setdefault(str(r[key]), []).append(r)
        if groups:
            rep["by"][key] = {g: score_rows(v) for g, v in sorted(groups.items())}
    rep["pending"] = len(ledger.pending())
    rep["overdue"] = sum(1 for r in ledger.pending() if r["overdue"])
    return rep

def calibrated_probability(p: Any, rows: List[Dict[str, Any]], *, prior_strength: float = 10.0) -> Dict[str, Any]:
    """Down-only calibration: shrink toward the observed rate of p's bin
    (Beta prior centred on p), then cap at raw p. Never raises a probability."""
    p = _prob(p)
    if isinstance(prior_strength, bool) or not isinstance(prior_strength, (int, float)) \
            or not math.isfinite(float(prior_strength)) or float(prior_strength) <= 0:
        raise ValueError("prior_strength must be finite and > 0")
    prior_strength = float(prior_strength)
    rows = _valid_scored(rows)
    b = [r for r in rows if _bin_idx(r["probability"]) == _bin_idx(p)]
    n, hits = len(b), sum(r["outcome"] for r in b)
    shrunk = (hits + prior_strength * p) / (n + prior_strength)
    cal = max(0.0, min(p, shrunk))
    return {"raw": p, "calibrated": round(cal, 4), "bin_n": n,
            "bin_observed": round(hits / n, 4) if n else None,
            "label": _label(n), "down_only": True}

def _cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger", default=os.path.expanduser("~/.cache/ledger-quant/brier_ledger.jsonl"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register"); r.add_argument("json")
    s = sub.add_parser("resolve"); s.add_argument("prediction_id"); s.add_argument("outcome", type=int)
    s.add_argument("--evidence", default="")
    sub.add_parser("report"); sub.add_parser("pending")
    a = ap.parse_args(argv)
    led = BrierLedger(a.ledger)
    try:
        if a.cmd == "register":
            d = json.loads(a.json)
            fn = from_session_verdict if d.get("kind") == "session" else from_strategy_spec if d.get("kind") == "spec" else None
            print(json.dumps(led.register(fn(d) if fn else d), indent=2))
        elif a.cmd == "resolve":
            print(json.dumps(led.resolve(a.prediction_id, a.outcome, evidence=a.evidence), indent=2))
        elif a.cmd == "report":
            print(json.dumps(report(led), indent=2))
        else:
            print(json.dumps(led.pending(), indent=2))
    except ValueError as e:
        print(f"REFUSED: {e}", file=sys.stderr); return 2
    return 0

if __name__ == "__main__":
    raise SystemExit(_cli())
