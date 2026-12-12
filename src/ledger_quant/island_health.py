#!/usr/bin/env python3
"""Island health scoring for protected strategy archetypes.

Problem: naive island scoring (e.g. raw profit factor) lets a
16-trade PF-25 incumbent outrank a 190-trade PF-1.46 incumbent, and
round-robin rotation ignores which islands produce survivors.

This module computes, read-only:
  1. A sample-shrunk island health score (log-PF shrunk toward 1.0 by
     trade count, plus sample adequacy, Monte-Carlo pass rate, PnL,
     drawdown, staleness, and ledger productivity when supplied).
  2. A guarded shadow allocation (exploration floor for every live
     island, extra rounds by health; one research-only island capped
     at 1/20; one data-gated island requiring caller-supplied fresh
     data bars).
  3. A research feed packet: only PROVEN nodes (n>=300 on own data)
     are TEACH material; REFUTED nodes are falsified lessons;
     UNPROVEN nodes are research-only labels.
  4. An append-only, hash-chained JSONL ledger (idempotent by content
     hash) so snapshots/allocations/feeds are trial-counted and
     auditable.

Fail-closed: bool/str/NaN/inf numerics, unknown symbol/island,
negative counts, MC outside [0,1] all raise IslandHealthError.
Missing optional components score neutral 0.5 against the fixed full
weight (missing evidence never outranks known-bad evidence) and are
listed in missing_components. Ledger rows are verified by recomputing
every content hash; recording requires an exporter as_of/snapshot_id.
Stdlib only. Nothing here trades, deploys, or loosens a gate.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone

SCHEMA = "island-health/1.1.0"
LEDGER_SCHEMAS = ("island-health/1.0.0", SCHEMA)
LEDGER_KINDS = ("island_snapshot", "shadow_allocation", "academy_feed")
SYMBOLS = ("MNQ", "MES", "MYM", "MGC", "MCL")
ISLANDS = (
    "ARCHETYPE_0", "ARCHETYPE_1", "ARCHETYPE_2", "ARCHETYPE_3", "ARCHETYPE_4",
    "ARCHETYPE_5", "ARCHETYPE_6", "ARCHETYPE_7", "ARCHETYPE_8",
    "ARCHETYPE_9",
)
RESEARCH_ONLY = "ARCHETYPE_7"          # 1 of every 20 rounds, Gamma only
DATA_GATED = "ARCHETYPE_9"                 # needs >=300 fresh RTH Greeks bars
GK_MIN_RTH_BARS = 300
PF_CAP = 5.0                              # PF above this is cap/noise, not signal
SHRINK_K = 100.0                          # prior-equivalent trades for log-PF
KILL_SWITCH_USD = 4500.0                  # crown automatic-loss rule


class IslandHealthError(ValueError):
    pass


# ---------------------------------------------------------------- validation
def _num(value, field, *, lo=None, hi=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise IslandHealthError(f"{field} must be a number, got {type(value).__name__}")
    v = float(value)
    if not math.isfinite(v):
        raise IslandHealthError(f"{field} must be finite")
    if lo is not None and v < lo:
        raise IslandHealthError(f"{field}={v} below {lo}")
    if hi is not None and v > hi:
        raise IslandHealthError(f"{field}={v} above {hi}")
    return v


def _count(value, field):
    v = _num(value, field, lo=0)
    if v != int(v):
        raise IslandHealthError(f"{field} must be an integer count")
    return int(v)


def n_label(n: int) -> str:
    if n < 10:
        return "thin(<10)"
    if n < 40:
        return "developing(<40)"
    if n < 100:
        return "established(>=40)"
    return "strong(>=100)"


# ---------------------------------------------------------------- shrunk PF
def shrunk_pf(profit_factor, n_trades, k: float = SHRINK_K, cap: float = PF_CAP) -> float:
    """Log-PF shrunk toward PF=1.0 with k prior-equivalent trades.

    exp(log(min(PF,cap)) * n/(n+k)). At k=100: ARCHETYPE_0 PF1.46/190t ->
    1.28; ARCHETYPE_3 PF25(cap5)/16t -> 1.25. The believable sample wins,
    which raw PF (25 >> 1.46) and the live island_score both get wrong.
    """
    pf = _num(profit_factor, "profit_factor", lo=0.0)
    n = _count(n_trades, "n_trades")
    k = _num(k, "k", lo=0.0)
    cap = _num(cap, "cap", lo=1.0)
    if n == 0 or pf == 0.0:
        return 1.0 if n == 0 else 0.0
    return math.exp(math.log(min(pf, cap)) * n / (n + k))


def legacy_island_score(profit_factor, total_pnl) -> float:
    """Live v5.9.380 formula, for side-by-side comparison only."""
    pf = _num(profit_factor, "profit_factor", lo=0.0)
    pnl = _num(total_pnl, "total_pnl")
    return round(pf * 0.6 + min(3.0, pnl / 1500.0) * 0.4, 3)


# ---------------------------------------------------------------- health
def island_health(symbol, island, incumbent, *, current_round=None,
                  productivity=None) -> dict:
    """Health record for one symbol/island. incumbent=None -> seeding."""
    if symbol not in SYMBOLS:
        raise IslandHealthError(f"unknown symbol {symbol!r}")
    if island not in ISLANDS:
        raise IslandHealthError(f"unknown island {island!r}")
    base = {"symbol": symbol, "island": island,
            "research_only": island == RESEARCH_ONLY,
            "data_gated": island == DATA_GATED}
    if incumbent is None:
        _productivity_score(productivity)  # validate even when seeding
        if current_round is not None:
            _count(current_round, "current_round")
        return {**base, "occupied": False, "health": None,
                "status": "seeding", "n_label": "thin(<10)",
                "completeness": 0.0, "components": {},
                "missing_components": ["shrunk_pf", "sample", "mc", "pnl",
                                       "drawdown", "freshness", "productivity"]}
    if not isinstance(incumbent, dict):
        raise IslandHealthError("incumbent must be a dict or None")
    for req in ("profit_factor", "n_trades"):
        if req not in incumbent:
            raise IslandHealthError(f"incumbent missing {req}")
    pf = _num(incumbent["profit_factor"], "profit_factor", lo=0.0)
    n = _count(incumbent["n_trades"], "n_trades")
    if incumbent.get("generation_id") is not None and \
            not isinstance(incumbent["generation_id"], str):
        raise IslandHealthError("generation_id must be a string")
    cur = _count(current_round, "current_round") if current_round is not None else None
    upd = (_count(incumbent["updated_round"], "updated_round")
           if incumbent.get("updated_round") is not None else None)
    if cur is not None and upd is not None and upd > cur:
        raise IslandHealthError("updated_round is in the future")
    spf = shrunk_pf(pf, n)
    # Fixed weights for ALL components. Missing evidence scores neutral
    # 0.5 against the fixed denominator — never renormalized away, so an
    # island with unknown MC/PnL/DD cannot outrank the same island with
    # known-bad values.
    weights = {"shrunk_pf": 0.35, "sample": 0.15, "mc": 0.20, "pnl": 0.15,
               "drawdown": 0.10, "freshness": 0.05, "productivity": 0.15}
    # PF component: shrunk PF 1.0 -> 0.5, 1.3 -> ~0.76, 0.7 -> ~0.16
    comp = {"shrunk_pf": (0.5 + 0.5 * math.tanh(math.log(spf) / 0.30) if spf > 0 else 0.0),
            "sample": n / (n + 60.0)}
    if incumbent.get("mc_pass_rate") is not None:
        comp["mc"] = _num(incumbent["mc_pass_rate"], "mc_pass_rate", lo=0.0, hi=1.0)
    if incumbent.get("total_pnl") is not None:
        pnl = _num(incumbent["total_pnl"], "total_pnl")
        comp["pnl"] = 0.5 + 0.5 * math.tanh(pnl / 2000.0)
    if incumbent.get("max_dd_usd") is not None:
        dd = _num(incumbent["max_dd_usd"], "max_dd_usd", lo=0.0)
        comp["drawdown"] = 1.0 - min(dd / KILL_SWITCH_USD, 1.0)
    if cur is not None and upd is not None:
        comp["freshness"] = math.exp(-(cur - upd) / 500.0)
    prod = _productivity_score(productivity)
    if prod is not None:
        comp["productivity"] = prod
    missing = [k for k in weights if k not in comp]
    health_adj = (sum(comp[k] * weights[k] for k in comp)
                  + 0.5 * sum(weights[k] for k in missing)) / sum(weights.values())
    completeness = len(comp) / len(weights)
    return {**base, "occupied": True,
            "generation_id": str(incumbent.get("generation_id") or ""),
            "profit_factor": pf, "n_trades": n, "n_label": n_label(n),
            "shrunk_pf": round(spf, 4),
            "legacy_island_score": (legacy_island_score(pf, incumbent["total_pnl"])
                                    if incumbent.get("total_pnl") is not None else None),
            "health": round(health_adj, 4),
            "completeness": round(completeness, 3),
            "components": {k: round(v, 4) for k, v in comp.items()},
            "missing_components": missing,  # scored neutral 0.5, labeled
            "status": ("credible" if n >= 100 else
                       "developing" if n >= 40 else "thin-seed")}


def _productivity_score(p):
    """Ledger productivity: validation/forward survival, shrunk.

    p keys (all optional counts): candidates, validations_approved,
    forward_entries, forward_qualified, academy_apprentices.
    Returns None when no candidate history exists (unavailable, not zero).
    """
    if p is None:
        return None
    if not isinstance(p, dict):
        raise IslandHealthError("productivity must be a dict")
    allowed = {"candidates", "validations_approved", "forward_entries",
               "forward_qualified", "academy_apprentices"}
    if set(p) - allowed:
        raise IslandHealthError(f"unknown productivity keys {sorted(set(p) - allowed)}")
    # Validate every supplied count even when candidates==0 (no silent
    # acceptance of malformed fields).
    cand = _count(p.get("candidates", 0), "candidates")
    appr = _count(p.get("validations_approved", 0), "validations_approved")
    fwd = _count(p.get("forward_entries", 0), "forward_entries")
    qual = _count(p.get("forward_qualified", 0), "forward_qualified")
    apprentices = _count(p.get("academy_apprentices", 0), "academy_apprentices")
    if appr > cand or fwd > cand or qual > fwd:
        raise IslandHealthError("productivity counts inconsistent")
    if cand == 0:
        return None
    # Beta-shrunk approval rate (prior 1/20: low base rate)
    approval = (appr + 1.0) / (cand + 20.0)
    forward = (qual + 0.5) / (fwd + 5.0) if fwd else 0.1
    academy = min(apprentices / 5.0, 1.0)
    return min(1.0, 0.55 * min(approval * 5.0, 1.0) + 0.35 * forward
               + 0.10 * academy)


def snapshot_health(snapshot: dict) -> dict:
    """snapshot: {symbol: {archetype_islands:{...}, round_num, productivity?}}
    Missing islands are reported seeding; unknown keys raise."""
    if not isinstance(snapshot, dict) or not snapshot:
        raise IslandHealthError("snapshot must be a non-empty dict")
    out = {}
    for sym, block in snapshot.items():
        if sym not in SYMBOLS:
            raise IslandHealthError(f"unknown symbol {sym!r}")
        if not isinstance(block, dict):
            raise IslandHealthError(f"{sym} block must be a dict")
        islands = block.get("archetype_islands", {})
        if not isinstance(islands, dict):
            raise IslandHealthError(f"{sym}.archetype_islands must be a dict")
        for name in islands:
            if name not in ISLANDS:
                raise IslandHealthError(f"unknown island {name!r}")
        prod = block.get("productivity", {})
        if not isinstance(prod, dict):
            raise IslandHealthError(f"{sym}.productivity must be a dict")
        for name in prod:
            if name not in ISLANDS:
                raise IslandHealthError(f"unknown productivity island {name!r}")
        # round_num validated even when no island carries updated_round.
        round_num = (_count(block["round_num"], "round_num")
                     if block.get("round_num") is not None else None)
        rows = [island_health(sym, name, islands.get(name),
                              current_round=round_num,
                              productivity=prod.get(name))
                for name in ISLANDS]
        occupied = [r for r in rows if r["occupied"]]
        ranked = sorted(occupied, key=lambda r: -r["health"])
        out[sym] = {"rows": rows,
                    "occupied": len(occupied), "of": len(ISLANDS),
                    "ranking": [r["island"] for r in ranked],
                    "seeding": [r["island"] for r in rows if not r["occupied"]]}
    return out


# ---------------------------------------------------------------- allocation
def shadow_allocation(rows, total_rounds: int = 100, *, gk_fresh_rth_bars: int = 0,
                      exploration_share: float = 0.40) -> dict:
    """Guarded allocation proposal for ONE symbol's health rows.

    Q1MAE fixed 1/20. ARCHETYPE_9 excluded unless data gate met.
    Remaining rounds: exploration_share split equally (floor for every
    live island incl. seeding), rest proportional to health^2
    (seeding islands use a 0.35 prior — explored, never dominant).
    Deterministic largest-remainder; sums exactly to total_rounds.
    Shadow only: live rotation stays round-robin until promoted.
    """
    total = _count(total_rounds, "total_rounds")
    if total < 20:
        raise IslandHealthError("total_rounds must be >= 20 (Q1MAE 1/20 rule)")
    gk = _count(gk_fresh_rth_bars, "gk_fresh_rth_bars")
    expl = _num(exploration_share, "exploration_share", lo=0.0, hi=1.0)
    if not isinstance(rows, (list, tuple)):
        raise IslandHealthError("rows must be a list of island_health records")
    by_name = {}
    for r in rows:
        if not isinstance(r, dict) or r.get("island") not in ISLANDS:
            raise IslandHealthError("rows must be island_health records")
        if r["island"] in by_name:
            raise IslandHealthError(f"duplicate island row {r['island']!r}")
        by_name[r["island"]] = r
    if set(by_name) != set(ISLANDS):
        raise IslandHealthError("rows must cover all 10 islands")
    alloc = {name: 0 for name in ISLANDS}
    alloc[RESEARCH_ONLY] = max(1, round(total / 20))
    live = [n for n in ISLANDS if n != RESEARCH_ONLY
            and (n != DATA_GATED or gk >= GK_MIN_RTH_BARS)]
    rest = total - alloc[RESEARCH_ONLY]
    health = {}
    for name in live:
        h = by_name[name].get("health")
        health[name] = 0.35 if h is None else _num(h, "health", lo=0.0, hi=1.0)
    # True documented split: exploration_share of the remaining rounds
    # split equally, the rest by NORMALIZED health^2 shares. (Before the
    # patch health^2 was unnormalized, so the effective exploration share
    # on the fixture was 23.7%, not the claimed 40%.)
    h2sum = sum(h * h for h in health.values())
    weights = {name: expl / len(live)
               + (1.0 - expl) * (health[name] ** 2 / h2sum if h2sum else 1.0 / len(live))
               for name in live}
    raw = {n: rest * w for n, w in weights.items()}  # weights sum to 1
    for n in live:
        alloc[n] = int(math.floor(raw[n]))
    leftover = total - sum(alloc.values())
    for n in sorted(live, key=lambda x: -(raw[x] - math.floor(raw[x]))):
        if leftover <= 0:
            break
        alloc[n] += 1
        leftover -= 1
    assert sum(alloc.values()) == total
    return {"total_rounds": total, "allocation": alloc,
            "gk_ready": gk >= GK_MIN_RTH_BARS,
            "note": "shadow only; live rotation unchanged"}


# ---------------------------------------------------------------- academy feed
# Island relevance for research/context material (labels only).
ISLAND_CONTEXT = {
    "ARCHETYPE_5": ["box_break_q1", "box_return_inside"],
    "ARCHETYPE_7": ["hour_mae_q1", "box_break_q1"],
    "ARCHETYPE_0": ["session_ou", "distribution_spent"],
    "ARCHETYPE_9": ["gamma_context"],
}
CONTEXT_LABELS = ("session_ou", "distribution_spent",
                  "session_timing", "gamma_context")


def academy_feed(tree_nodes: list) -> dict:
    """Build the research feed packet from scored tree nodes.

    tree_nodes: [{id, node, status: PROVEN|REFUTED|UNPROVEN, own_bars_MNQ?}]
    PROVEN -> TEACH (with own-bars rate/n). REFUTED -> FALSIFIED lesson
    (teach that it failed here; never teach the claim as true).
    UNPROVEN -> RESEARCH_ONLY label. Anything else raises (fail closed).
    """
    if not isinstance(tree_nodes, list) or not tree_nodes:
        raise IslandHealthError("tree_nodes must be a non-empty list")
    teach, falsified, research = [], [], []
    seen_ids = set()
    for node in tree_nodes:
        if not isinstance(node, dict) or not isinstance(node.get("id"), str) \
                or not node["id"]:
            raise IslandHealthError("each tree node needs a non-empty string id")
        if node["id"] in seen_ids:
            raise IslandHealthError(f"duplicate tree node id {node['id']!r}")
        seen_ids.add(node["id"])
        status = node.get("status")
        own = node.get("own_bars_MNQ")
        if own is None:
            own = {}
        if not isinstance(own, dict):
            raise IslandHealthError(f"{node['id']} own_bars_MNQ must be a dict")
        # Validate the evidence numbers behind every status — a PROVEN
        # label with fabricated rate/n/p_site must never reach TEACH.
        rate = (_num(own["rate"], "own_rate", lo=0.0, hi=1.0)
                if own.get("rate") is not None else None)
        own_n = _count(own["n"], "own_n") if own.get("n") is not None else None
        own_k = _count(own["k"], "own_k") if own.get("k") is not None else None
        if own_k is not None and (own_n is None or own_k > own_n):
            raise IslandHealthError(f"{node['id']} own k/n inconsistent")
        if own_k is not None and rate is not None and own_n:
            if abs(rate - own_k / own_n) > 0.001:
                raise IslandHealthError(
                    f"{node['id']} own rate inconsistent with k/n")
        p_site = (_num(node["p_site"], "p_site", lo=0.0, hi=1.0)
                  if node.get("p_site") is not None else None)
        if node.get("node") is not None and not isinstance(node["node"], str):
            raise IslandHealthError(f"{node['id']} node text must be a string")
        entry = {"id": node["id"], "node": node.get("node") or "",
                 "own_rate": rate, "own_n": own_n, "p_site": p_site}
        if status == "PROVEN":
            if own_n is None or own_n < 300 or rate is None:
                raise IslandHealthError(
                    f"{node['id']} marked PROVEN without n>=300 own-bars evidence")
            teach.append({**entry, "use": "TEACH"})
        elif status == "REFUTED":
            falsified.append({**entry, "use": "FALSIFIED_LESSON"})
        elif status == "UNPROVEN":
            research.append({**entry, "use": "RESEARCH_ONLY"})
        else:
            raise IslandHealthError(f"unknown node status {status!r}")
    return {"schema": SCHEMA, "teach": teach, "falsified": falsified,
            "research_only": research,
            "counts": {"teach": len(teach), "falsified": len(falsified),
                       "research_only": len(research)},
            "context_labels": list(CONTEXT_LABELS),
            "island_context": ISLAND_CONTEXT,
            "rules": ["TEACH material only from PROVEN nodes (n>=300, own bars)",
                      "context labels are recorded, never converted to strategy rules",
                      "promotion requires out-of-sample evidence"]}


# ---------------------------------------------------------------- ledger
def _canonical(obj) -> str:
    # Strict: no default=str masking of non-JSON payloads.
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def _content_hash(kind, payload) -> str:
    try:
        blob = _canonical({"kind": kind, "payload": payload})
    except (TypeError, ValueError) as e:
        raise IslandHealthError(f"payload is not strict JSON: {e}") from e
    return hashlib.sha256(blob.encode()).hexdigest()


def _observation_id(payload) -> str:
    """Exporter-supplied as_of/snapshot_id. Required so repeated weekly
    observations of unchanged state still append (time series), while a
    true re-record of the same observation dedupes."""
    for key in ("as_of", "snapshot_id"):
        v = payload.get(key)
        if v is not None:
            if not isinstance(v, str) or not v.strip():
                raise IslandHealthError(f"payload {key} must be a non-empty string")
            return v
    raise IslandHealthError(
        "payload requires an exporter as_of or snapshot_id")


class IslandLedger:
    """Append-only hash-chained JSONL. Idempotent per observation
    (kind + payload incl. as_of/snapshot_id). Every row's content hash
    is recomputed on read — payload tampering fails verification."""

    def __init__(self, path):
        self.path = str(path)

    def _rows(self):
        if not os.path.exists(self.path):
            return []
        rows = []
        with open(self.path, encoding="utf-8") as fh:
            for i, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as e:
                    raise IslandHealthError(f"ledger line {i} corrupt: {e}") from e
                if not isinstance(row, dict):
                    raise IslandHealthError(f"ledger line {i} is not an object")
                if row.get("kind") not in LEDGER_KINDS:
                    raise IslandHealthError(f"ledger line {i} unknown kind")
                if row.get("schema") not in LEDGER_SCHEMAS:
                    raise IslandHealthError(f"ledger line {i} unknown schema")
                if not isinstance(row.get("payload"), dict):
                    raise IslandHealthError(f"ledger line {i} payload not a dict")
                if row["schema"] == SCHEMA:
                    _observation_id(row["payload"])  # 1.0.0 rows predate it
                recorded = row.get("recorded_at")
                if not isinstance(recorded, str):
                    raise IslandHealthError(f"ledger line {i} missing recorded_at")
                try:
                    datetime.fromisoformat(recorded)
                except ValueError as e:
                    raise IslandHealthError(
                        f"ledger line {i} recorded_at not ISO: {e}") from e
                if row.get("content_hash") != _content_hash(row["kind"],
                                                            row["payload"]):
                    raise IslandHealthError(
                        f"ledger line {i} content hash mismatch (tampered?)")
                rows.append(row)
        prev = ""
        for row in rows:
            if row.get("prev_hash", "") != prev:
                raise IslandHealthError("ledger hash chain broken")
            prev = row["content_hash"]
        return rows

    def record(self, kind: str, payload: dict) -> dict:
        if kind not in LEDGER_KINDS:
            raise IslandHealthError(f"unknown ledger kind {kind!r}")
        if not isinstance(payload, dict):
            raise IslandHealthError("payload must be a dict")
        _observation_id(payload)
        content_hash = _content_hash(kind, payload)
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "a+", encoding="utf-8") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            rows = self._rows()
            for row in rows:
                if row["content_hash"] == content_hash:
                    return {"recorded": False, "duplicate": True,
                            "content_hash": content_hash}
            row = {"kind": kind, "payload": payload,
                   "content_hash": content_hash,
                   "prev_hash": rows[-1]["content_hash"] if rows else "",
                   "recorded_at": datetime.now(timezone.utc).isoformat(),
                   "schema": SCHEMA}
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            return {"recorded": True, "duplicate": False,
                    "content_hash": content_hash}

    def verify(self) -> dict:
        rows = self._rows()
        return {"rows": len(rows), "chain_ok": True,
                "kinds": sorted({r["kind"] for r in rows})}


# ---------------------------------------------------------------- report / CLI
def build_report(snapshot: dict, tree_nodes=None, *, gk_bars: int = 0,
                 total_rounds: int = 100) -> dict:
    health = snapshot_health(snapshot)
    report = {"schema": SCHEMA, "shadow_only": True,
              "generated_at": datetime.now(timezone.utc).isoformat(),
              "symbols": {}}
    for sym, block in health.items():
        report["symbols"][sym] = {
            "occupied": block["occupied"], "of": block["of"],
            "ranking_by_health": block["ranking"],
            "seeding": block["seeding"],
            "rows": block["rows"],
            "shadow_allocation": shadow_allocation(
                block["rows"], total_rounds, gk_fresh_rth_bars=gk_bars)}
    if tree_nodes is not None:
        report["academy_feed"] = academy_feed(tree_nodes)
    return report


def summary_lines(report: dict) -> list:
    lines = []
    for sym, block in report["symbols"].items():
        lines.append(f"{sym}: {block['occupied']}/{block['of']} islands occupied; "
                     f"seeding={','.join(block['seeding']) or 'none'}")
        for row in sorted((r for r in block["rows"] if r["occupied"]),
                          key=lambda r: -r["health"]):
            lines.append(
                f"  {row['island']:<16} health={row['health']:.3f} "
                f"shrunkPF={row['shrunk_pf']:.2f} (raw PF {row['profit_factor']}, "
                f"{row['n_trades']}t, {row['n_label']}, {row['status']})")
        alloc = block["shadow_allocation"]["allocation"]
        lines.append("  shadow alloc/100: " + " ".join(
            f"{k}={v}" for k, v in alloc.items() if v))
    feed = report.get("academy_feed")
    if feed:
        lines.append(f"Academy feed: TEACH={feed['counts']['teach']} "
                     f"FALSIFIED={feed['counts']['falsified']} "
                     f"RESEARCH={feed['counts']['research_only']}")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshot", required=True, help="island snapshot JSON")
    ap.add_argument("--tree-nodes", help="research nodes JSON (nodes list)")
    ap.add_argument("--gk-bars", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--ledger", help="ledger JSONL path (only with --register)")
    ap.add_argument("--as-of", help="exporter observation id/date; required "
                                    "with --register so unchanged weekly "
                                    "snapshots still append")
    ap.add_argument("--register", action="store_true",
                    help="append snapshot/allocation/feed to ledger")
    ap.add_argument("--out", help="write full report JSON here")
    args = ap.parse_args(argv)
    with open(args.snapshot, encoding="utf-8") as fh:
        snapshot = json.load(fh)
    nodes = None
    if args.tree_nodes:
        with open(args.tree_nodes, encoding="utf-8") as fh:
            doc = json.load(fh)
        nodes = doc["nodes"] if isinstance(doc, dict) else doc
    report = build_report(snapshot, nodes, gk_bars=args.gk_bars,
                          total_rounds=args.rounds)
    print("\n".join(summary_lines(report)))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
    if args.register:
        if not args.ledger or not args.as_of:
            print("--register requires --ledger and --as-of", file=sys.stderr)
            return 2
        ledger = IslandLedger(args.ledger)
        print(ledger.record("island_snapshot",
                            {"as_of": args.as_of, "snapshot": snapshot}))
        print(ledger.record("shadow_allocation",
                            {"as_of": args.as_of, "symbols": {
                                s: b["shadow_allocation"]
                                for s, b in report["symbols"].items()}}))
        if "academy_feed" in report:
            print(ledger.record("academy_feed",
                                {"as_of": args.as_of,
                                 "feed": report["academy_feed"]}))
        print(ledger.verify())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
