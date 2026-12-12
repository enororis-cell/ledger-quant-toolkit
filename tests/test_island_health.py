import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ledger_quant.island_health import (  # noqa: E402
    ISLANDS, IslandHealthError, IslandLedger, academy_feed, build_report,
    island_health, legacy_island_score, shadow_allocation, shrunk_pf,
    snapshot_health,
)

FLOW = {"generation_id": "example-incumbent-1", "profit_factor": 1.46,
        "n_trades": 190, "mc_pass_rate": 1.0, "total_pnl": 3354.56}
FRACTAL = {"profit_factor": 25.0, "n_trades": 16, "mc_pass_rate": 0.0}
SNAP = {"MNQ": {"archetype_islands": {
    "ARCHETYPE_0": FLOW, "ARCHETYPE_3": FRACTAL,
    "ARCHETYPE_5": {"profit_factor": 3.07, "n_trades": 20,
                     "mc_pass_rate": 0.24}}}}


class ShrunkPF(unittest.TestCase):
    def test_credible_sample_beats_thin_huge_pf(self):
        self.assertGreater(shrunk_pf(1.46, 190), shrunk_pf(25.0, 16))

    def test_legacy_score_gets_it_wrong(self):
        # live formula: PF25 thin incumbent crushes FLOW even at max PnL cap
        self.assertGreater(legacy_island_score(25.0, 0),
                           legacy_island_score(1.46, 3354.56))

    def test_shrinkage_monotonic_in_n(self):
        vals = [shrunk_pf(2.0, n) for n in (5, 20, 100, 500)]
        self.assertEqual(vals, sorted(vals))
        self.assertLess(vals[-1], 2.0)

    def test_zero_trades_neutral(self):
        self.assertEqual(shrunk_pf(9.0, 0), 1.0)

    def test_pf_below_one_shrinks_up_toward_one(self):
        self.assertTrue(0.5 < shrunk_pf(0.5, 10) < 1.0)

    def test_rejects_bad_inputs(self):
        for bad in [(True, 10), ("1.5", 10), (float("nan"), 10),
                    (float("inf"), 10), (-1.0, 10), (1.5, -1), (1.5, 2.5)]:
            with self.assertRaises(IslandHealthError):
                shrunk_pf(*bad)


class Health(unittest.TestCase):
    def test_flow_ranked_above_fractal(self):
        rows = snapshot_health(SNAP)["MNQ"]
        self.assertEqual(rows["ranking"][0], "ARCHETYPE_0")
        self.assertEqual(rows["occupied"], 3)
        self.assertIn("ARCHETYPE_9", rows["seeding"])

    def test_seeding_island(self):
        r = island_health("MNQ", "ARCHETYPE_9", None)
        self.assertFalse(r["occupied"])
        self.assertIsNone(r["health"])
        self.assertTrue(r["data_gated"])

    def test_thin_seed_label(self):
        r = island_health("MNQ", "ARCHETYPE_3", FRACTAL)
        self.assertEqual(r["status"], "thin-seed")
        self.assertLess(r["health"], island_health("MNQ", "ARCHETYPE_0", FLOW)["health"])

    def test_missing_fields_lower_completeness_not_invented(self):
        bare = island_health("MNQ", "ARCHETYPE_0",
                             {"profit_factor": 1.46, "n_trades": 190})
        full = island_health("MNQ", "ARCHETYPE_0", FLOW)
        self.assertLess(bare["completeness"], full["completeness"])
        self.assertIsNone(bare["legacy_island_score"])

    def test_unknown_symbol_island_rejected(self):
        with self.assertRaises(IslandHealthError):
            island_health("NQ", "ARCHETYPE_0", FLOW)
        with self.assertRaises(IslandHealthError):
            island_health("MNQ", "NEW_ISLAND", FLOW)
        with self.assertRaises(IslandHealthError):
            snapshot_health({"MNQ": {"archetype_islands": {"BOGUS": FLOW}}})

    def test_mc_out_of_range_rejected(self):
        with self.assertRaises(IslandHealthError):
            island_health("MNQ", "ARCHETYPE_0",
                          {"profit_factor": 1.4, "n_trades": 50,
                           "mc_pass_rate": 1.5})

    def test_productivity_rewards_survival(self):
        base = island_health("MNQ", "ARCHETYPE_0", FLOW)
        prod = island_health("MNQ", "ARCHETYPE_0", FLOW, productivity={
            "candidates": 100, "validations_approved": 10,
            "forward_entries": 10, "forward_qualified": 5})
        drought = island_health("MNQ", "ARCHETYPE_0", FLOW, productivity={
            "candidates": 100, "validations_approved": 0,
            "forward_entries": 0, "forward_qualified": 0})
        self.assertGreater(prod["health"], drought["health"])
        self.assertIsNotNone(base["health"])

    def test_productivity_inconsistent_rejected(self):
        with self.assertRaises(IslandHealthError):
            island_health("MNQ", "ARCHETYPE_0", FLOW, productivity={
                "candidates": 5, "validations_approved": 9})


class Allocation(unittest.TestCase):
    def rows(self):
        return snapshot_health(SNAP)["MNQ"]["rows"]

    def test_sums_exact_and_q1mae_fixed(self):
        a = shadow_allocation(self.rows(), 100)
        self.assertEqual(sum(a["allocation"].values()), 100)
        self.assertEqual(a["allocation"]["ARCHETYPE_7"], 5)

    def test_gamma_king_gated(self):
        self.assertEqual(shadow_allocation(self.rows(), 100)
                         ["allocation"]["ARCHETYPE_9"], 0)
        self.assertGreater(shadow_allocation(self.rows(), 100, gk_fresh_rth_bars=300)
                           ["allocation"]["ARCHETYPE_9"], 0)

    def test_healthiest_gets_most_live_rounds(self):
        alloc = shadow_allocation(self.rows(), 100)["allocation"]
        live = {k: v for k, v in alloc.items() if k != "ARCHETYPE_7"}
        self.assertEqual(max(live, key=live.get), "ARCHETYPE_0")

    def test_exploration_floor_for_seeding(self):
        alloc = shadow_allocation(self.rows(), 100)["allocation"]
        self.assertGreater(alloc["ARCHETYPE_8"], 0)

    def test_rejects_small_total_and_partial_rows(self):
        with self.assertRaises(IslandHealthError):
            shadow_allocation(self.rows(), 10)
        with self.assertRaises(IslandHealthError):
            shadow_allocation(self.rows()[:5], 100)


class AcademyFeed(unittest.TestCase):
    NODES = [
        {"id": "H02", "node": "box break Q1", "status": "PROVEN",
         "p_site": 0.92, "own_bars_MNQ": {"k": 2698, "n": 2929, "rate": 0.9211}},
        {"id": "H04", "node": "sweep reclaim", "status": "REFUTED",
         "p_site": 0.699, "own_bars_MNQ": {"k": 583, "n": 1442, "rate": 0.4043}},
        {"id": "Y01", "node": "yearly", "status": "UNPROVEN", "p_site": 0.096},
    ]

    def test_only_proven_teaches(self):
        feed = academy_feed(self.NODES)
        self.assertEqual(feed["counts"],
                         {"teach": 1, "falsified": 1, "research_only": 1})
        self.assertEqual(feed["teach"][0]["id"], "H02")

    def test_proven_without_evidence_rejected(self):
        with self.assertRaises(IslandHealthError):
            academy_feed([{"id": "X", "node": "x", "status": "PROVEN",
                           "own_bars_MNQ": {"n": 50, "rate": 0.9}}])

    def test_unknown_status_rejected(self):
        with self.assertRaises(IslandHealthError):
            academy_feed([{"id": "X", "node": "x", "status": "MAYBE"}])

    def test_feed_counts_synthetic(self):
        nodes = ([{"id": f"P{i}", "node": "p", "status": "PROVEN",
                   "own_bars_MNQ": {"n": 400, "k": 360, "rate": 0.9}}
                  for i in range(3)]
                 + [{"id": f"R{i}", "node": "r", "status": "REFUTED"}
                    for i in range(4)]
                 + [{"id": f"U{i}", "node": "u", "status": "UNPROVEN"}
                    for i in range(47)])
        feed = academy_feed(nodes)
        self.assertEqual(feed["counts"],
                         {"teach": 3, "falsified": 4, "research_only": 47})


class Ledger(unittest.TestCase):
    def test_record_duplicate_and_chain(self):
        with tempfile.TemporaryDirectory() as d:
            led = IslandLedger(os.path.join(d, "ledger.jsonl"))
            r1 = led.record("island_snapshot", {"as_of": "2026-12-12", "snapshot": SNAP})
            r2 = led.record("island_snapshot", {"as_of": "2026-12-12", "snapshot": SNAP})
            r3 = led.record("academy_feed", {"as_of": "2026-12-12", "counts": {"teach": 3}})
            self.assertTrue(r1["recorded"])
            self.assertTrue(r2["duplicate"])
            self.assertTrue(r3["recorded"])
            self.assertEqual(led.verify()["rows"], 2)

    def test_corrupt_ledger_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "ledger.jsonl")
            led = IslandLedger(p)
            led.record("island_snapshot", {"as_of": "2026-12-12", "snapshot": SNAP})
            with open(p, "a") as fh:
                fh.write("{not json\n")
            with self.assertRaises(IslandHealthError):
                led.verify()

    def test_tampered_chain_detected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "ledger.jsonl")
            led = IslandLedger(p)
            led.record("island_snapshot", {"as_of": "2026-12-12", "snapshot": SNAP})
            led.record("academy_feed", {"as_of": "2026-12-12", "a": 1})
            lines = open(p).readlines()
            row = json.loads(lines[1])
            row["prev_hash"] = "0" * 64
            open(p, "w").write(lines[0] + json.dumps(row) + "\n")
            with self.assertRaises(IslandHealthError):
                led.verify()

    def test_unknown_kind_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(IslandHealthError):
                IslandLedger(os.path.join(d, "l.jsonl")).record("trade", {"as_of": "x"})


class ScoutBlockers(unittest.TestCase):
    """Regression tests for SCOUT_ISLAND_HEALTH.md blockers 1-6."""

    # 1: ledger payload tampering
    def test_ledger_payload_tamper_detected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "ledger.jsonl")
            led = IslandLedger(p)
            led.record("island_snapshot", {"as_of": "w1", "x": 1})
            row = json.loads(open(p).readline())
            row["payload"]["x"] = 999  # keep hashes, edit payload
            open(p, "w").write(json.dumps(row) + "\n")
            with self.assertRaises(IslandHealthError):
                led.verify()

    def test_ledger_bad_kind_schema_recorded_at_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "ledger.jsonl")
            led = IslandLedger(p)
            led.record("island_snapshot", {"as_of": "w1", "x": 1})
            good = open(p).readline()
            for key, val in [("kind", "trade"), ("schema", "bogus/9"),
                             ("recorded_at", "not-a-date")]:
                row = json.loads(good)
                row[key] = val
                open(p, "w").write(json.dumps(row) + "\n")
                with self.assertRaises(IslandHealthError):
                    led.verify()

    # 6: repeated observations
    def test_ledger_requires_as_of_and_series_appends(self):
        with tempfile.TemporaryDirectory() as d:
            led = IslandLedger(os.path.join(d, "ledger.jsonl"))
            with self.assertRaises(IslandHealthError):
                led.record("island_snapshot", {"x": 1})
            self.assertTrue(led.record(
                "island_snapshot", {"as_of": "2026-12-12", "x": 1})["recorded"])
            self.assertTrue(led.record(  # unchanged state, new week
                "island_snapshot", {"as_of": "2026-12-19", "x": 1})["recorded"])
            self.assertTrue(led.record(  # same observation re-recorded
                "island_snapshot", {"as_of": "2026-12-19", "x": 1})["duplicate"])
            self.assertEqual(led.verify()["rows"], 2)

    # 2: documented exploration split
    def test_allocation_exploration_share_is_real(self):
        rows = snapshot_health(SNAP)["MNQ"]["rows"]
        alloc = shadow_allocation(rows, 1000, exploration_share=0.40)
        live = {k: v for k, v in alloc["allocation"].items()
                if k not in ("ARCHETYPE_7", "ARCHETYPE_9")}
        # every live island gets at least ~40%/(live) of the 950 rest
        floor = 0.40 * 950 / len(live)
        for v in live.values():
            self.assertGreaterEqual(v, floor - 1)
        # health share is normalized: total health-driven excess above
        # the equal floor is ~60% of rest, not renormalized-away
        excess = sum(v - floor for v in live.values())
        self.assertAlmostEqual(excess, 0.60 * 950, delta=len(live))

    def test_allocation_duplicate_rows_rejected(self):
        rows = snapshot_health(SNAP)["MNQ"]["rows"]
        with self.assertRaises(IslandHealthError):
            shadow_allocation(rows + [rows[0]], 100)

    # 3: fabricated academy evidence
    def test_academy_fabricated_evidence_rejected(self):
        bad_nodes = [
            [{"id": "X", "status": "PROVEN", "own_bars_MNQ":
              {"n": 400, "rate": "bogus"}}],
            [{"id": "X", "status": "PROVEN", "p_site": 99,
              "own_bars_MNQ": {"n": 400, "rate": 0.9}}],
            [{"id": "X", "status": "PROVEN",
              "own_bars_MNQ": {"n": 300.5, "rate": 2}}],
            [{"id": "X", "status": "PROVEN",
              "own_bars_MNQ": {"k": 10, "n": 400, "rate": 0.9}}],
            [{"id": "X", "status": "UNPROVEN"},
             {"id": "X", "status": "UNPROVEN"}],
        ]
        for nodes in bad_nodes:
            with self.assertRaises(IslandHealthError):
                academy_feed(nodes)

    # 4: missing evidence vs known-bad
    def test_missing_evidence_does_not_outrank_known_bad(self):
        core = island_health("MNQ", "ARCHETYPE_0",
                             {"profit_factor": 1.46, "n_trades": 190})
        known_bad = island_health("MNQ", "ARCHETYPE_0", {
            "profit_factor": 1.46, "n_trades": 190, "mc_pass_rate": 0.0,
            "total_pnl": -5000.0, "max_dd_usd": 4500.0})
        self.assertLess(core["health"], 0.725)  # old renormalized score
        self.assertIn("mc", core["missing_components"])
        # neutral-missing sits between known-bad and known-good
        known_good = island_health("MNQ", "ARCHETYPE_0", FLOW)
        self.assertLess(known_bad["health"], core["health"])
        self.assertLess(core["health"], known_good["health"])

    # 5: malformed snapshot fields
    def test_malformed_snapshot_fields_rejected(self):
        for snap in [
                {"MNQ": {"archetype_islands": {}, "productivity": []}},
                {"MNQ": {"archetype_islands": [], }},
                {"MNQ": {"archetype_islands": {}, "round_num": "soon"}},
                {"MNQ": {"archetype_islands": {"ARCHETYPE_0": {
                    **FLOW, "updated_round": 999}}, "round_num": 10}},
                {"MNQ": {"archetype_islands": {}, "productivity": {
                    "ARCHETYPE_0": {"candidates": 5, "forward_entries": 9}}}},
                {"MNQ": {"archetype_islands": {}, "productivity": {
                    "BOGUS": {"candidates": 5}}}},
        ]:
            with self.assertRaises(IslandHealthError):
                snapshot_health(snap)

    def test_academy_apprentices_counted(self):
        plain = island_health("MNQ", "ARCHETYPE_0", FLOW, productivity={
            "candidates": 100, "validations_approved": 10,
            "forward_entries": 10, "forward_qualified": 5})
        with_appr = island_health("MNQ", "ARCHETYPE_0", FLOW, productivity={
            "candidates": 100, "validations_approved": 10,
            "forward_entries": 10, "forward_qualified": 5,
            "academy_apprentices": 5})
        self.assertGreater(with_appr["health"], plain["health"])


class Report(unittest.TestCase):
    def test_build_report_shadow_only(self):
        rep = build_report(SNAP, AcademyFeed.NODES)
        self.assertTrue(rep["shadow_only"])
        self.assertEqual(rep["symbols"]["MNQ"]["occupied"], 3)
        self.assertEqual(len(rep["symbols"]["MNQ"]["rows"]), len(ISLANDS))

    def test_fixture_snapshot(self):
        snap = {"MNQ": {"archetype_islands": {
            "ARCHETYPE_0": FLOW, "ARCHETYPE_3": FRACTAL,
            "ARCHETYPE_1": {"profit_factor": 5.74, "n_trades": 9,
                            "mc_pass_rate": 0.0},
            "ARCHETYPE_2": {"profit_factor": 1.12, "n_trades": 8,
                            "mc_pass_rate": 0.0},
            "ARCHETYPE_4": {"profit_factor": 3.19, "n_trades": 10,
                            "mc_pass_rate": 0.0},
            "ARCHETYPE_5": {"profit_factor": 3.07, "n_trades": 20,
                            "mc_pass_rate": 0.24},
            "ARCHETYPE_6": {"profit_factor": 7.55, "n_trades": 14,
                            "mc_pass_rate": 1.0}}}}
        rep = build_report(snap)
        self.assertEqual(rep["symbols"]["MNQ"]["ranking_by_health"][0],
                         "ARCHETYPE_0")
        self.assertEqual(rep["symbols"]["MNQ"]["occupied"], 7)


if __name__ == "__main__":
    unittest.main()
