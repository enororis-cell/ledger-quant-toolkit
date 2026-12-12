"""Tests for dp_seed.py — synthetic bars, no network, no tables."""
import datetime
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ledger_quant import session_seed as ds  # noqa: E402


def et_epoch(dt):
    return int(dt.replace(tzinfo=datetime.timezone.utc).timestamp())


def make_bars(days=12, false_asia=False):
    """Full 18:00-17:00 trading days. Price drifts up 0.1/min from 100
    each day (green, HOD late, LOD at open) unless false_asia flips the
    Asia variable window back through the session open."""
    bars = []
    start = datetime.date(2026, 11, 2)  # Monday
    made, d = 0, start
    while made < days:
        if d.weekday() < 5:
            base = datetime.datetime(d.year, d.month, d.day) - datetime.timedelta(hours=6)
            for m in range(23 * 60):
                dt = base + datetime.timedelta(minutes=m)
                price = 100.0 + 0.1 * m
                if false_asia and 90 <= m < 200:
                    # Asia constant ends m=90; dip below open in variable.
                    price = 99.0
                bars.append({"time": et_epoch(dt), "open": price,
                             "high": price + 0.05, "low": price - 0.05,
                             "close": price})
            made += 1
        d += datetime.timedelta(days=1)
    return bars


class StatsTest(unittest.TestCase):
    def test_percentile_and_mode(self):
        vals = list(range(1, 101))
        self.assertAlmostEqual(ds.percentile(vals, 50), 50.5)
        self.assertAlmostEqual(ds.percentile(vals, 10), 10.9)
        self.assertIsNone(ds.percentile([], 50))
        mode = ds.mode_bin([10.0] * 5 + [20.0, 30.0])
        self.assertLess(mode["bin_low"], 10.0 + 1e-9)
        self.assertEqual(mode["count"], 5)

    def test_wilson_and_labels(self):
        lo, hi = ds.wilson(50, 100)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        self.assertEqual(ds.wilson(0, 0), [None, None])
        self.assertEqual(ds.n_label(5), "thin")
        self.assertEqual(ds.n_label(20), "developing")
        self.assertEqual(ds.n_label(40), "established")


class SeedTest(unittest.TestCase):
    def test_build_seed_own_bars(self):
        seed = ds.build_seed(make_bars(12), "MNQ")
        self.assertEqual(seed["schema"], ds.SCHEMA_VERSION)
        self.assertEqual(seed["source"], "own_bars")
        self.assertEqual(seed["daily_distribution"]["n"], 12)
        # Monotonic up days: green, HOD in NY2 window, LOD in ASN window.
        self.assertEqual(seed["daily_distribution"]["green_share"]["rate"], 1.0)
        self.assertEqual(
            seed["hod_lod_seed_inputs"]["ASN"]["lod_probability"]["rate"], 1.0)
        # HOD prints 16:59, after the TV NY2 window closes at 16:00.
        self.assertEqual(
            seed["hod_lod_seed_inputs"]["NY2"]["hod_probability"]["rate"], 0.0)
        self.assertEqual(
            seed["daily_distribution"]["hod_timing"]["median_clock"], "16:59")
        # Asia long and never false.
        asia = seed["ou_probability"]["ASIA"]
        self.assertEqual(asia["true"]["rate"], 1.0)
        self.assertEqual(asia["broken"]["rate"], 0.0)
        self.assertEqual(asia["true"]["reference_prior"], None)
        # Daily range ~137.9 every day: mode ~ median.
        rng = seed["daily_distribution"]["range"]
        self.assertAlmostEqual(rng["median"], 138.0, delta=0.2)
        self.assertAlmostEqual(rng["mode"]["centre"], rng["median"], delta=1.0)

    def test_false_asia_detected(self):
        seed = ds.build_seed(make_bars(10, false_asia=True), "MNQ")
        asia = seed["ou_probability"]["ASIA"]
        self.assertEqual(asia["false"]["rate"], 1.0)
        self.assertEqual(asia["true"]["rate"], 0.0)
        self.assertIsNotNone(asia["false_timing"]["mode_15m"])

    def test_as_of_excludes_future(self):
        bars = make_bars(12)
        full = ds.build_seed(bars, "MNQ")
        cut = ds.build_seed(bars, "MNQ", as_of_trading_day="2026-11-09")
        self.assertLess(cut["daily_distribution"]["n"],
                        full["daily_distribution"]["n"])
        self.assertEqual(cut["daily_distribution"]["n"], 5)

    def test_partial_last_day_excluded(self):
        # Scout blocker: truncating the final 138 minutes (90% coverage)
        # still counted as a completed daily candle. Close-edge gate
        # must exclude the forming day even without as_of.
        seed = ds.build_seed(make_bars(12)[:-138], "MNQ")
        self.assertEqual(seed["daily_distribution"]["n"], 11)
        self.assertEqual(
            seed["coverage"]["excluded"].get("daily_close_edge"), 1)
        # Boundary: last bar 16:49 (11 min before 17:00) still counts;
        # 16:48 does not.
        self.assertEqual(
            ds.build_seed(make_bars(12)[:-10], "MNQ")
            ["daily_distribution"]["n"], 12)
        self.assertEqual(
            ds.build_seed(make_bars(12)[:-11], "MNQ")
            ["daily_distribution"]["n"], 11)

    def test_invalid_bars_raise(self):
        with self.assertRaises(ValueError):
            ds.build_seed([], "MNQ")
        with self.assertRaises(ValueError):
            ds.build_seed([{"time": 0, "open": 1, "high": 0.5,
                            "low": 0.4, "close": 1}], "MNQ")
        dup = make_bars(1)
        dup.append(dict(dup[0], open=dup[0]["open"] + 1,
                        high=dup[0]["high"] + 1))
        with self.assertRaises(ValueError):
            ds.build_seed(dup, "MNQ")


class ProjectionCompareTest(unittest.TestCase):
    def setUp(self):
        self.seed = ds.build_seed(make_bars(12), "MNQ")

    def test_projection_ladder_monotonic(self):
        proj = ds.project_daily(self.seed, 1000.0, price=1050.0,
                                current_high=1060.0, current_low=1000.0)
        med = proj["frames"]["median"]
        self.assertGreater(med["projected_hod"], 1000.0)
        self.assertLessEqual(med["projected_lod"], 1000.0)
        levels = [proj["ladder_from_open"]["long"][k]["level"]
                  for k in ("p10_bank", "p30_cashflow",
                            "p50_extended", "p70_runner")]
        self.assertEqual(levels, sorted(levels))
        self.assertAlmostEqual(proj["range_spent"], 60.0)
        self.assertGreater(proj["range_remaining_to_median"], 0)

    def test_seed_fields_and_blank_compare(self):
        fields = ds.seed_input_fields(self.seed)
        self.assertEqual(len(fields), 8)
        self.assertEqual(fields["ASN_LOD_probability"]["percent_0_100"], 100.0)
        comp = ds.compare_external(self.seed)  # all blank = no external seed
        for block in comp["seed_fields"].values():
            self.assertEqual(
                block["verdict"],
                "external_blank_own_seed_only")
        self.assertIn("does not size", comp["sizing_note"])

    def test_external_numeric_compare_percent_and_projection(self):
        comp = ds.compare_external(
            self.seed,
            external_probabilities={"ASN_LOD_probability": 90},  # percent form
            external_projection={"hod": 1140.0, "lod": 990.0},
            daily_open=1000.0)
        block = comp["seed_fields"]["ASN_LOD_probability"]
        self.assertAlmostEqual(block["external_probability"], 0.9)
        self.assertAlmostEqual(block["diff_pp_own_minus_external"], 10.0)
        self.assertIn("diff_points_own_median_minus_external",
                      comp["projection"]["hod"])

    def test_external_percent_unit_explicit(self):
        # Regression: typed 1 (meaning 1%) became probability 1.0.
        for raw, want in ((1, 0.01), (0.5, 0.005), (90, 0.9), (100, 1.0),
                          (0, 0.0)):
            block = ds.compare_external(
                self.seed,
                external_probabilities={"ASN_LOD_probability": raw},
            )["seed_fields"]["ASN_LOD_probability"]
            self.assertAlmostEqual(block["external_probability"], want)
            self.assertEqual(block["external_probability_unit"], "percent")
        for raw in (101, -1):
            with self.assertRaises(ValueError):
                ds.compare_external(self.seed,
                              external_probabilities={"ASN_LOD_probability": raw})
        # Probability unit is opt-in and equally strict.
        block = ds.compare_external(
            self.seed, external_probabilities={"ASN_LOD_probability": 0.01},
            external_probability_unit="probability",
        )["seed_fields"]["ASN_LOD_probability"]
        self.assertAlmostEqual(block["external_probability"], 0.01)
        with self.assertRaises(ValueError):
            ds.compare_external(self.seed,
                          external_probabilities={"ASN_LOD_probability": 1.5},
                          external_probability_unit="probability")
        with self.assertRaises(ValueError):
            ds.compare_external(self.seed, external_probability_unit="fraction")

    def test_summary_lines_thin_seed(self):
        # Scout blocker: no daily candles -> TypeError, not a thin line.
        thin = ds.build_seed(make_bars(1)[:100], "MNQ")
        self.assertEqual(thin["daily_distribution"]["n"], 0)
        lines = ds.summary_lines(thin)
        self.assertTrue(any("thin" in line and "n/a" in line
                            for line in lines))

    def test_summary_lines_no_tables(self):
        proj = ds.project_daily(self.seed, 1000.0)
        lines = ds.summary_lines(self.seed, proj)
        self.assertTrue(lines)
        for line in lines:
            self.assertNotIn("|", line)
            self.assertNotIn("---", line)


if __name__ == "__main__":
    unittest.main()
