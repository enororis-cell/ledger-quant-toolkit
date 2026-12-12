import math, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ledger_quant import quant_formulas as qf

class TestPSRDSR(unittest.TestCase):
    def test_psr_at_benchmark_is_half(self):
        self.assertAlmostEqual(qf.probabilistic_sharpe(0.0, 0.0, 100, 0.0, 3.0), 0.5)
    def test_psr_textbook_direction(self):
        # SR .1, n=252, normal: z=.1*sqrt(251)/sqrt(1+.5*.01)=1.58 -> ~0.943
        self.assertAlmostEqual(qf.probabilistic_sharpe(0.1, 0.0, 252, 0.0, 3.0), 0.943, places=3)
    def test_psr_negative_skew_penalised(self):
        self.assertLess(qf.probabilistic_sharpe(0.1, 0, 252, -1.0, 6.0),
                        qf.probabilistic_sharpe(0.1, 0, 252, 0.0, 3.0))
    def test_dsr_unavailable_without_ledger(self):
        r = [0.01, -0.005, 0.02, 0.0, 0.015] * 10
        for kw in ({}, {"n_trials": 100}, {"sr_variance": 0.01}):
            out = qf.deflated_sharpe(r, **kw)
            self.assertFalse(out["available"]); self.assertIsNone(out["dsr"])
    def test_dsr_deflates_with_trials(self):
        r = [0.01, -0.005, 0.02, 0.0, 0.015] * 10
        few = qf.deflated_sharpe(r, n_trials=2, sr_variance=0.01)["dsr"]
        many = qf.deflated_sharpe(r, n_trials=1000, sr_variance=0.01)["dsr"]
        self.assertLess(many, few)
        self.assertGreater(qf.expected_max_sharpe(100, 0.01), 0)
        self.assertEqual(qf.expected_max_sharpe(1, 0.01), 0.0)
    def test_fail_closed(self):
        for fn in (lambda: qf.probabilistic_sharpe(float("nan"), 0, 10, 0, 3),
                   lambda: qf.probabilistic_sharpe(0.1, 0, 1, 0, 3),
                   lambda: qf.expected_max_sharpe(0, 0.01),
                   lambda: qf.expected_max_sharpe(10, 0),
                   lambda: qf.sharpe_ratio([1.0, 1.0]),
                   lambda: qf.psr_from_returns([0.01, "x", 0.02, 0.0]),
                   lambda: qf.psr_from_returns([True, 0.01, 0.02, 0.0])):
            with self.assertRaises(qf.QuantFormulaError): fn()

class TestRangeVol(unittest.TestCase):
    def test_parkinson_known(self):
        # ln(H/L)=0.02 each bar -> sigma=0.02/sqrt(4 ln2)=0.01201
        bars = [(math.exp(0.02), 1.0)] * 20
        out = qf.parkinson_vol(bars, periods_per_year=252)
        self.assertAlmostEqual(out["sigma_per_bar"], 0.012013, places=5)
        self.assertAlmostEqual(out["sigma_annualised"], 0.012013 * math.sqrt(252), places=4)
    def test_gk_open_close_same(self):
        bars = [(100.0, 101.0, 99.0, 100.0)] * 10
        expect = math.sqrt(0.5 * math.log(101 / 99) ** 2)
        self.assertAlmostEqual(qf.garman_klass_vol(bars)["sigma_per_bar"], expect)
    def test_gk_extreme_move_still_nonnegative(self):
        # |ln(C/O)| <= ln(H/L) for consistent OHLC and 2ln2-1<0.5, so GK
        # terms cannot go negative on validated bars; guard stays as defence.
        bars = [(99.9, 100.1, 99.9, 100.1)] * 5
        out = qf.garman_klass_vol(bars)
        self.assertGreaterEqual(out["variance_per_bar"], 0)
        self.assertEqual(out["negative_bars"], 0)
    def test_bad_bars(self):
        for fn in (lambda: qf.parkinson_vol([(99.0, 101.0)]),
                   lambda: qf.parkinson_vol([]),
                   lambda: qf.garman_klass_vol([(100.0, 99.0, 98.0, 100.0)]),
                   lambda: qf.parkinson_vol([(101.0, 0.0)])):
            with self.assertRaises(qf.QuantFormulaError): fn()

class TestKelly(unittest.TestCase):
    def test_textbook(self):
        out = qf.kelly_diagnostic(0.6, 1.0)
        self.assertAlmostEqual(out["kelly_full"], 0.2)
        self.assertAlmostEqual(out["kelly_half"], 0.1)
        self.assertAlmostEqual(out["kelly_at_p_minus_5pp"], 0.1)
        self.assertTrue(out["diagnostic_only"])
    def test_no_edge_zero(self):
        self.assertEqual(qf.kelly_diagnostic(0.4, 1.0)["kelly_full"], 0.0)
        self.assertAlmostEqual(qf.kelly_diagnostic(0.5, 3.0)["breakeven_p"], 0.25)
    def test_fail_closed(self):
        for p, b in ((1.0, 1.0), (0.0, 1.0), (0.6, 0.0), (0.6, -2), (float("inf"), 1)):
            with self.assertRaises(qf.QuantFormulaError): qf.kelly_diagnostic(p, b)

class TestSortinoCVaR(unittest.TestCase):
    def test_sortino_known(self):
        r = [0.02, -0.01, 0.02, -0.01]  # mean .005, DD=sqrt(2*.0001/4)=.007071
        self.assertAlmostEqual(qf.sortino_ratio(r)["sortino"], 0.7071, places=4)
    def test_sortino_no_downside_fails(self):
        with self.assertRaises(qf.QuantFormulaError): qf.sortino_ratio([0.01, 0.02])
    def test_cvar_known(self):
        r = [-0.10, -0.05] + [0.01] * 18  # n=20, alpha .9 -> tail 2
        out = qf.historical_cvar(r, alpha=0.90)
        self.assertAlmostEqual(out["cvar"], 0.075); self.assertAlmostEqual(out["var"], 0.05)
        self.assertEqual(out["tail_n"], 2); self.assertEqual(out["n_label"], "developing")
    def test_cvar_fail_closed(self):
        for fn in (lambda: qf.historical_cvar([0.01] * 4),
                   lambda: qf.historical_cvar([0.01] * 20, alpha=1.0),
                   lambda: qf.historical_cvar([0.01] * 20, alpha=0.5)):
            with self.assertRaises(qf.QuantFormulaError): fn()

if __name__ == "__main__":
    unittest.main()
