import json, math, os, sys, tempfile, unittest
from datetime import datetime, timezone, timedelta
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ledger_quant import brier_scoring as B

WG = {"kind":"session","session":"ny1","symbol":"MNQ","event":"ny1_false",
      "probability":0.7188,"sample_n":96,"resolve_by":"2026-12-14T16:30:00-05:00",
      "source":"session-call","bias":"long reversal after dip"}
CR = {"spec_id":"SPEC-1","predicted_pass_probability":0.3,
      "resolve_by":"2026-12-21T19:30:00-05:00"}

class T(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(); self.led = B.BrierLedger(os.path.join(self.dir,"l.jsonl"))
    def reg(self, d=WG): return self.led.register(B.from_session_verdict(dict(d)))
    def test_register_resolve_score(self):
        r = self.reg(); self.led.resolve(r["prediction_id"], 1)
        rep = B.report(self.led)
        self.assertEqual(rep["overall"]["n"], 1)
        self.assertAlmostEqual(rep["overall"]["brier"], (0.7188-1)**2, places=6)
        self.assertEqual(rep["by"]["session"]["ny1"]["n"], 1)
        self.assertEqual(rep["pending"], 0)
    def test_idempotent(self):
        a, b = self.reg(), self.reg()
        self.assertTrue(b["duplicate"]); self.assertEqual(a["prediction_id"], b["prediction_id"])
    def test_immutable_resolution(self):
        r = self.reg(); self.led.resolve(r["prediction_id"], 0)
        with self.assertRaises(ValueError): self.led.resolve(r["prediction_id"], 1)
    def test_unknown_and_bad_outcome(self):
        r = self.reg()
        for bad in (True, 2, -1, "1", 0.5, None):
            with self.assertRaises(ValueError): self.led.resolve(r["prediction_id"], bad)
        with self.assertRaises(ValueError): self.led.resolve("nope", 1)
    def test_probability_validation(self):
        for bad in (True, float("nan"), float("inf"), -0.1, 1.1, "0.7", None):
            with self.assertRaises(ValueError): B.from_session_verdict({**WG, "probability": bad})
        for ok in (0, 1, 0.5):
            B.from_session_verdict({**WG, "probability": ok})
    def test_missing_fields_fail_closed(self):
        for k in ("session","symbol","event","resolve_by"):
            d = {x:y for x,y in WG.items() if x != k}
            with self.assertRaises(ValueError): B.from_session_verdict(d)
        with self.assertRaises(ValueError): B.from_session_verdict({**WG, "session":"tokyo"})
        with self.assertRaises(ValueError): B.from_session_verdict({**WG, "resolve_by":"2026-12-14T16:30:00"})  # no tz
        with self.assertRaises(ValueError): B.from_session_verdict({**WG, "sample_n": True})
    def test_spec_adapter(self):
        rec = B.from_strategy_spec(dict(CR)); self.assertEqual(rec["kind"], "spec")
        with self.assertRaises(ValueError):
            B.from_strategy_spec({"spec_id":"X","resolve_by":CR["resolve_by"]})  # no invented p
    def test_calibration_bins_skill_ece(self):
        rows = [{"probability":0.9,"outcome":1},{"probability":0.9,"outcome":0},
                {"probability":0.1,"outcome":0},{"probability":0.1,"outcome":0}]
        s = B.score_rows(rows)
        self.assertEqual(s["base_rate"], 0.25); self.assertEqual(len(s["bins"]), 2)
        self.assertGreater(s["ece"], 0); self.assertIsNotNone(s["brier_skill_vs_climatology"])
    def test_perfect_and_worst(self):
        self.assertEqual(B.score_rows([{"probability":1,"outcome":1}])["brier"], 0)
        self.assertEqual(B.score_rows([{"probability":1,"outcome":0}])["brier"], 1)
        self.assertEqual(B.score_rows([])["brier"], None)
    def test_down_only_calibration(self):
        rows = [{"probability":0.8,"outcome":0}]*20
        c = B.calibrated_probability(0.8, rows)
        self.assertLess(c["calibrated"], 0.8)
        rows2 = [{"probability":0.8,"outcome":1}]*20
        self.assertLessEqual(B.calibrated_probability(0.8, rows2)["calibrated"], 0.8)  # never raises
    def test_thin_labels(self):
        self.assertEqual(B.score_rows([{"probability":.5,"outcome":1}]*5)["label"], "thin")
        self.assertEqual(B.score_rows([{"probability":.5,"outcome":1}]*40)["label"], "established")
    def test_late_and_overdue(self):
        r = self.reg()
        late = datetime(2026,12,15,tzinfo=timezone.utc)
        self.assertTrue(self.led.pending(now=late)[0]["overdue"])
        self.assertTrue(self.led.resolve(r["prediction_id"], 1, now=late)["late"])
    def test_corrupt_ledger_refuses(self):
        self.reg()
        with open(self.led.path,"a") as f: f.write("{garbage\n")
        with self.assertRaises(ValueError): B.report(self.led)
    def test_cli_roundtrip(self):
        p = self.led.path
        self.assertEqual(B._cli(["--ledger",p,"register",json.dumps(WG)]), 0)
        self.assertEqual(B._cli(["--ledger",p,"report"]), 0)
        self.assertEqual(B._cli(["--ledger",p,"register",json.dumps({**WG,"probability":2})]), 2)

if __name__ == "__main__":
    unittest.main()

class ScoutRegressions(unittest.TestCase):
    def setUp(self):
        self.dir=tempfile.mkdtemp(); self.led=B.BrierLedger(os.path.join(self.dir,"l.jsonl"))
        self.now=datetime(2026,12,12,tzinfo=timezone.utc)
    def reg(self,d=WG): return self.led.register(B.from_session_verdict(dict(d)),now=self.now)
    def test_forged_id(self):
        for bad in ({**WG,"prediction_id":"deadbeefdeadbeef","probability":5},
                    {**WG,"prediction_id":"deadbeefdeadbeef"},
                    {"kind":"x","probability":5,"prediction_id":"abc","event":"e","source":"s","resolve_by":WG["resolve_by"]}):
            with self.assertRaises(ValueError):
                try: self.led.register(B.from_session_verdict(dict(bad)),now=self.now)
                except Exception: self.led.register(dict(bad),now=self.now)
        self.assertEqual(B._cli(["--ledger",self.led.path,"register",json.dumps({**WG,"prediction_id":"f"*16})]),2)
    def test_hindsight(self):
        with self.assertRaises(ValueError): self.reg({**WG,"resolve_by":"2020-01-01T00:00:00+00:00","probability":1})
    def test_bin_p03_single(self):
        s=B.score_rows([{"probability":0.3,"outcome":1}])
        self.assertEqual(sum(b["n"] for b in s["bins"]),1); self.assertLessEqual(s["ece"],1)
    def test_duplicate_note_variants_and_conflict(self):
        a=self.reg(); b=self.reg({**WG,"bias":"other note","sample_n":1})
        self.assertTrue(b["duplicate"]); self.assertEqual(a["prediction_id"],b["prediction_id"])
        with self.assertRaises(ValueError): self.reg({**WG,"probability":0.5})
        self.assertEqual(len(self.led.pending(now=self.now)),1)
    def test_forged_ledger_rows(self):
        r=self.reg(); self.led.resolve(r["prediction_id"],1,now=self.now)
        with open(self.led.path) as f: lines=f.readlines()
        for extra in (lines[-1], json.dumps({"type":"prediction","kind":"x","probability":5,"prediction_id":"abc"})+"\n"):
            with open(self.led.path,"w") as f: f.writelines(lines+[extra])
            with self.assertRaises(ValueError): B.report(self.led)
    def test_concurrent_register_resolve(self):
        import multiprocessing as mp
        rec=B.from_session_verdict(dict(WG))
        def worker(path,rec,now,q):
            try: q.put(("ok",B.BrierLedger(path).register(rec,now=now).get("duplicate",False)))
            except Exception as e: q.put(("err",str(e)))
        q=mp.Queue(); ps=[mp.Process(target=worker,args=(self.led.path,rec,self.now,q)) for _ in range(8)]
        [p.start() for p in ps]; [p.join() for p in ps]
        self.assertEqual(len(self.led.pending(now=self.now)),1)
        def rworker(path,pid,now,q):
            try: B.BrierLedger(path).resolve(pid,1,now=now); q.put("ok")
            except Exception: q.put("err")
        q=mp.Queue(); ps=[mp.Process(target=rworker,args=(self.led.path,rec["prediction_id"],self.now,q)) for _ in range(8)]
        [p.start() for p in ps]; [p.join() for p in ps]
        self.assertEqual([q.get() for _ in ps].count("ok"),1)
        self.assertEqual(B.report(self.led)["overall"]["n"],1)
    def test_calibration_prior_and_p1_bin(self):
        rows=[{"probability":1.0,"outcome":0}]*5
        for bad in (-5,0,float("nan"),float("inf"),True,"10"):
            with self.assertRaises(ValueError): B.calibrated_probability(0.95,rows,prior_strength=bad)
        c=B.calibrated_probability(0.95,rows); self.assertEqual(c["bin_n"],5)
        self.assertGreaterEqual(c["calibrated"],0); self.assertLessEqual(c["calibrated"],0.95)
        self.assertEqual(B.calibrated_probability(1.0,rows)["bin_n"],5)
