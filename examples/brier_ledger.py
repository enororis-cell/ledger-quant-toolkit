"""Register a probability call, resolve it, print the calibration report.

Run from the repo root:  PYTHONPATH=src python examples/brier_ledger.py
"""
import tempfile, os
from ledger_quant.brier_scoring import BrierLedger, from_session_verdict, report

path = os.path.join(tempfile.mkdtemp(), "predictions.jsonl")
ledger = BrierLedger(path)
rec = ledger.register(from_session_verdict({
    "kind": "session", "session": "ny1", "symbol": "MNQ",
    "event": "session_false", "probability": 0.72, "sample_n": 96,
    "resolve_by": "2099-12-14T16:30:00-05:00", "source": "example-model",
}))
ledger.resolve(rec["prediction_id"], 1, evidence="session closed false")
print(report(ledger))  # n=1 -> labeled "thin", never "calibrated"
