"""Deflated Sharpe refuses to invent its trial-count inputs.

Run from the repo root:  PYTHONPATH=src python examples/deflated_sharpe.py
"""
from ledger_quant.quant_formulas import deflated_sharpe, kelly_diagnostic
from ledger_quant.island_health import shrunk_pf

daily_pnl = [0.01, -0.005, 0.02, 0.003] * 30
print(deflated_sharpe(daily_pnl))  # available: False -- inputs not fabricated
print(deflated_sharpe(daily_pnl, n_trials=412, sr_variance=0.04))
print(kelly_diagnostic(0.55, 2.0))  # diagnostic only, never a size
# Thin-sample PF-25 shrinks below a credible 190-trade PF-1.46:
print(shrunk_pf(25.0, 16), "<", shrunk_pf(1.46, 190))
