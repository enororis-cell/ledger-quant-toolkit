# Ledger Quant Toolkit

Fail-closed, stdlib-only Python utilities for honest quantitative
research: score your own probability calls, seed session statistics
from your own bars, shrink thin-sample strategy rankings, and compute
textbook risk formulas without fabricated inputs.

**Design rule:** the ledger is the only source of truth, and nothing
learns from data it has not scored. Every rate carries its sample
size; thin samples are labeled, never presented as established;
invalid input raises instead of being silently repaired.

## Modules

| Module | What it does |
|---|---|
| `ledger_quant.brier_scoring` | Append-only prediction ledger (JSONL, file-locked, content-hash IDs). Brier score, log loss, calibration bins, ECE, Brier skill vs. climatology, and a **down-only** calibrated probability (calibration may shrink a stated probability, never raise it). Hindsight registration and double resolution are refused. |
| `ledger_quant.session_seed` | Session statistics from your own 1-minute bars: over/under true/false/broken probabilities for four fixed ET sessions, P(high/low-of-day in window), mode-to-median daily-candle distribution with a P10/P30/P50/P70 ladder, weekday slices, and a projection from today's open. Completed days only — no look-ahead, forming days excluded by a close-edge gate. |
| `ledger_quant.island_health` | Sample-shrunk health scoring for protected strategy archetypes ("islands"), so a 16-trade PF-25 incumbent cannot outrank a 190-trade PF-1.46 one. Guarded shadow allocation with an exploration floor, a research feed that only teaches from proven (n≥300) nodes, and a hash-chained append-only ledger verified by recomputing every content hash. |
| `ledger_quant.quant_formulas` | Textbook formulas, reimplemented fail-closed: Probabilistic & Deflated Sharpe (DSR refuses to assume a trial count or Sharpe variance — supply them from your trial ledger, including rejects), Parkinson & Garman–Klass range volatility, binary Kelly as a **diagnostic only** (never a position size), Sortino, historical VaR/CVaR. |

## Install

```bash
pip install -e .          # from a clone; Python 3.10+, no dependencies
```

Or just put `src/` on your `PYTHONPATH` — everything is stdlib only.

## Quick start

Score a probability call honestly:

```python
from ledger_quant.brier_scoring import BrierLedger, from_session_verdict, report

ledger = BrierLedger("predictions.jsonl")
rec = ledger.register(from_session_verdict({
    "kind": "session", "session": "ny1", "symbol": "MNQ",
    "event": "session_false", "probability": 0.72, "sample_n": 96,
    "resolve_by": "2026-12-14T16:30:00-05:00", "source": "my-model",
}))
ledger.resolve(rec["prediction_id"], 1, evidence="session closed false")
print(report(ledger))   # n is labeled thin/developing/established
```

Deflated Sharpe that refuses to invent its inputs:

```python
from ledger_quant.quant_formulas import deflated_sharpe

deflated_sharpe(daily_pnl)                      # -> available: False, with reason
deflated_sharpe(daily_pnl, n_trials=412,        # trials incl. rejects,
                sr_variance=0.04)               # measured across trials
```

Session seed from your own bars (ET-epoch 1m bars as JSON):

```bash
python -m ledger_quant.session_seed --bars-dir ./bars --symbols MNQ
```

See `examples/` for runnable snippets.

## Principles

- **Own data only.** No bundled market data, no third-party
  statistics, no network calls.
- **Fail closed.** Bool/NaN/inf/string numerics, corrupt ledger
  lines, missing evidence, and out-of-range probabilities raise.
- **Sample-size honesty.** `thin` (n<10), `developing` (n<40),
  `established` (n≥40) labels on every rate; Wilson intervals.
- **Trial counting.** Rejected ideas count as trials; DSR inputs
  come from the ledger, not from optimism.
- **No trading authority.** Nothing here places orders, sizes
  positions, or loosens a gate. Kelly output is a diagnostic.

## Tests

```bash
python -m unittest discover -s tests   # 89 tests, stdlib only
```

## License

MIT — see [LICENSE](LICENSE).

## Disclaimer

Research tooling, not financial advice. Past statistics do not
guarantee future results; thin samples are labeled for a reason.
