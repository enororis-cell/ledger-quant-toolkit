"""Ledger Quant Toolkit: fail-closed quant research utilities.

Modules:
  brier_scoring   -- append-only prediction ledger + calibration scoring
  session_seed    -- session statistics from your own 1-minute bars
  island_health   -- sample-shrunk archetype ("island") health scoring
  quant_formulas  -- PSR/DSR, range volatility, Kelly diagnostic, CVaR
"""

__version__ = "0.1.0"
__all__ = ["brier_scoring", "session_seed", "island_health", "quant_formulas"]
