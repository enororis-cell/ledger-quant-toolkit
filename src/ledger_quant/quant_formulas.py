"""Quant formulas — fail-closed, stdlib only, diagnostic/gate inputs.

Reimplemented from textbook definitions (Kelly 1956; Parkinson 1980;
Garman & Klass 1980; Sortino; Bailey & Lopez de Prado 2012/2014 PSR/DSR)
No external data, no sizing authority: Kelly output is a
conviction diagnostic only, never a position size.

Fail-closed contract: invalid / non-finite / insufficient input raises
QuantFormulaError. Nothing is fabricated: DSR without ledger-supplied
trial count AND cross-trial Sharpe variance returns available=False.
Return series must be defined by the caller (daily PnL recommended);
Sharpe-family stats are per-observation, never silently annualised.
PSR/DSR assume iid returns — stated in every result.
"""
from __future__ import annotations

import math
from statistics import NormalDist

__version__ = "1.0.0"
_NORM = NormalDist()
_EULER_GAMMA = 0.5772156649015329


class QuantFormulaError(ValueError):
    pass


def _num(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise QuantFormulaError(f"{name} must be a number")
    x = float(x)
    if not math.isfinite(x):
        raise QuantFormulaError(f"{name} must be finite")
    return x


def _series(xs, name="returns", min_n=2):
    if isinstance(xs, (str, bytes)) or not hasattr(xs, "__iter__"):
        raise QuantFormulaError(f"{name} must be an iterable of numbers")
    out = [_num(v, f"{name}[{i}]") for i, v in enumerate(xs)]
    if len(out) < min_n:
        raise QuantFormulaError(f"{name} needs n>={min_n}, got {len(out)}")
    return out


def n_label(n):
    return "thin" if n < 10 else "developing" if n < 40 else "established"


def _mean(xs):
    return sum(xs) / len(xs)


def _sd(xs, ddof=1):
    m = _mean(xs)
    var = sum((x - m) ** 2 for x in xs) / (len(xs) - ddof)
    return math.sqrt(var)


def sharpe_ratio(returns):
    """Per-observation Sharpe (mean/sd, ddof=1). Zero variance fails closed."""
    r = _series(returns)
    sd = _sd(r)
    if sd == 0:
        raise QuantFormulaError("zero return variance; Sharpe undefined")
    return _mean(r) / sd


def skew_kurtosis(returns):
    """Population skew and NON-excess kurtosis (normal = 3), as PSR expects."""
    r = _series(returns, min_n=4)
    m, sd = _mean(r), _sd(r, ddof=0)
    if sd == 0:
        raise QuantFormulaError("zero return variance; moments undefined")
    z = [(x - m) / sd for x in r]
    return _mean([v ** 3 for v in z]), _mean([v ** 4 for v in z])


def probabilistic_sharpe(sr_hat, sr_benchmark, n, skew, kurtosis):
    """PSR = P(true SR > benchmark). kurtosis is non-excess (normal=3)."""
    sr_hat, sr_benchmark = _num(sr_hat, "sr_hat"), _num(sr_benchmark, "sr_benchmark")
    skew, kurtosis = _num(skew, "skew"), _num(kurtosis, "kurtosis")
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise QuantFormulaError("n must be an int >= 2")
    if kurtosis < 1:
        raise QuantFormulaError("non-excess kurtosis must be >= 1")
    denom_sq = 1.0 - skew * sr_hat + ((kurtosis - 1.0) / 4.0) * sr_hat ** 2
    if denom_sq <= 0:
        raise QuantFormulaError("PSR variance term non-positive; inputs inconsistent")
    z = (sr_hat - sr_benchmark) * math.sqrt(n - 1) / math.sqrt(denom_sq)
    return _NORM.cdf(z)


def psr_from_returns(returns, sr_benchmark=0.0):
    r = _series(returns, min_n=4)
    sr = sharpe_ratio(r)
    sk, ku = skew_kurtosis(r)
    return {"psr": probabilistic_sharpe(sr, sr_benchmark, len(r), sk, ku),
            "sr": sr, "sr_benchmark": _num(sr_benchmark, "sr_benchmark"),
            "n": len(r), "n_label": n_label(len(r)), "skew": sk, "kurtosis": ku,
            "assumption": "iid returns; per-observation Sharpe, not annualised"}


def expected_max_sharpe(n_trials, sr_variance):
    """E[max SR] across n_trials null trials (Bailey & Lopez de Prado)."""
    if isinstance(n_trials, bool) or not isinstance(n_trials, int) or n_trials < 1:
        raise QuantFormulaError("n_trials must be an int >= 1 (ledger count, incl. rejects)")
    var = _num(sr_variance, "sr_variance")
    if var <= 0:
        raise QuantFormulaError("sr_variance must be > 0")
    if n_trials == 1:
        return 0.0
    g = _EULER_GAMMA
    return math.sqrt(var) * ((1 - g) * _NORM.inv_cdf(1 - 1.0 / n_trials)
                             + g * _NORM.inv_cdf(1 - 1.0 / (n_trials * math.e)))


def deflated_sharpe(returns, n_trials=None, sr_variance=None):
    """DSR vs best-of-N luck. Missing ledger inputs => unavailable, never assumed."""
    r = _series(returns, min_n=4)
    if n_trials is None or sr_variance is None:
        return {"available": False, "dsr": None,
                "reason": "n_trials and sr_variance must come from the ledger "
                          "(every trial incl. rejects); not fabricated",
                "n": len(r), "n_label": n_label(len(r))}
    sr0 = expected_max_sharpe(n_trials, sr_variance)
    out = psr_from_returns(r, sr_benchmark=sr0)
    return {"available": True, "dsr": out.pop("psr"), "sr_star_expected_max": sr0,
            "n_trials": n_trials, "sr_variance": float(sr_variance), **out}


def _ohlc_bars(bars, need_oc):
    if isinstance(bars, (str, bytes)) or not hasattr(bars, "__iter__"):
        raise QuantFormulaError("bars must be an iterable of dicts/tuples")
    out = []
    for i, b in enumerate(bars):
        if isinstance(b, dict):
            try:
                h, l = b["high"], b["low"]
                o, c = (b["open"], b["close"]) if need_oc else (None, None)
            except KeyError as e:
                raise QuantFormulaError(f"bars[{i}] missing {e}") from e
        else:
            seq = list(b)
            if need_oc and len(seq) != 4:
                raise QuantFormulaError(f"bars[{i}] must be (open, high, low, close)")
            if not need_oc and len(seq) != 2:
                raise QuantFormulaError(f"bars[{i}] must be (high, low)")
            o, h, l, c = seq if need_oc else (None, seq[0], seq[1], None)
        h, l = _num(h, f"bars[{i}].high"), _num(l, f"bars[{i}].low")
        if h <= 0 or l <= 0 or h < l:
            raise QuantFormulaError(f"bars[{i}] invalid high/low")
        if need_oc:
            o, c = _num(o, f"bars[{i}].open"), _num(c, f"bars[{i}].close")
            if o <= 0 or c <= 0 or not (l <= min(o, c) and max(o, c) <= h):
                raise QuantFormulaError(f"bars[{i}] OHLC inconsistent")
            out.append((o, h, l, c))
        else:
            out.append((h, l))
    if not out:
        raise QuantFormulaError("bars empty")
    return out


def _vol_result(var_per_bar, n, periods_per_year, method, extra=None):
    if var_per_bar < 0:
        raise QuantFormulaError(f"{method} variance negative ({var_per_bar}); "
                                "gap-dominated sample, estimator invalid — not floored")
    out = {"method": method, "n": n, "n_label": n_label(n),
           "sigma_per_bar": math.sqrt(var_per_bar), "variance_per_bar": var_per_bar,
           "assumption": "no overnight gaps/drift; futures gaps violate this — label use"}
    if periods_per_year is not None:
        p = _num(periods_per_year, "periods_per_year")
        if p <= 0:
            raise QuantFormulaError("periods_per_year must be > 0")
        out["sigma_annualised"] = out["sigma_per_bar"] * math.sqrt(p)
        out["periods_per_year"] = p
    if extra:
        out.update(extra)
    return out


def parkinson_vol(bars_hl, periods_per_year=None):
    """Parkinson (1980): var = mean(ln(H/L)^2) / (4 ln 2)."""
    bars = _ohlc_bars(bars_hl, need_oc=False)
    var = _mean([math.log(h / l) ** 2 for h, l in bars]) / (4 * math.log(2))
    return _vol_result(var, len(bars), periods_per_year, "parkinson")


def garman_klass_vol(bars_ohlc, periods_per_year=None):
    """Garman-Klass (1980): 0.5 ln(H/L)^2 - (2ln2-1) ln(C/O)^2, averaged.
    Negative mean variance (gap days) fails closed; per-bar negatives counted."""
    bars = _ohlc_bars(bars_ohlc, need_oc=True)
    terms = [0.5 * math.log(h / l) ** 2 - (2 * math.log(2) - 1) * math.log(c / o) ** 2
             for o, h, l, c in bars]
    return _vol_result(_mean(terms), len(bars), periods_per_year, "garman_klass",
                       {"negative_bars": sum(1 for t in terms if t < 0)})


def kelly_diagnostic(p_win, payoff_b):
    """Binary Kelly f*=(p*b-(1-p))/b as conviction diagnostic ONLY.
    p must be Brier-calibrated (down-only) upstream; certainty rejected.
    Never a position size."""
    p, b = _num(p_win, "p_win"), _num(payoff_b, "payoff_b")
    if not 0 < p < 1:
        raise QuantFormulaError("p_win must be in (0,1); p=1 certainty rejected")
    if b <= 0:
        raise QuantFormulaError("payoff_b (target/stop) must be > 0")
    def f(pp):
        return max(0.0, (pp * b - (1 - pp)) / b)
    full = f(p)
    return {"kelly_full": full, "kelly_half": full / 2, "kelly_quarter": full / 4,
            "kelly_at_p_minus_5pp": f(max(0.0, p - 0.05)) if p > 0.05 else 0.0,
            "breakeven_p": 1.0 / (1.0 + b), "edge": p * b - (1 - p),
            "diagnostic_only": True,
            "note": "sanity cap on conviction, never a position size"}


def sortino_ratio(returns, target=0.0):
    """Mean excess / downside deviation (all-n denominator). No downside => fail."""
    r = _series(returns)
    t = _num(target, "target")
    dd = math.sqrt(_mean([min(0.0, x - t) ** 2 for x in r]))
    if dd == 0:
        raise QuantFormulaError("no downside observations; Sortino undefined, not infinite")
    return {"sortino": (_mean(r) - t) / dd, "downside_deviation": dd,
            "mean": _mean(r), "target": t, "n": len(r), "n_label": n_label(len(r))}


def historical_cvar(returns, alpha=0.95):
    """Historical VaR/CVaR on losses=-returns. Tail = worst ceil((1-alpha)n)
    losses; CVaR is their mean, VaR the smallest loss in that tail.
    Empirical only — no Gaussian assumption; thin tails labelled."""
    r = _series(returns, min_n=5)
    a = _num(alpha, "alpha")
    if not 0.5 < a < 1:
        raise QuantFormulaError("alpha must be in (0.5, 1)")
    losses = sorted((-x for x in r), reverse=True)
    tail_n = max(1, math.ceil((1 - a) * len(r)))
    tail = losses[:tail_n]
    return {"alpha": a, "var": tail[-1], "cvar": _mean(tail), "tail_n": tail_n,
            "n": len(r), "n_label": n_label(len(r)),
            "method": "historical", "worst_loss": losses[0]}
