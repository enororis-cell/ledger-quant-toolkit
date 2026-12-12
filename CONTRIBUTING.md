# Contributing

Thanks for helping. Ground rules, matching the toolkit's design:

1. **Fail closed.** Invalid, non-finite, or insufficient input raises;
   never silently repair, floor, annualise, or invent a value.
2. **Sample-size honesty.** Any new rate/statistic carries `n` and an
   n-label (thin <10, developing <40, established ≥40).
3. **Stdlib only.** No new runtime dependencies.
4. **No data, no secrets.** Do not commit market data, credentials,
   account identifiers, or third-party statistics.
5. **Tests first.** Every change ships with `unittest` coverage;
   `python -m unittest discover -s tests` must pass.

Open an issue before large changes so the design stays coherent.
