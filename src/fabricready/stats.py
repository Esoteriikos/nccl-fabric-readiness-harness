"""The few statistics the analysis needs."""

from __future__ import annotations

import math


def t_tail(t: float, freedom: float) -> float:
    """P(Student's t > t), by Wallace's approximation (1959)."""
    z = math.sqrt(freedom * math.log1p(t * t / freedom)) * (8 * freedom + 1) / (8 * freedom + 3)
    return 0.5 * math.erfc(math.copysign(z, t) / math.sqrt(2))


def holm[T](tests: list[tuple[float, T]], budget: float) -> list[T]:
    """Holm's step-down: the chance of any false positive in the family is at most `budget`."""
    kept: list[T] = []
    for i, (p_value, item) in enumerate(sorted(tests, key=lambda t: t[0])):
        if p_value > budget / (len(tests) - i):
            break
        kept.append(item)
    return kept


def hypergeometric_tail(k: int, n: int, slow: int, total: int) -> float:
    """P(at least k of n drawn samples are slow) when `slow` of `total` are."""
    if k <= max(0, n + slow - total):
        return 1.0

    def log_choose(a: int, b: int) -> float:
        return math.lgamma(a + 1) - math.lgamma(b + 1) - math.lgamma(a - b + 1)

    log_all = log_choose(total, n)
    return min(
        1.0,
        sum(
            math.exp(log_choose(slow, i) + log_choose(total - slow, n - i) - log_all)
            for i in range(k, min(n, slow) + 1)
        ),
    )


def quantile(ordered: list[float], q: float) -> float:
    position = q * (len(ordered) - 1)
    i = int(position)
    j = min(i + 1, len(ordered) - 1)
    return ordered[i] + (position - i) * (ordered[j] - ordered[i])


def log_mix(w: float, a: float, b: float) -> float:
    """log(w exp(a) + (1 - w) exp(b)), also where the exponentials are too small for a float."""
    if w >= 1:
        return a
    if w <= 0:
        return b
    a, b = a + math.log(w), b + math.log(1 - w)
    top = max(a, b)
    return top + math.log1p(math.exp(min(a, b) - top))
