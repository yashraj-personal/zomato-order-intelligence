"""Small, dependency-free implementations of the Part A statistical tests."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Sequence

import numpy as np


def _poly(coefficients: Sequence[float], x: float) -> float:
    """Evaluate coefficients stored from constant term to highest power."""
    value = 0.0
    for coefficient in reversed(coefficients):
        value = value * x + coefficient
    return value


def shapiro_wilk(values: Sequence[float]) -> tuple[float, float]:
    """Return Shapiro-Wilk W and Royston AS R94 approximate p-value.

    The implementation supports samples of 12 through 5,000 observations.
    The project samples 500 observations per weather group.
    """
    x = np.sort(np.asarray(values, dtype=float))
    n = int(x.size)
    if n < 12 or n > 5000:
        raise ValueError("Shapiro-Wilk requires 12 to 5,000 observations")
    data_range = float(x[-1] - x[0])
    if data_range < 1e-19:
        raise ValueError("Shapiro-Wilk is undefined for constant data")

    c1 = [0.0, 0.221157, -0.147981, -2.071190, 4.434685, -2.706056]
    c2 = [0.0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633]
    c5 = [-1.5861, -0.31082, -0.083751, 0.0038915]
    c6 = [-0.4803, -0.082676, 0.0030302]

    half = n // 2
    normal = NormalDist()
    expected = [
        normal.inv_cdf((index + 1 - 0.375) / (n + 0.25))
        for index in range(half)
    ]
    sum_squares = 2.0 * sum(value * value for value in expected)
    norm = math.sqrt(sum_squares)
    reciprocal_root_n = 1.0 / math.sqrt(n)
    a1 = _poly(c1, reciprocal_root_n) - expected[0] / norm
    if n > 5:
        a2 = -expected[1] / norm + _poly(c2, reciprocal_root_n)
        factor = math.sqrt(
            (sum_squares - 2.0 * expected[0] ** 2 - 2.0 * expected[1] ** 2)
            / (1.0 - 2.0 * a1**2 - 2.0 * a2**2)
        )
        expected[1] = a2
        first_unadjusted = 2
    else:
        factor = math.sqrt(
            (sum_squares - 2.0 * expected[0] ** 2) / (1.0 - 2.0 * a1**2)
        )
        first_unadjusted = 1
    expected[0] = a1
    for index in range(first_unadjusted, half):
        expected[index] *= -1.0 / factor

    weights = np.empty(n, dtype=float)
    for index in range(n):
        reverse = n - 1 - index
        if index < reverse:
            weights[index] = -expected[index]
        elif index > reverse:
            weights[index] = expected[reverse]
        else:
            weights[index] = 0.0

    scaled_x = x / data_range
    centered_weights = weights - float(weights.mean())
    centered_x = scaled_x - float(scaled_x.mean())
    ss_weights = float(np.dot(centered_weights, centered_weights))
    ss_x = float(np.dot(centered_x, centered_x))
    cross = float(np.dot(centered_weights, centered_x))
    root_product = math.sqrt(ss_weights * ss_x)
    w1 = ((root_product - cross) * (root_product + cross)) / (ss_weights * ss_x)
    w1 = min(1.0, max(1e-19, w1))
    w = min(1.0, max(0.0, 1.0 - w1))

    log_n = math.log(n)
    mean = _poly(c5, log_n)
    sd = math.exp(_poly(c6, log_n))
    z = (math.log(w1) - mean) / sd
    p_value = 0.5 * math.erfc(z / math.sqrt(2.0))
    return w, p_value


def _average_ranks(values: Sequence[float]) -> tuple[np.ndarray, list[int]]:
    """Return one-based average ranks and tie-group sizes."""
    array = np.asarray(values, dtype=float)
    order = np.argsort(array, kind="mergesort")
    sorted_values = array[order]
    ranks = np.empty(len(array), dtype=float)
    ties: list[int] = []
    start = 0
    while start < len(array):
        stop = start + 1
        while stop < len(array) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = ((start + 1) + stop) / 2.0
        ties.append(stop - start)
        start = stop
    return ranks, ties


def mann_whitney_u(first: Sequence[float], second: Sequence[float]) -> tuple[float, float]:
    """Two-sided large-sample Mann-Whitney U test with tie and continuity correction."""
    x = np.asarray(first, dtype=float)
    y = np.asarray(second, dtype=float)
    n1, n2 = int(x.size), int(y.size)
    if not n1 or not n2:
        raise ValueError("Mann-Whitney requires two non-empty samples")
    ranks, ties = _average_ranks(np.concatenate((x, y)))
    u1 = float(ranks[:n1].sum() - n1 * (n1 + 1) / 2.0)
    mean_u = n1 * n2 / 2.0
    total = n1 + n2
    tie_sum = sum(size**3 - size for size in ties)
    variance = n1 * n2 / 12.0 * (total + 1 - tie_sum / (total * (total - 1)))
    if variance <= 0:
        raise ValueError("Mann-Whitney variance is zero")
    z = max(0.0, abs(u1 - mean_u) - 0.5) / math.sqrt(variance)
    p_value = math.erfc(z / math.sqrt(2.0))
    return min(u1, n1 * n2 - u1), p_value


def chi_square_survival(statistic: float, degrees_of_freedom: int) -> float:
    """Chi-square survival function for positive integer degrees of freedom."""
    if statistic < 0 or degrees_of_freedom < 1:
        raise ValueError("Invalid chi-square statistic or degrees of freedom")
    z = statistic / 2.0
    if degrees_of_freedom % 2 == 0:
        shape = degrees_of_freedom // 2
        return math.exp(-z) * sum(z**index / math.factorial(index) for index in range(shape))
    q = math.erfc(math.sqrt(z))
    shape = 0.5
    for _ in range((degrees_of_freedom - 1) // 2):
        q += math.exp(-z) * z**shape / math.gamma(shape + 1.0)
        shape += 1.0
    return min(1.0, max(0.0, q))


def kruskal_wallis(groups: Sequence[Sequence[float]]) -> tuple[float, float]:
    """Kruskal-Wallis H statistic with tie correction and chi-square p-value."""
    samples = [np.asarray(group, dtype=float) for group in groups]
    if len(samples) < 2 or any(sample.size == 0 for sample in samples):
        raise ValueError("Kruskal-Wallis needs at least two non-empty groups")
    lengths = [int(sample.size) for sample in samples]
    ranks, ties = _average_ranks(np.concatenate(samples))
    total = sum(lengths)
    offset = 0
    rank_sums = []
    for size in lengths:
        rank_sums.append(float(ranks[offset:offset + size].sum()))
        offset += size
    h = 12.0 / (total * (total + 1.0)) * sum(
        rank_sum * rank_sum / size for rank_sum, size in zip(rank_sums, lengths)
    ) - 3.0 * (total + 1.0)
    tie_correction = 1.0 - sum(size**3 - size for size in ties) / (total**3 - total)
    if tie_correction <= 0:
        raise ValueError("Kruskal-Wallis tie correction is zero")
    h /= tie_correction
    return h, chi_square_survival(h, len(samples) - 1)


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Continued fraction used by the regularized incomplete beta function."""
    max_iterations, epsilon, tiny = 300, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    result = d
    for iteration in range(1, max_iterations + 1):
        aa = iteration * (b - iteration) * x / ((qam + 2.0 * iteration) * (a + 2.0 * iteration))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        result *= d * c
        aa = -(a + iteration) * (qab + iteration) * x / ((a + 2.0 * iteration) * (qap + 2.0 * iteration))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        result *= delta
        if abs(delta - 1.0) < epsilon:
            return result
    raise ArithmeticError("Incomplete beta continued fraction did not converge")


def regularized_beta(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta I_x(a, b), using only the standard library."""
    if a <= 0 or b <= 0 or not 0.0 <= x <= 1.0:
        raise ValueError("Invalid incomplete beta arguments")
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0
    factor = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return factor * _beta_continued_fraction(a, b, x) / a
    return 1.0 - factor * _beta_continued_fraction(b, a, 1.0 - x) / b


def independent_t_test(first: Sequence[float], second: Sequence[float]) -> tuple[float, float, int]:
    """Two-sided pooled independent-samples t-test."""
    x = np.asarray(first, dtype=float)
    y = np.asarray(second, dtype=float)
    n1, n2 = int(x.size), int(y.size)
    df = n1 + n2 - 2
    pooled_variance = ((n1 - 1) * float(x.var(ddof=1)) + (n2 - 1) * float(y.var(ddof=1))) / df
    t_statistic = (float(x.mean()) - float(y.mean())) / math.sqrt(
        pooled_variance * (1.0 / n1 + 1.0 / n2)
    )
    p_value = regularized_beta(df / (df + t_statistic**2), df / 2.0, 0.5)
    return t_statistic, p_value, df


def one_way_anova(groups: Sequence[Sequence[float]]) -> tuple[float, float, int, int]:
    """One-way ANOVA F statistic and right-tail p-value."""
    samples = [np.asarray(group, dtype=float) for group in groups]
    if len(samples) < 2 or any(sample.size == 0 for sample in samples):
        raise ValueError("ANOVA needs at least two non-empty groups")
    total = sum(sample.size for sample in samples)
    group_means = [float(sample.mean()) for sample in samples]
    grand_mean = sum(float(sample.sum()) for sample in samples) / total
    ss_between = sum(sample.size * (mean - grand_mean) ** 2 for sample, mean in zip(samples, group_means))
    ss_within = sum(float(((sample - mean) ** 2).sum()) for sample, mean in zip(samples, group_means))
    dfn, dfd = len(samples) - 1, total - len(samples)
    f_statistic = (ss_between / dfn) / (ss_within / dfd)
    x = dfd / (dfd + dfn * f_statistic)
    p_value = regularized_beta(x, dfd / 2.0, dfn / 2.0)
    return f_statistic, p_value, dfn, dfd