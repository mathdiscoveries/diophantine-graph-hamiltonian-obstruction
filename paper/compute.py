#!/usr/bin/env python3
"""Hermetic zero-float integer cross-check for Diophantine graph D_N obstruction.

Independently verifies in exact integer arithmetic:
1. Modular rules (Proposition 1) across every edge of D_17, D_33, and D_513.
2. Complete neighbor lists of 2^(p+2) and odd neighbor lists of primes
   q in {2^p - 1, 2^p + 3}, plus exact cut sizes |L| = 2u, |H| = 2u - 2,
   and exact crossing edge set {(x-2,x), (q1-2,q1), (q2+2,q2)} for p in {2, 3, 7}.
3. Valid Hamiltonian path 2,4,6,8,1,3,5,7,9 in D_9 with unused graph edge {8,3}.
4. Exact exhaustive backtracking confirmation that D_17 has no Hamiltonian path,
   verification of Batta-Hajdu-Pongracz's explicit Hamiltonian path at N = 16k^2
   for k = 1, 2, 3 (N = 16, 64, 144), and verification of the Math.SE 5090086
   two-run path at N = m^2 - 1 and of the paper's extension to N = m^2 for odd m
   in {3, 5, 7, 9}.
5. Deterministic prime-pair census for all 2 <= p <= 5000 (Theorem 5 filter +
   bit-shift Lucas-Lehmer test + explicit small prime factors of 2^p + 3 for all
   7 surviving Mersenne exponents p in {19, 31, 127, 607, 1279, 2203, 4423}),
   plus exact modular-congruence divisibility checks on all 5 larger p = 7 (mod 12)
   exponents among the 51 published Mersenne exponents in OEIS A000043 through
   p = 82,589,933 (110503, 216091, 1257787, 20996011, 24036583).
"""
from __future__ import annotations

# Standard Library
import math
from pathlib import Path

# First Party
from ouropen_emit import Emitter

HERE = Path(__file__).resolve().parent

OEIS_A000043_PUBLISHED_51: tuple[int, ...] = (
    2, 3, 5, 7, 13, 17, 19, 31, 61, 89, 107, 127, 521, 607, 1279, 2203, 2281,
    3217, 4253, 4423, 9689, 9941, 11213, 19937, 21701, 23209, 44497, 86243,
    110503, 132049, 216091, 756839, 859433, 1257787, 1398269, 2976221,
    3021377, 6972593, 13466917, 20996011, 24036583, 25964951, 30402457,
    32582657, 37156667, 42643801, 43112609, 57885161, 74207281, 77232917,
    82589933,
)


def is_square(n: int) -> bool:
    r = math.isqrt(n)
    return r * r == n


def is_edge(a: int, b: int) -> bool:
    return a != b and is_square(a * b + 1)


def build_graph(n: int) -> dict[int, set[int]]:
    adj: dict[int, set[int]] = {v: set() for v in range(1, n + 1)}
    for a in range(1, n + 1):
        for b in range(a + 1, n + 1):
            if is_square(a * b + 1):
                adj[a].add(b)
                adj[b].add(a)
    return adj


def verify_modular_and_cuts() -> dict[str, int]:
    out: dict[str, int] = {}
    for p in (2, 3, 7):
        u = 1 << p
        x = 4 * u
        n = x + 1
        s_v = u + 1
        q1 = u - 1
        q2 = u + 3
        adj = build_graph(n)
        edge_count = sum(len(nbrs) for nbrs in adj.values()) // 2
        out[f'd{n}_edges'] = edge_count

        for a, nbrs in adj.items():
            for b in nbrs:
                if a % 4 == 2:
                    assert b % 4 == 0
                if a % 2 == 1 and b % 2 == 0:
                    assert b % 8 == 0
                if a % 2 == 1 and b % 2 == 1:
                    assert {a % 4, b % 4} == {1, 3}

        assert adj[x] == {q1, s_v, x - 2}
        assert {b for b in adj[q1] if b % 2 == 1} == {q1 - 2, q1 + 2}
        assert {b for b in adj[q2] if b % 2 == 1} == {q2 - 2, q2 + 2}

        t_set = {v for v in range(1, x + 1) if v % 4 == 2}
        a_set = {v for v in range(1, n + 1) if v % 4 == 1}
        z_set = {v for v in range(1, x + 1) if v % 4 == 0}
        b_set = {v for v in range(1, x + 1) if v % 4 == 3}
        l_set = t_set | (a_set - {s_v})
        h_set = {0} | (z_set - {x}) | (b_set - {q1, q2})
        assert len(l_set) == 2 * u
        assert len(h_set) == 2 * u - 2

        crossing = {
            (a, b)
            for a in l_set
            for b in adj[a]
            if b not in h_set
        }
        assert crossing == {(x - 2, x), (q1 - 2, q1), (q2 + 2, q2)}
        assert 2 * (len(l_set) - len(h_set)) == 4
        if n == 513:
            out['d513_L_size'] = len(l_set)
            out['d513_H_size'] = len(h_set)
    return out


def verify_small_paths() -> dict[str, int]:
    path9 = [2, 4, 6, 8, 1, 3, 5, 7, 9]
    assert sorted(path9) == list(range(1, 10))
    for i in range(len(path9) - 1):
        assert is_edge(path9[i], path9[i + 1])
    assert is_edge(8, 3)
    path9_edges = {
        (min(path9[i], path9[i + 1]), max(path9[i], path9[i + 1]))
        for i in range(len(path9) - 1)
    }
    assert (3, 8) not in path9_edges

    # Batta-Hajdu-Pongracz explicit family N = 16k^2 (k = 1, 2, 3)
    for k in (1, 2, 3):
        n = 16 * k * k
        p_bhp = (
            list(range(4 * k * k - 1, 0, -2))
            + list(range(n - 1, 4 * k * k, -2))
            + list(range(n, 0, -2))
        )
        assert sorted(p_bhp) == list(range(1, n + 1))
        for i in range(n - 1):
            assert is_edge(p_bhp[i], p_bhp[i + 1])

    # Math.SE 5090086 positive family N = m^2 - 1 (and extension N = m^2) for odd m
    for m in (3, 5, 7, 9):
        n_even = m * m - 1
        p_mse = list(range(2, n_even + 1, 2)) + list(range(1, n_even, 2))
        assert sorted(p_mse) == list(range(1, n_even + 1))
        for i in range(n_even - 1):
            assert is_edge(p_mse[i], p_mse[i + 1])
        p_sq = p_mse + [m * m]
        assert sorted(p_sq) == list(range(1, m * m + 1))
        assert is_edge(p_sq[-2], p_sq[-1])

    adj17 = build_graph(17)
    order = sorted(adj17.keys(), key=lambda v: len(adj17[v]))
    neighbors = {v: sorted(adj17[v], key=lambda w: len(adj17[w])) for v in order}
    visited = 0
    nodes = 0

    def dfs(u: int, depth: int) -> bool:
        nonlocal visited, nodes
        nodes += 1
        if depth == 17:
            return True
        for w in neighbors[u]:
            bit = 1 << w
            if not (visited & bit):
                visited |= bit
                if dfs(w, depth + 1):
                    return True
                visited ^= bit
        return False

    found17 = False
    for start in order:
        visited = 1 << start
        if dfs(start, 1):
            found17 = True
            break
    assert not found17

    return {
        'd17_dfs_states': nodes,
    }


def is_prime_small(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def has_small_mersenne_factor(p: int, max_k: int = 80) -> bool:
    """Fast exact trial-factor screen for 2^p - 1 using factors q = 2kp + 1."""
    if p <= 13:
        return False
    for k in range(1, max_k + 1):
        q = 2 * k * p + 1
        if (q & 7) in (1, 7) and pow(2, p, q) == 1:
            return True
    return False


def lucas_lehmer(p: int) -> bool:
    """Deterministic bit-shift Lucas-Lehmer test for primality of 2^p - 1."""
    if p == 2:
        return True
    m = (1 << p) - 1
    s = 4
    for _ in range(p - 2):
        sq = s * s - 2
        s = (sq & m) + (sq >> p)
        if s >= m:
            s -= m
    return s == 0


def smallest_prime_divisor_2p_plus_3(p: int, max_q: int = 1000) -> int:
    """Find the smallest odd prime divisor q <= max_q of 2^p + 3."""
    for q in range(3, max_q + 1, 2):
        if is_prime_small(q) and (pow(2, p, q) + 3) % q == 0:
            return q
    raise ValueError(f'No prime divisor <= {max_q} found for 2^{p} + 3')


def verify_prime_pair_census(limit: int = 5000) -> dict[str, int]:
    # Verify periodic congruence obstructions behind divisors 11 and 29
    assert pow(2, 10, 11) == 1 and (pow(2, 3, 11) + 3) % 11 == 0
    assert pow(2, 28, 29) == 1 and (pow(2, 19, 29) + 3) % 29 == 0

    primes_le_limit = [p for p in range(2, limit + 1) if is_prime_small(p)]
    mod12_7_primes = [p for p in primes_le_limit if p > 3 and p % 12 == 7]
    candidates = [2, 3] + mod12_7_primes

    mersenne_survivors: list[int] = []
    qualifying: list[int] = []
    factors_le_5000: dict[int, int] = {}
    for p in candidates:
        if has_small_mersenne_factor(p):
            continue
        if not lucas_lehmer(p):
            continue
        mersenne_survivors.append(p)
        if p in (2, 3, 7):
            assert is_prime_small((1 << p) + 3)
            qualifying.append(p)
        else:
            q = smallest_prime_divisor_2p_plus_3(p)
            assert q < (1 << p) + 3
            factors_le_5000[p] = q

    assert qualifying == [2, 3, 7]
    assert mersenne_survivors == [2, 3, 7, 19, 31, 127, 607, 1279, 2203, 4423]

    # Verify all 51 published OEIS A000043 terms through 82,589,933
    assert len(OEIS_A000043_PUBLISHED_51) == 51
    oeis_mod12 = [
        p for p in OEIS_A000043_PUBLISHED_51
        if p <= 3 or p % 12 == 7
    ]
    oeis_gt_5000 = [p for p in oeis_mod12 if p > limit]
    assert oeis_gt_5000 == [110503, 216091, 1257787, 20996011, 24036583]
    factors_gt_5000: dict[int, int] = {}
    for p in oeis_gt_5000:
        assert p % 12 == 7
        factors_gt_5000[p] = smallest_prime_divisor_2p_plus_3(p)

    out = {
        'census_limit': limit,
        'primes_le_5000': len(primes_le_limit),
        'mod12_7_primes_le_5000': len(mod12_7_primes),
        'mersenne_survivors_le_5000': len(mersenne_survivors),
        'oeis_mersenne_total': len(OEIS_A000043_PUBLISHED_51),
        'oeis_mersenne_mod12_survivors': len(oeis_mod12),
    }
    for p, q in {**factors_le_5000, **factors_gt_5000}.items():
        out[f'factor_p{p}'] = q
    return out


def main() -> int:
    em = Emitter(HERE / 'numbers.json')

    r1 = verify_modular_and_cuts()
    r2 = verify_small_paths()
    r3 = verify_prime_pair_census()

    for key, val in {**r1, **r2, **r3}.items():
        em.emit(key, val)

    em.save()
    print('ALL CHECKS PASSED')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
