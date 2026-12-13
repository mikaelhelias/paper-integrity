# SPDX-License-Identifier: AGPL-3.0-or-later
"""Detect unreported pseudo-random number generator (PRNG) outputs presented as data.

Screens numeric series extracted from:
- PDF vector graphics (line plots, individual & batched scatter plots, bar charts via `doc.series`)
- Embedded `.pdf` and `.svg` vector figures in LaTeX / arXiv source archives (`doc.series`)
- Spreadsheets and delimited Source Data files (`.xlsx`, `.csv`, `.tsv` via `doc.series`)
- Manuscript tables across PDF, DOCX, JATS XML, and LaTeX (`doc.blocks` and `doc.series`)

Matches sequences affine-invariantly (`obs ≈ a * prng + b`), plus linear-detrended residuals
(`y = m*x + b + sigma*prng`), log-transformed (`lognormal`), first-differences (`cumsum`), and
sorted sequences against a precomputed bank of deterministic PRNG streams:
- NumPy legacy MT19937: `RandomState(seed).randn()`, `.rand()` (bit-exact to MATLAB `rng(seed); rand()`,
  with seed `5489` matching MATLAB `rng('default')` / `rng(0)`), and `.exponential()`
- NumPy modern PCG64: `default_rng(seed).standard_normal()`, `.random()`, and `.exponential()`
- Python stdlib MT19937: `random.Random(seed).random()` and `.gauss()`
- R default MT19937: `set.seed(seed); runif()` and `rnorm()` (Inversion, full seed bank)
- MATLAB default MT19937: `rng(seed); randn()` (bit-exact 256-layer Ziggurat, with `5489` matching
  `rng('default')` / `rng(0)`) and `norminv(rand())` (Inversion)
- PyTorch CPU MT19937: `torch.manual_seed(seed); torch.rand()` and `torch.randn()` (`normal_fill_16`)
"""
from __future__ import annotations

import functools
import math
import random
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..model import Block, DataSeries, Document, Finding, Location, Strength
from ..ruleset import PhraseList, Rules
from ..textutil import normalize

NAME = "prng-data"
CATEGORY = "prng_generated_data"
BANK_LEN = 256
MAX_FINDINGS = 15
PLOT_PREVIEW_POINTS = 48

_EXTRA_SEEDS: tuple[int, ...] = (
    1023, 1024, 1111, 1234, 1337, 2048, 2222, 2718, 3141, 3333, 3407, 4096,
    4242, 4444, 5489, 5555, 6666, 7777, 8192, 8888, 9876, 9999, 10000, 11111,
    12345, 13579, 16384, 22222, 24680, 27182, 31415, 32768, 33333, 42069, 44444,
    54321, 55555, 65535, 65536, 66666, 77777, 88888, 99999, 100000, 123456,
    271828, 314159, 424242, 999999, 1000000, 1234567, 8675309, 12345678, 123456789,
    *range(1970, 2031),
)

# Full seed set (0..1000 + popular tutorial, ML, power-of-2, and year seeds; ~1,115 seeds)
SEEDS: tuple[int, ...] = tuple(sorted(set(range(0, 1001)) | set(_EXTRA_SEEDS)))

# R/MATLAB inversion seeds now use the full vectorized seed bank (kept as alias for compatibility)
R_SEEDS: tuple[int, ...] = SEEDS

# Top seeds scanned across EVERY sliding offset (0 .. BANK_LEN - n)
TOP_SEEDS: frozenset[int] = frozenset(
    {0, 1, 2, 3, 7, 10, 42, 99, 100, 123, 1234, 1337, 2020, 2021, 2022, 2023, 2024, 2025, 2026, 3407, 5489, 12345}
)

_NUM_TOKEN = re.compile(r"(?<![A-Za-z0-9_.])[-+]?(?:\d+\.\d+|\d+(?:\.\d+)?[eE][+-]?\d+)(?![A-Za-z0-9_.])")
_SIMULATION_CONTEXT = re.compile(
    r"\b(?:"
    r"simulat(?:ed|ion|ions|ing)|"
    r"synthetic\s+(?:data|dataset|samples?|example|benchmark|experiments?|signals?|noise|series)|"
    r"mock\s+(?:data|dataset)|"
    r"toy\s+(?:data|dataset|example|model|problem)|"
    r"monte\s+carlo|"
    r"pseudo[\-\s]?random|random\s+number\s+generator|prng|"
    r"np\.random|numpy\.random|default_rng|set\.seed|random\.seed|"
    r"illustrative\s+(?:example|figure|plot|diagram|data)|"
    r"artificially\s+generated|randomly\s+generated|generated\s+(?:randomly|from\s+a\s+(?:normal|gaussian|uniform))"
    r")\b",
    re.I,
)

_NORMAL_DIST = statistics.NormalDist()


# --- Exact R MT19937 + Inversion (src/main/RNG.c + src/nmath/snorm.c) -----------------------

def _r_mt19937_runif(seed: int, count: int) -> list[float]:
    """Bit-exact R `set.seed(seed); runif(count)` using R's Mersenne-Twister initialization."""
    s = seed & 0xFFFFFFFF
    # R's RNG_Init runs 50 LCG scramble steps, plus 1 step for i_seed[0] (overwritten by FixupSeeds with 624).
    for _ in range(51):
        s = (69069 * s + 1) & 0xFFFFFFFF
    mt = [0] * 624
    for i in range(624):
        s = (69069 * s + 1) & 0xFFFFFFFF
        mt[i] = s

    out: list[float] = []
    mti = 624
    scale = 2.3283064365386963e-10  # 2**-32
    eps = 0.5 * scale
    hi_clamp = 1.0 - eps
    for _ in range(count):
        if mti >= 624:
            for kk in range(227):  # 624 - 397
                y = (mt[kk] & 0x80000000) | (mt[kk + 1] & 0x7FFFFFFF)
                mt[kk] = mt[kk + 397] ^ (y >> 1) ^ (0x9908B0DF if (y & 1) else 0)
            for kk in range(227, 623):
                y = (mt[kk] & 0x80000000) | (mt[kk + 1] & 0x7FFFFFFF)
                mt[kk] = mt[kk - 227] ^ (y >> 1) ^ (0x9908B0DF if (y & 1) else 0)
            y = (mt[623] & 0x80000000) | (mt[0] & 0x7FFFFFFF)
            mt[623] = mt[396] ^ (y >> 1) ^ (0x9908B0DF if (y & 1) else 0)
            mti = 0
        y = mt[mti]
        mti += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        v = y * scale
        if v <= 0.0:
            v = eps
        elif v >= 1.0:
            v = hi_clamp
        out.append(v)
    return out


def _r_mt19937_rnorm_from_unif(unif_2n: list[float], count: int) -> list[float]:
    """Bit-exact R `rnorm(count)` (Inversion method) consuming two `unif_rand()` values per draw."""
    big = 33554432.0  # 2**25
    inv_cdf = _NORMAL_DIST.inv_cdf
    out: list[float] = []
    for i in range(count):
        u1 = unif_2n[2 * i]
        u2 = unif_2n[2 * i + 1]
        p = (int(big * u1) + u2) / big
        if p <= 1e-16:
            p = 1e-16
        elif p >= 1.0 - 1e-16:
            p = 1.0 - 1e-16
        out.append(inv_cdf(p))
    return out


def _norm_ppf_vec(p: np.ndarray) -> np.ndarray:
    """Vectorized inverse standard normal CDF (rational approximation, |err| < 1e-8)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-16, 1.0 - 1e-16)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    out = np.empty_like(p)

    lo = p < p_low
    if np.any(lo):
        q = np.sqrt(-2.0 * np.log(p[lo]))
        out[lo] = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )

    hi = p > p_high
    if np.any(hi):
        q = np.sqrt(-2.0 * np.log(1.0 - p[hi]))
        out[hi] = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )

    mid = ~(lo | hi)
    if np.any(mid):
        q = p[mid] - 0.5
        r = q * q
        out[mid] = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    return out


def _r_mt19937_batch(seeds: tuple[int, ...], count: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized bit-exact R `set.seed(seed); runif(count)` & `rnorm(count)` across all seeds."""
    k = len(seeds)
    needed = count * 2
    s = np.asarray(seeds, dtype=np.uint64) & np.uint64(0xFFFFFFFF)
    for _ in range(51):
        s = (np.uint64(69069) * s + np.uint64(1)) & np.uint64(0xFFFFFFFF)
    mt = np.empty((k, 624), dtype=np.uint32)
    for i in range(624):
        s = (np.uint64(69069) * s + np.uint64(1)) & np.uint64(0xFFFFFFFF)
        mt[:, i] = s.astype(np.uint32)

    chunks: list[np.ndarray] = []
    emitted = 0
    while emitted < needed:
        for kk in range(227):
            y = (mt[:, kk] & np.uint32(0x80000000)) | (mt[:, kk + 1] & np.uint32(0x7FFFFFFF))
            mt[:, kk] = mt[:, kk + 397] ^ (y >> np.uint32(1)) ^ np.where(
                y & np.uint32(1), np.uint32(0x9908B0DF), np.uint32(0)
            )
        for kk in range(227, 623):
            y = (mt[:, kk] & np.uint32(0x80000000)) | (mt[:, kk + 1] & np.uint32(0x7FFFFFFF))
            mt[:, kk] = mt[:, kk - 227] ^ (y >> np.uint32(1)) ^ np.where(
                y & np.uint32(1), np.uint32(0x9908B0DF), np.uint32(0)
            )
        y = (mt[:, 623] & np.uint32(0x80000000)) | (mt[:, 0] & np.uint32(0x7FFFFFFF))
        mt[:, 623] = mt[:, 396] ^ (y >> np.uint32(1)) ^ np.where(
            y & np.uint32(1), np.uint32(0x9908B0DF), np.uint32(0)
        )
        take = min(624, needed - emitted)
        t = mt[:, :take].copy()
        t ^= t >> np.uint32(11)
        t ^= (t << np.uint32(7)) & np.uint32(0x9D2C5680)
        t ^= (t << np.uint32(15)) & np.uint32(0xEFC60000)
        t ^= t >> np.uint32(18)
        chunks.append(t)
        emitted += take

    raw = np.hstack(chunks) if len(chunks) > 1 else chunks[0]
    scale = 2.3283064365386963e-10  # 2**-32
    eps = 0.5 * scale
    u2 = np.clip(raw.astype(np.float64) * scale, eps, 1.0 - eps)
    runif_mat = u2[:, :count]

    big = 33554432.0  # 2**25
    p = (np.floor(big * u2[:, 0::2]) + u2[:, 1::2]) / big
    rnorm_mat = _norm_ppf_vec(p)
    return runif_mat, rnorm_mat


# --- Exact MATLAB default MT19937 Ziggurat randn (256 layers, R = 3.6541528853610088) ------

_MATLAB_ZIG_R = 3.6541528853610088
_MATLAB_ZIG_V = _MATLAB_ZIG_R * math.exp(-0.5 * _MATLAB_ZIG_R * _MATLAB_ZIG_R) + math.sqrt(
    math.pi / 2.0
) * math.erfc(_MATLAB_ZIG_R / math.sqrt(2.0))


def _build_matlab_ziggurat_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.zeros(256, dtype=np.float64)
    f = np.zeros(256, dtype=np.float64)
    tail_f = math.exp(-0.5 * _MATLAB_ZIG_R * _MATLAB_ZIG_R)
    x[0] = _MATLAB_ZIG_V / tail_f
    f[0] = tail_f
    x[255] = _MATLAB_ZIG_R
    f[255] = tail_f
    dn = _MATLAB_ZIG_R
    for i in range(254, 0, -1):
        dn = math.sqrt(-2.0 * math.log(_MATLAB_ZIG_V / dn + math.exp(-0.5 * dn * dn)))
        x[i] = dn
        f[i] = math.exp(-0.5 * dn * dn)
    inner = np.zeros(256, dtype=np.float64)
    inner[0] = _MATLAB_ZIG_R
    inner[1] = 0.0
    inner[2:] = x[1:255]
    return x, f, inner


_MATLAB_ZIG_X, _MATLAB_ZIG_F, _MATLAB_ZIG_INNER = _build_matlab_ziggurat_tables()


def _matlab_mt19937_randn_from_u32(
    u32: np.ndarray, rs: np.random.RandomState, count: int
) -> np.ndarray:
    """Bit-exact MATLAB `rng(seed); randn(1, count)` (mt19937ar + 256-layer Ziggurat).

    Note: MATLAB `rng(0)` / `rng('default')` seeds MT19937 with `5489`.
    """
    a = u32[0 : 2 * count : 2].astype(np.uint64)
    b = u32[1 : 2 * count : 2].astype(np.uint64)
    raw_idx = (b >> np.uint64(24)).astype(np.int64)
    idx = np.where(raw_idx == 255, 0, raw_idx + 1)
    i53 = ((a >> np.uint64(3)) << np.uint64(24)) | (b & np.uint64(0xFFFFFF))
    u = 2.0 * (i53.astype(np.float64) * (1.0 / float(1 << 53))) - 1.0
    vals = u * _MATLAB_ZIG_X[idx]
    fast_ok = np.abs(vals) < _MATLAB_ZIG_INNER[idx]
    if bool(np.all(fast_ok)):
        return vals

    first_bad = int(np.argmax(~fast_ok))
    out = np.empty(count, dtype=np.float64)
    out[:first_bad] = vals[:first_bad]
    pos = first_bad * 2
    n = first_bad
    buf = u32
    zig_x = _MATLAB_ZIG_X
    zig_f = _MATLAB_ZIG_F
    zig_inner = _MATLAB_ZIG_INNER
    r_tail = _MATLAB_ZIG_R
    inv_2_53 = 1.0 / 9007199254740992.0
    while n < count:
        if pos + 6 >= len(buf):
            buf = np.concatenate([buf[pos:], rs.randint(0, 1 << 32, size=64, dtype=np.uint32)])
            pos = 0
        aa = int(buf[pos])
        bb = int(buf[pos + 1])
        pos += 2
        ridx = bb >> 24
        ii53 = ((aa >> 3) << 24) | (bb & 0xFFFFFF)
        uu = 2.0 * (ii53 * inv_2_53) - 1.0
        if ridx == 255:
            val = uu * float(zig_x[0])
            if abs(val) < r_tail:
                out[n] = val
                n += 1
                continue
            while True:
                if pos + 4 >= len(buf):
                    buf = np.concatenate([buf[pos:], rs.randint(0, 1 << 32, size=64, dtype=np.uint32)])
                    pos = 0
                a1, b1, a2, b2 = int(buf[pos]), int(buf[pos + 1]), int(buf[pos + 2]), int(buf[pos + 3])
                pos += 4
                u1 = ((a1 >> 5) * 67108864.0 + (b1 >> 6)) * inv_2_53
                u2 = ((a2 >> 5) * 67108864.0 + (b2 >> 6)) * inv_2_53
                xx = -math.log(max(u1, 1e-300)) / r_tail
                yy = -math.log(max(u2, 1e-300))
                if yy + yy > xx * xx:
                    out[n] = -(r_tail + xx) if uu < 0.0 else (r_tail + xx)
                    n += 1
                    break
        else:
            ii = ridx + 1
            val = uu * float(zig_x[ii])
            if abs(val) < float(zig_inner[ii]):
                out[n] = val
                n += 1
                continue
            a1, b1 = int(buf[pos]), int(buf[pos + 1])
            pos += 2
            u1 = ((a1 >> 5) * 67108864.0 + (b1 >> 6)) * inv_2_53
            y_hi = 1.0 if ii == 1 else float(zig_f[ii - 1])
            y_lo = float(zig_f[ii])
            if y_lo + u1 * (y_hi - y_lo) < math.exp(-0.5 * val * val):
                out[n] = val
                n += 1
    return out


def _matlab_mt19937_randn(seed: int, count: int) -> np.ndarray:
    """Bit-exact MATLAB `rng(seed); randn(1, count)` (use `seed=5489` for `rng('default')` / `rng(0)`)."""
    rs = np.random.RandomState(seed)
    u32 = rs.randint(0, 1 << 32, size=count * 2 + 32, dtype=np.uint32)
    return _matlab_mt19937_randn_from_u32(u32, rs, count)


def _pytorch_mt19937_rand_from_u32(u32: np.ndarray, count: int) -> np.ndarray:
    """Bit-exact PyTorch CPU `torch.manual_seed(seed); torch.rand(count)` (float32)."""
    return (u32[:count] & np.uint32(0xFFFFFF)).astype(np.float64) * (1.0 / float(1 << 24))


def _pytorch_mt19937_randn_from_u(u_f32: np.ndarray) -> np.ndarray:
    """Bit-exact PyTorch CPU `torch.manual_seed(seed); torch.randn(count)` (`normal_fill_16` blocks)."""
    n_blocks = len(u_f32) // 16
    if n_blocks == 0:
        return np.empty(0, dtype=np.float64)
    blocks = u_f32[: n_blocks * 16].reshape(n_blocks, 16)
    u1 = 1.0 - blocks[:, :8]
    u2 = blocks[:, 8:16]
    radius = np.sqrt(-2.0 * np.log(u1))
    theta = (2.0 * math.pi) * u2
    out = np.empty_like(blocks)
    out[:, :8] = radius * np.cos(theta)
    out[:, 8:16] = radius * np.sin(theta)
    return out.reshape(-1)


# --- Precomputed Reference Bank -------------------------------------------------------------

@dataclass(frozen=True)
class _StreamMeta:
    generator: str
    label: str
    seed: int


class _PrngBank:
    """Matrix of precomputed PRNG sequences with cumulative sums for O(1)-prep Pearson scoring."""

    def __init__(
        self,
        seeds: tuple[int, ...] = SEEDS,
        r_seeds: tuple[int, ...] = R_SEEDS,
        length: int = BANK_LEN,
    ) -> None:
        self.length = length
        rows: list[np.ndarray] = []
        meta: list[_StreamMeta] = []
        inv_2_53 = 1.0 / 9007199254740992.0

        # Vectorized R MT19937 (runif & rnorm Inversion) across all r_seeds (~0.05 s)
        r_runif_mat, r_rnorm_mat = _r_mt19937_batch(r_seeds, length)
        r_idx_by_seed = {s: idx for idx, s in enumerate(r_seeds)}
        mt_u_rows: list[np.ndarray] = []
        mt_u_seeds: list[int] = []

        for seed in seeds:
            # 1. NumPy legacy RandomState (MT19937): randn, exponential, plus shared raw uint32 stream
            rs_n = np.random.RandomState(seed)
            rows.append(rs_n.randn(length).astype(np.float64))
            meta.append(_StreamMeta("numpy_mt19937_randn", f"NumPy RandomState({seed}).randn", seed))

            rs_u = np.random.RandomState(seed)
            u32 = rs_u.randint(0, 1 << 32, size=length * 2 + 32, dtype=np.uint32)
            # Bit-exact RandomState(seed).rand(length) & MATLAB rng(seed); rand(1, length)
            u_mt = ((u32[0 : 2 * length : 2] >> np.uint32(5)).astype(np.float64) * 67108864.0
                    + (u32[1 : 2 * length : 2] >> np.uint32(6)).astype(np.float64)) * inv_2_53
            rows.append(u_mt)
            if seed == 5489:
                u_label = "NumPy RandomState(5489).rand / MATLAB rng('default') rand"
            elif seed > 0:
                u_label = f"NumPy RandomState({seed}).rand / MATLAB rng({seed}) rand"
            else:
                u_label = "NumPy RandomState(0).rand"
            meta.append(_StreamMeta("numpy_mt19937_rand", u_label, seed))
            mt_u_rows.append(u_mt)
            mt_u_seeds.append(seed)

            rs_e = np.random.RandomState(seed)
            rows.append(rs_e.exponential(1.0, length).astype(np.float64))
            meta.append(_StreamMeta("numpy_mt19937_exponential", f"NumPy RandomState({seed}).exponential", seed))

            # 2. MATLAB default MT19937 Ziggurat randn (seed 5489 == rng('default') / rng(0))
            if seed > 0:
                rows.append(_matlab_mt19937_randn_from_u32(u32, rs_u, length))
                m_label = (
                    "MATLAB rng('default') / rng(0) randn"
                    if seed == 5489
                    else f"MATLAB rng({seed}) randn"
                )
                meta.append(_StreamMeta("matlab_mt19937_randn", m_label, seed))

            # 3. PyTorch CPU MT19937 (torch.rand & torch.randn normal_fill_16)
            pt_u = _pytorch_mt19937_rand_from_u32(u32, length)
            rows.append(pt_u)
            meta.append(_StreamMeta("pytorch_mt19937_rand", f"PyTorch torch.manual_seed({seed}); torch.rand", seed))
            if length >= 16 and length % 16 == 0:
                rows.append(_pytorch_mt19937_randn_from_u(pt_u))
                meta.append(
                    _StreamMeta("pytorch_mt19937_randn", f"PyTorch torch.manual_seed({seed}); torch.randn", seed)
                )

            # 4. NumPy modern default_rng (PCG64): standard_normal, random, exponential
            g_n = np.random.default_rng(seed)
            rows.append(g_n.standard_normal(length).astype(np.float64))
            meta.append(_StreamMeta("numpy_pcg64_normal", f"NumPy default_rng({seed}).standard_normal", seed))

            g_u = np.random.default_rng(seed)
            rows.append(g_u.random(length).astype(np.float64))
            meta.append(_StreamMeta("numpy_pcg64_uniform", f"NumPy default_rng({seed}).random", seed))

            g_e = np.random.default_rng(seed)
            rows.append(g_e.exponential(1.0, length).astype(np.float64))
            meta.append(_StreamMeta("numpy_pcg64_exponential", f"NumPy default_rng({seed}).exponential", seed))

            # 5. Python stdlib random.Random (MT19937)
            pr_u = random.Random(seed)
            rows.append(np.array([pr_u.random() for _ in range(length)], dtype=np.float64))
            meta.append(_StreamMeta("python_random_uniform", f"Python random.Random({seed}).random", seed))

            pr_g = random.Random(seed)
            rows.append(np.array([pr_g.gauss(0.0, 1.0) for _ in range(length)], dtype=np.float64))
            meta.append(_StreamMeta("python_random_gauss", f"Python random.Random({seed}).gauss", seed))

            # 6. R default MT19937 (runif & rnorm Inversion)
            r_idx = r_idx_by_seed.get(seed)
            if r_idx is not None:
                rows.append(r_runif_mat[r_idx])
                meta.append(_StreamMeta("r_mt19937_runif", f"R set.seed({seed}); runif", seed))
                rows.append(r_rnorm_mat[r_idx])
                meta.append(_StreamMeta("r_mt19937_rnorm", f"R set.seed({seed}); rnorm", seed))

        # 7. MATLAB / MT19937 Inversion normal: norminv(rand()) vectorized across all seeds
        if mt_u_rows:
            norminv_mat = _norm_ppf_vec(np.vstack(mt_u_rows))
            for i_s, seed in enumerate(mt_u_seeds):
                rows.append(norminv_mat[i_s])
                inv_label = (
                    "MATLAB rng('default') norminv(rand)"
                    if seed == 5489
                    else f"MATLAB/MT19937 seed {seed} norminv(rand)"
                )
                meta.append(_StreamMeta("matlab_mt19937_norminv", inv_label, seed))

        self.values = np.vstack(rows).astype(np.float32)  # shape (K, BANK_LEN), ~15 MB
        self.meta = meta
        v64 = self.values.astype(np.float64)
        self.cs1 = np.cumsum(v64, axis=1)
        self.cs2 = np.cumsum(v64 * v64, axis=1)

        # Subset of top seeds for arbitrary sliding-window offset scanning
        self.top_indices = np.array([i for i, m in enumerate(meta) if m.seed in TOP_SEEDS], dtype=np.int64)
        self.top_values = np.ascontiguousarray(self.values[self.top_indices])
        self.top_cs1 = self.cs1[self.top_indices]
        self.top_cs2 = self.cs2[self.top_indices]

    def best_slice_match(
        self, x: np.ndarray, offset: int
    ) -> tuple[int, float, float, float, float] | None:
        """Return `(row_idx, r, max_std_resid, slope_a, intercept_b)` for best match at `offset`."""
        m = int(x.shape[0])
        if offset < 0 or offset + m > self.length or m < 6:
            return None
        xc = x - float(np.mean(x))
        ss_x = float(np.dot(xc, xc))
        if ss_x <= 1e-18:
            return None

        end = offset + m - 1
        if offset == 0:
            sum_b = self.cs1[:, end]
            sum_b2 = self.cs2[:, end]
        else:
            sum_b = self.cs1[:, end] - self.cs1[:, offset - 1]
            sum_b2 = self.cs2[:, end] - self.cs2[:, offset - 1]
        ss_b = np.maximum(sum_b2 - (sum_b * sum_b) / m, 1e-18)

        xc32 = xc.astype(np.float32)
        dots = (self.values[:, offset : offset + m] @ xc32).astype(np.float64)
        corrs = dots / np.sqrt(ss_b * ss_x)
        abs_corrs = np.abs(corrs)
        best_idx = int(np.argmax(abs_corrs))
        best_r = float(corrs[best_idx])
        if abs(best_r) < 0.9994:
            return None

        ref = self.values[best_idx, offset : offset + m].astype(np.float64)
        ref_c = ref - float(np.mean(ref))
        denom = math.sqrt(float(np.dot(ref_c, ref_c)) * ss_x)
        if denom <= 1e-18:
            return None
        exact_r = float(np.dot(ref_c, xc)) / denom
        if abs(exact_r) < 0.9994:
            return None
        return _verify_affine(best_idx, x, ref, exact_r)

    def best_partial_slice_match(
        self, y: np.ndarray, trend_x: np.ndarray, offset: int
    ) -> tuple[int, float, float, float, float, np.ndarray, np.ndarray] | None:
        """Exact partial correlation `r(y, prng | trend_x)` at `offset`.

        Detects `y = m * trend_x + b + a * prng` even when `prng` has non-zero sample
        correlation with `trend_x`, by projecting both `y` and every bank stream orthogonal
        to `[1, trend_x]` in two BLAS matrix-vector products.
        Returns `(row_idx, r_partial, max_std_resid, slope_a, intercept_b, y_perp, ref_perp)`.
        """
        m = int(y.shape[0])
        if offset < 0 or offset + m > self.length or m < 12 or trend_x.shape[0] != m:
            return None
        tc = trend_x - float(np.mean(trend_x))
        ss_t = float(np.dot(tc, tc))
        yc = y - float(np.mean(y))
        ss_y = float(np.dot(yc, yc))
        if ss_t <= 1e-18 or ss_y <= 1e-18:
            return None
        corr_ty = float(np.dot(tc, yc)) / math.sqrt(ss_t * ss_y)
        if abs(corr_ty) < 0.25 or abs(corr_ty) > 0.9998:
            return None
        t_hat = tc / math.sqrt(ss_t)
        y_perp = yc - float(np.dot(yc, t_hat)) * t_hat
        ss_yp = float(np.dot(y_perp, y_perp))
        if ss_yp <= (0.015 ** 2) * ss_y:
            return None

        end = offset + m - 1
        if offset == 0:
            sum_b = self.cs1[:, end]
            sum_b2 = self.cs2[:, end]
        else:
            sum_b = self.cs1[:, end] - self.cs1[:, offset - 1]
            sum_b2 = self.cs2[:, end] - self.cs2[:, offset - 1]
        ss_b = sum_b2 - (sum_b * sum_b) / m
        blk = self.values[:, offset : offset + m]
        # Since t_hat and y_perp both have zero mean, blk @ v == blk_centered @ v!
        proj_t = (blk @ t_hat.astype(np.float32)).astype(np.float64)
        ss_bp = np.maximum(ss_b - proj_t * proj_t, 1e-18)
        dots = (blk @ y_perp.astype(np.float32)).astype(np.float64)
        corrs = dots / np.sqrt(ss_bp * ss_yp)
        best_idx = int(np.argmax(np.abs(corrs)))
        best_r = float(corrs[best_idx])
        if abs(best_r) < 0.9996:
            return None

        ref = blk[best_idx].astype(np.float64)
        ref_c = ref - float(np.mean(ref))
        ref_perp = ref_c - float(np.dot(ref_c, t_hat)) * t_hat
        denom = math.sqrt(float(np.dot(ref_perp, ref_perp)) * ss_yp)
        if denom <= 1e-18:
            return None
        exact_r = float(np.dot(ref_perp, y_perp)) / denom
        if abs(exact_r) < 0.9996:
            return None
        idx, r, max_res, a, b = _verify_affine(best_idx, y_perp, ref_perp, exact_r)
        return (idx, r, max_res, a, b, y_perp, ref_perp)

    def best_top_sliding_match(
        self, x: np.ndarray
    ) -> tuple[int, int, float, float, float, float] | None:
        """Scan ALL offsets `0 .. BANK_LEN - m` across `TOP_SEEDS` via vectorized sliding-window view."""
        m = int(x.shape[0])
        if m < 8 or m > self.length or self.top_values.shape[0] == 0:
            return None
        xc = x - float(np.mean(x))
        ss_x = float(np.dot(xc, xc))
        if ss_x <= 1e-18:
            return None

        # windows shape: (T, num_offsets, m)
        windows = np.lib.stride_tricks.sliding_window_view(self.top_values, m, axis=1)
        num_off = windows.shape[1]
        end_cs1 = self.top_cs1[:, m - 1 :]
        end_cs2 = self.top_cs2[:, m - 1 :]
        start_cs1 = np.zeros((self.top_cs1.shape[0], num_off), dtype=np.float64)
        start_cs2 = np.zeros((self.top_cs2.shape[0], num_off), dtype=np.float64)
        if num_off > 1:
            start_cs1[:, 1:] = self.top_cs1[:, : num_off - 1]
            start_cs2[:, 1:] = self.top_cs2[:, : num_off - 1]
        sum_b = end_cs1 - start_cs1
        sum_b2 = end_cs2 - start_cs2
        ss_b = np.maximum(sum_b2 - (sum_b * sum_b) / m, 1e-18)

        dots = (windows @ xc.astype(np.float32)).astype(np.float64)  # shape (T, num_offsets)
        corrs = dots / np.sqrt(ss_b * ss_x)
        abs_corrs = np.abs(corrs)
        flat_best = int(np.argmax(abs_corrs))
        t_i, off = divmod(flat_best, num_off)
        best_r = float(corrs[t_i, off])
        if abs(best_r) < 0.9994:
            return None

        global_idx = int(self.top_indices[t_i])
        ref = self.values[global_idx, off : off + m].astype(np.float64)
        ref_c = ref - float(np.mean(ref))
        denom = math.sqrt(float(np.dot(ref_c, ref_c)) * ss_x)
        if denom <= 1e-18:
            return None
        exact_r = float(np.dot(ref_c, xc)) / denom
        if abs(exact_r) < 0.9994:
            return None
        idx, r, resid, a, b = _verify_affine(global_idx, x, ref, exact_r)
        return (idx, int(off), r, resid, a, b)

    def best_sorted_match(self, x_sorted: np.ndarray) -> tuple[int, float, float, float, float] | None:
        """Match a monotonic (sorted) candidate against sorted PRNG prefixes, verifying sorted spacings."""
        m = int(x_sorted.shape[0])
        if m < 15 or m > self.length:
            return None
        xc = x_sorted - float(np.mean(x_sorted))
        ss_x = float(np.dot(xc, xc))
        if ss_x <= 1e-18:
            return None

        dx = np.diff(x_sorted)
        dxc = dx - float(np.mean(dx))
        ss_dx = float(np.dot(dxc, dxc))
        if ss_dx <= 1e-18:
            return None

        sorted_bank = np.sort(self.values[:, :m], axis=1)
        db = np.diff(sorted_bank, axis=1)
        dbc = db - np.mean(db, axis=1, keepdims=True)
        ss_db = np.maximum(np.sum(dbc * dbc, axis=1), 1e-18)
        gap_corrs = (dbc @ dxc) / np.sqrt(ss_db * ss_dx)
        best_idx = int(np.argmax(np.abs(gap_corrs)))
        if abs(float(gap_corrs[best_idx])) < 0.995:
            return None

        ref_sorted = sorted_bank[best_idx]
        ref_c = ref_sorted - float(np.mean(ref_sorted))
        denom = math.sqrt(float(np.dot(ref_c, ref_c)) * ss_x)
        if denom <= 1e-18:
            return None
        r = float(np.dot(ref_c, xc)) / denom
        if abs(r) < 0.99985:
            return None
        return _verify_affine(best_idx, x_sorted, ref_sorted, r)


def _verify_affine(idx: int, x: np.ndarray, ref: np.ndarray, r: float) -> tuple[int, float, float, float, float]:
    """Compute exact OLS affine fit `x ≈ a * ref + b` and max standardized residual."""
    mx, mr = float(np.mean(x)), float(np.mean(ref))
    sx = float(np.std(x))
    sr = float(np.std(ref))
    if sx <= 1e-18 or sr <= 1e-18:
        return (idx, r, 1.0, 0.0, mx)
    sign = 1.0 if r >= 0.0 else -1.0
    zx = (x - mx) / sx
    zr = (ref - mr) / sr
    max_resid = float(np.max(np.abs(zx - sign * zr)))
    a = r * (sx / sr)
    b = mx - a * mr
    return (idx, r, max_resid, a, b)


@functools.lru_cache(maxsize=1)
def _get_bank() -> _PrngBank:
    return _PrngBank()


# --- Table numeric extraction from Document.blocks ------------------------------------------

def _is_trivial_progression(vals: list[float]) -> bool:
    """True for arithmetic/geometric progressions, constant arrays, or simple integer counts."""
    if len(vals) < 4:
        return True
    if len({round(v, 6) for v in vals}) < max(4, min(6, len(vals) // 2)):
        return True
    if all(abs(v - round(v)) < 1e-9 for v in vals):
        diffs = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
        if all(abs(d - diffs[0]) < 1e-6 for d in diffs):
            return True
    svals = sorted({round(v, 8) for v in vals})
    if len(svals) >= 4:
        diffs = [svals[i + 1] - svals[i] for i in range(len(svals) - 1)]
        if diffs[0] > 0 and all(abs(d - diffs[0]) <= 1e-5 * max(1.0, abs(diffs[0])) for d in diffs):
            return True
    return False


def _extract_block_series(blocks: list[Block]) -> list[DataSeries]:
    """Extract numeric rows and aligned numeric columns from manuscript text/table blocks."""
    out: list[DataSeries] = []
    parsed_rows: list[tuple[Block, list[float]]] = []
    for b in blocks:
        if b.section == "references":
            continue
        toks = _NUM_TOKEN.findall(b.text)
        vals: list[float] = []
        for t in toks:
            try:
                v = float(t)
            except ValueError:
                continue
            if math.isfinite(v):
                vals.append(v)
        if len(vals) >= 8 and not _is_trivial_progression(vals):
            out.append(
                DataSeries(
                    values=vals[:BANK_LEN],
                    kind="table_row",
                    page=b.page,
                    bbox=b.bbox,
                    source=b.source or (f"page {b.page} numeric row" if b.page else "numeric row"),
                )
            )
        if 1 <= len(vals) <= 24:
            parsed_rows.append((b, vals))

    i = 0
    while i < len(parsed_rows):
        b0, r0 = parsed_rows[i]
        ncols = len(r0)
        tbl_prefix = (b0.source or "").split(",", 1)[0] if (b0.source and b0.source.startswith("table ")) else None
        j = i + 1
        while j < len(parsed_rows):
            bj, rj = parsed_rows[j]
            if len(rj) != ncols:
                break
            if tbl_prefix is not None:
                if not (bj.source and bj.source.startswith(tbl_prefix)):
                    break
            elif b0.page is not None and bj.page is not None and abs(bj.page - b0.page) > 1:
                break
            j += 1
        run_len = j - i
        if run_len >= 8:
            run = parsed_rows[i:j]
            for c in range(ncols):
                col_vals = [row[c] for _, row in run[:BANK_LEN]]
                if _is_trivial_progression(col_vals):
                    continue
                src_base = tbl_prefix or (f"page {b0.page} table" if b0.page else "table")
                out.append(
                    DataSeries(
                        values=col_vals,
                        kind="table_col",
                        page=b0.page,
                        bbox=b0.bbox,
                        source=f"{src_base} col {c + 1} ({len(col_vals)} rows)",
                    )
                )
        i = max(i + 1, j)
    return out


# --- Candidate Matching ---------------------------------------------------------------------

@dataclass
class _Match:
    series: DataSeries
    generator: str
    label: str
    seed: int
    offset: int
    mode: str  # "direct" | "diff" | "detrended" | "log" | "sorted"
    n: int
    r: float
    max_std_resid: float
    slope: float
    intercept: float
    sample_obs: list[float]
    sample_ref: list[float]
    plot_obs: list[float]
    plot_fitted: list[float]
    paired_corroborated: bool = False


def _passes_gate(n: int, abs_r: float, max_resid: float, kind: str, mode: str) -> bool:
    if mode == "sorted":
        return n >= 15 and abs_r >= 0.99985 and max_resid <= 0.025
    if mode == "detrended":
        return n >= 12 and abs_r >= 0.9997 and max_resid <= 0.04
    is_exact_source = kind in ("spreadsheet_col", "spreadsheet_row", "table_row", "table_col")
    if n >= 12:
        return abs_r >= 0.9995 and max_resid <= 0.06
    if n >= 10:
        return abs_r >= 0.9998 and max_resid <= 0.04
    if n >= 8 and is_exact_source:
        return abs_r >= 0.9999 and max_resid <= 0.025
    return False


def _match_series(series: DataSeries, bank: _PrngBank) -> _Match | None:
    vals = series.values
    if len(vals) < 8:
        return None
    x = np.asarray(vals[:BANK_LEN], dtype=np.float64)
    if not np.all(np.isfinite(x)):
        return None
    n = int(x.shape[0])
    if _is_trivial_progression(vals[:n]):
        return None

    best: _Match | None = None

    def _consider(res: tuple[int, float, float, float, float] | None, off: int, mode: str, arr: np.ndarray) -> None:
        nonlocal best
        if res is None:
            return
        idx, r, max_resid, slope, intercept = res
        m_len = int(arr.shape[0])
        if not _passes_gate(m_len, abs(r), max_resid, series.kind, mode):
            return
        meta = bank.meta[idx]
        if mode == "sorted":
            ref_slice = np.sort(bank.values[idx, :m_len].astype(np.float64))
        else:
            ref_slice = bank.values[idx, off : off + m_len].astype(np.float64)
        fitted = slope * ref_slice + intercept
        k_prev = min(m_len, PLOT_PREVIEW_POINTS)
        cand = _Match(
            series=series,
            generator=meta.generator,
            label=meta.label,
            seed=meta.seed,
            offset=off,
            mode=mode,
            n=m_len,
            r=r,
            max_std_resid=max_resid,
            slope=slope,
            intercept=intercept,
            sample_obs=[round(float(v), 5) for v in arr[:6]],
            sample_ref=[round(float(v), 5) for v in ref_slice[:6]],
            plot_obs=[round(float(v), 5) for v in arr[:k_prev]],
            plot_fitted=[round(float(v), 5) for v in fitted[:k_prev]],
        )
        if best is None or (
            (cand.mode == "direct" and cand.offset == 0, round(abs(cand.r), 6), -cand.max_std_resid)
            > (best.mode == "direct" and best.offset == 0, round(abs(best.r), 6), -best.max_std_resid)
        ):
            best = cand

    # 1. Direct affine matches: full bank at offset=0 and offset=n (plus paired length), then
    #    full sliding-window scan across ALL offsets (0..BANK_LEN-n) on TOP_SEEDS!
    #    (5-10x faster than looping 28 offsets over all 9,400 rows, while catching arbitrary offsets on top seeds.)
    full_offsets = {0}
    if n <= bank.length - n:
        full_offsets.add(n)
    if series.paired is not None and 0 < len(series.paired) <= bank.length - n:
        full_offsets.add(len(series.paired))
    for off in sorted(full_offsets):
        res = bank.best_slice_match(x, off)
        _consider(res, off, "direct", x)
        if best is not None and off == 0 and abs(best.r) >= 0.99995:
            break

    if best is None:
        sl = bank.best_top_sliding_match(x)
        if sl is not None:
            idx, off, r, resid, a, b = sl
            _consider((idx, r, resid, a, b), off, "direct", x)

    # 2. First differences (catches random walks like np.cumsum(randn(n)), where diff starts at offset 1)
    if best is None and n >= 11:
        dx = np.diff(x)
        for off in (0, 1):
            if off + len(dx) <= bank.length:
                res = bank.best_slice_match(dx, off)
                _consider(res, off, "diff", dx)
                if best is not None:
                    break

    # 3. Linear detrending via exact partial correlation (catches `y = m*x + b + sigma*prng`)
    if best is None and n >= 12:
        trend_axes: list[np.ndarray] = []
        if series.paired is not None and len(series.paired) >= n:
            px = np.asarray(series.paired[:n], dtype=np.float64)
            if np.all(np.isfinite(px)):
                trend_axes.append(px)
        else:
            trend_axes.append(np.arange(n, dtype=np.float64))
        for axis in trend_axes:
            for off in (0, n):
                if off + n > bank.length:
                    continue
                pres = bank.best_partial_slice_match(x, axis, off)
                if pres is None:
                    continue
                idx_p, r_p, mres_p, a_p, b_p, y_perp, ref_perp = pres
                if not _passes_gate(n, abs(r_p), mres_p, series.kind, "detrended"):
                    continue
                meta_p = bank.meta[idx_p]
                fitted_p = a_p * ref_perp + b_p
                k_prev = min(n, PLOT_PREVIEW_POINTS)
                best = _Match(
                    series=series,
                    generator=meta_p.generator,
                    label=meta_p.label,
                    seed=meta_p.seed,
                    offset=off,
                    mode="detrended",
                    n=n,
                    r=r_p,
                    max_std_resid=mres_p,
                    slope=a_p,
                    intercept=b_p,
                    sample_obs=[round(float(v), 5) for v in y_perp[:6]],
                    sample_ref=[round(float(v), 5) for v in bank.values[idx_p, off : off + 6]],
                    plot_obs=[round(float(v), 5) for v in y_perp[:k_prev]],
                    plot_fitted=[round(float(v), 5) for v in fitted_p[:k_prev]],
                )
                break
            if best is not None:
                break

    # 4. Log-transformed matching (catches lognormal data in tables, spreadsheets, and bar heights)
    if (
        best is None
        and n >= 10
        and series.kind in ("spreadsheet_col", "spreadsheet_row", "table_row", "table_col", "vector_bar")
        and bool(np.all(x > 0.0))
        and float(np.max(x) / np.min(x)) > 1.5
    ):
        lx = np.log(x)
        for off in (0, n):
            if off + n <= bank.length:
                _consider(bank.best_slice_match(lx, off), off, "log", lx)
                if best is not None:
                    break

    # 5. Sorted sequences (only when input is already monotonic)
    if best is None and n >= 15:
        diffs = np.diff(x)
        if bool(np.all(diffs >= -1e-9)):
            _consider(bank.best_sorted_match(x), 0, "sorted", x)
        elif bool(np.all(diffs <= 1e-9)):
            xr = x[::-1]
            _consider(bank.best_sorted_match(xr), 0, "sorted", xr)

    return best


# --- Context / Simulation-Disclosure Checking -----------------------------------------------

def _local_simulation_context(doc: Document, series: DataSeries) -> str | None:
    """Return matched simulation/synthetic disclosure phrase in local page/sheet context, if any."""
    if series.source:
        m = _SIMULATION_CONTEXT.search(series.source)
        if m:
            return m.group(0)
    for b in doc.blocks:
        if b.section == "references":
            continue
        if series.page is not None and b.page != series.page:
            continue
        if doc.format == "spreadsheet" and series.source and b.source:
            sheet = series.source.split("!", 1)[0]
            if not b.source.startswith(sheet):
                continue
        m = _SIMULATION_CONTEXT.search(normalize(b.text))
        if m:
            return m.group(0)
    return None


def _doc_simulation_context(doc: Document) -> str | None:
    """Return matched simulation/synthetic phrase in title/abstract/body text, if any."""
    for text in filter(None, [doc.title, doc.abstract]):
        m = _SIMULATION_CONTEXT.search(normalize(text))
        if m:
            return m.group(0)
    for b in doc.blocks:
        if b.section == "references":
            continue
        m = _SIMULATION_CONTEXT.search(normalize(b.text))
        if m:
            return m.group(0)
    return None


def _kind_label(kind: str) -> str:
    return {
        "vector_line": "PDF vector line plot",
        "vector_line_x": "PDF vector line plot (X axis)",
        "vector_scatter_y": "PDF vector scatter plot (Y axis)",
        "vector_scatter_x": "PDF vector scatter plot (X axis)",
        "vector_bar": "PDF vector bar chart",
        "spreadsheet_col": "Source-data spreadsheet column",
        "spreadsheet_row": "Source-data spreadsheet row",
        "table_row": "Manuscript table row",
        "table_col": "Manuscript table column",
    }.get(kind, kind)


def _resolve_figure_label(doc: Document, series: DataSeries) -> str | None:
    """Look up the nearest PDF figure caption label (e.g. 'Figure 3') for a vector plot."""
    if doc.format != "pdf" or series.page is None or series.bbox is None:
        return None
    if not doc.path or not Path(doc.path).is_file():
        return None
    try:
        from ..images.captions import figure_label

        return figure_label(doc.path, series.page, series.bbox)
    except Exception:
        return None


def _check_paired_corroboration(match: _Match, bank: _PrngBank) -> bool:
    """Check whether the companion axis of a 2D plot also matches the same (generator, seed)."""
    paired = match.series.paired
    if paired is None or len(paired) < 6:
        return False
    px = np.asarray(paired[:BANK_LEN], dtype=np.float64)
    if not np.all(np.isfinite(px)):
        return False
    m = int(px.shape[0])
    for idx, meta in enumerate(bank.meta):
        if meta.generator != match.generator or meta.seed != match.seed:
            continue
        for off in (0, match.n, match.offset + match.n, max(0, match.offset - m)):
            if off < 0 or off + m > bank.length:
                continue
            ref = bank.values[idx, off : off + m].astype(np.float64)
            rc = ref - float(np.mean(ref))
            pc = px - float(np.mean(px))
            denom = math.sqrt(float(np.dot(rc, rc)) * float(np.dot(pc, pc)))
            if denom <= 1e-18:
                continue
            r = float(np.dot(rc, pc)) / denom
            if abs(r) >= 0.9995:
                _, _, resid, _, _ = _verify_affine(idx, px, ref, r)
                if resid <= 0.06:
                    return True
    return False


# --- Public Detector Entrypoint -------------------------------------------------------------

def detect(doc: Document, rules: Rules) -> list[Finding]:
    """Screen a parsed `Document` for data series matching known deterministic PRNG outputs."""
    candidates: list[DataSeries] = list(doc.series)
    if doc.blocks and doc.format != "spreadsheet":
        candidates.extend(_extract_block_series(doc.blocks))
    if not candidates:
        return []

    bank = _get_bank()
    raw_matches: list[_Match] = []
    for series in candidates:
        m = _match_series(series, bank)
        if m is None:
            continue
        if series.jitter_likely:
            if not _check_paired_corroboration(m, bank):
                continue
            m.paired_corroborated = True
        elif series.paired is not None:
            m.paired_corroborated = _check_paired_corroboration(m, bank)
        raw_matches.append(m)

    if not raw_matches:
        return []

    deduped: dict[tuple[Any, ...], _Match] = {}
    for m in raw_matches:
        key = (m.series.page, m.generator, m.seed, m.offset, m.mode)
        prev = deduped.get(key)
        if prev is None or (m.n, abs(m.r), -m.max_std_resid) > (prev.n, abs(prev.r), -prev.max_std_resid):
            deduped[key] = m

    matches = sorted(
        deduped.values(),
        key=lambda m: (-int(m.paired_corroborated), -m.n, -abs(m.r), m.max_std_resid),
    )

    doc_sim = _doc_simulation_context(doc)
    undisclosed_count = 0
    local_sims: list[str | None] = []
    for m in matches:
        ls = _local_simulation_context(doc, m.series)
        local_sims.append(ls)
        if ls is None:
            undisclosed_count += 1

    findings: list[Finding] = []
    for m, local_sim in zip(matches[:MAX_FINDINGS], local_sims[:MAX_FINDINGS]):
        sim_term: str | None
        if local_sim is not None:
            strength = Strength.INFO
            sim_status = "local"
            sim_term = local_sim
        else:
            sim_status = "document" if doc_sim is not None else "none"
            sim_term = doc_sim
            high_conf = (
                m.paired_corroborated
                or (m.n >= 12 and abs(m.r) >= 0.9998 and m.max_std_resid <= 0.03)
                or (m.n >= 10 and abs(m.r) >= 0.9999 and m.max_std_resid <= 0.015)
                or undisclosed_count >= 2
            )
            if doc_sim is not None:
                strength = Strength.MODERATE if high_conf else Strength.WEAK
            else:
                strength = Strength.STRONG if high_conf else Strength.MODERATE

        mode_notes = {
            "diff": " (cumulative sum / first differences)",
            "detrended": " (linear-trend residuals)",
            "log": " (log-transformed / lognormal)",
            "sorted": " (sorted values)",
        }
        mode_note = mode_notes.get(m.mode, "")
        offset_note = f", offset {m.offset}" if m.offset else ""
        title = (
            f"Data series matches {m.label} ({m.n} points{offset_note}, |r| = {abs(m.r):.5f})"
            + mode_note
        )
        if local_sim is not None:
            title += " [simulation context noted]"

        ev = (
            f"{_kind_label(m.series.kind)} ({m.series.source or 'series'}): "
            f"first values {m.sample_obs} align linearly with {m.label} "
            f"[{', '.join(f'{v:.4f}' for v in m.sample_ref)}] "
            f"(r = {m.r:.6f}, max std residual = {m.max_std_resid:.4f})"
        )
        explanation = (
            "The extracted numeric sequence matches the deterministic output stream of a standard "
            "pseudo-random number generator up to linear axis/unit scaling (obs ≈ a·prng + b). "
            "Verify whether the paper discloses this figure or table as simulated, synthetic, or illustrative; "
            "if presented as measured empirical data, original raw data should be checked."
        )
        if local_sim is not None:
            explanation += f" Downgraded to informational because nearby text mentions '{local_sim}'."
        elif doc_sim is not None:
            explanation += f" Capped at moderate because elsewhere in the document '{doc_sim}' is mentioned."

        fig_label = _resolve_figure_label(doc, m.series)
        loc = Location(
            page=m.series.page,
            bbox=m.series.bbox,
            section="figure" if m.series.kind.startswith("vector_") else "body",
            source=m.series.source,
            figure=fig_label,
        )
        findings.append(
            Finding(
                detector=NAME,
                category=CATEGORY,
                strength=strength,
                title=title,
                evidence=ev,
                location=loc,
                explanation=explanation,
                details={
                    "generator": m.generator,
                    "generator_label": m.label,
                    "seed": m.seed,
                    "offset": m.offset,
                    "mode": m.mode,
                    "points": m.n,
                    "correlation": round(m.r, 6),
                    "max_std_residual": round(m.max_std_resid, 5),
                    "slope": round(m.slope, 6),
                    "intercept": round(m.intercept, 6),
                    "series_kind": m.series.kind,
                    "series_source": m.series.source,
                    "sample_observed": m.sample_obs,
                    "sample_prng": m.sample_ref,
                    "plot_series": {"observed": m.plot_obs, "fitted": m.plot_fitted},
                    "paired_corroborated": m.paired_corroborated,
                    "simulation_disclosed": sim_status,
                    "simulation_term": sim_term,
                },
            )
        )

    findings.sort(key=lambda f: (-f.strength.rank, f.location.page or 0))
    return findings


def scan_pdf_prng_fast(
    source: Path | bytes,
    *,
    path_label: str | None = None,
    include_tables: bool = False,
    rules: Rules | None = None,
) -> tuple[Document | None, list[Finding]]:
    """Ultra-fast lazy-text PDF scanner for million-paper PRNG screening.

    Reads ONLY vector drawings (`page.get_drawings()`) on every page first—skipping
    text layout, font spans, and image decoding completely on the ~99.8% of clean PDFs.
    Only when a PRNG match is found (or `include_tables=True`) does it lazily extract
    page text and metadata for simulation-disclosure checking, DOI/title metadata, and
    figure caption linkage.
    """
    import pymupdf

    from ..parse.pdf import title_of, xmp_doi
    from ..parse.vectors import extract_page_vectors

    label = path_label or (str(source) if isinstance(source, Path) else "<memory.pdf>")
    try:
        pdf = pymupdf.open(stream=source, filetype="pdf") if isinstance(source, (bytes, bytearray)) else pymupdf.open(source)
    except Exception:
        return None, []

    with pdf:
        if pdf.needs_pass and not pdf.authenticate(""):
            return None, []
        page_count = pdf.page_count
        all_series: list[DataSeries] = []
        for pno in range(1, page_count + 1):
            page = pdf[pno - 1]
            try:
                drawings = page.get_drawings()
            except Exception:
                continue
            if drawings:
                all_series.extend(extract_page_vectors(drawings, pno))

        bank = _get_bank()
        hit_series: list[DataSeries] = []
        hit_pages: set[int] = set()
        for s in all_series:
            if _match_series(s, bank) is not None:
                hit_series.append(s)
                if s.page is not None:
                    hit_pages.add(s.page)

        if not hit_series and not include_tables:
            return None, []

        # Lazily populate minimal Document (metadata, page 1 title/DOI text, and hit pages only)
        meta = {k: v for k, v in (pdf.metadata or {}).items() if v}
        blocks: list[Block] = []
        pages_to_read = range(1, page_count + 1) if include_tables else sorted({1} | hit_pages)
        for pno in pages_to_read:
            if not (1 <= pno <= page_count):
                continue
            page = pdf[pno - 1]
            try:
                txt = page.get_text("text") or ""
            except Exception:
                continue
            for para in re.split(r"\n\s*\n", txt):
                cleaned = para.strip()
                if cleaned:
                    blocks.append(Block(text=cleaned, page=pno, section="body"))

        if doi := xmp_doi(pdf):
            meta["xmp_doi"] = doi
        title = title_of(pdf) or (blocks[0].text[:200] if blocks else None)
        doc = Document(
            path=label,
            format="pdf",
            title=title,
            page_count=page_count,
            blocks=blocks,
            series=hit_series if not include_tables else all_series,
            metadata=meta,
        )
        effective_rules = rules if rules is not None else Rules(PhraseList(), [], [])
        findings = detect(doc, effective_rules)
        if not findings:
            return None, []
        return doc, findings
