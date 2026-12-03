"""光場量化分析工具：FWHM、貝塞爾擬合、環週期、焦深、閥值改質區。"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import argrelextrema
from scipy.special import j0


# ----------------------------------------------------------------------
# 一維剖面量測
# ----------------------------------------------------------------------
def _crossing(x0: float, x1: float, y0: float, y1: float, level: float) -> float:
    """在 (x0,y0)–(x1,y1) 之間線性內插 y = level 的位置。"""
    if y1 == y0:
        return x0
    return x0 + (level - y0) * (x1 - x0) / (y1 - y0)


def fwhm_about_peak(x: np.ndarray, y: np.ndarray, peak_index: int | None = None) -> tuple[float, float, float]:
    """量測某一峰值的半高全寬（從峰值往兩側找第一個半高交點）。

    回傳 (fwhm, x_left, x_right)。若任一側找不到交點則回傳 NaN。
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    i0 = int(np.argmax(y)) if peak_index is None else int(peak_index)
    half = 0.5 * y[i0]

    right = np.nan
    for i in range(i0, len(y) - 1):
        if y[i + 1] < half <= y[i]:
            right = _crossing(x[i], x[i + 1], y[i], y[i + 1], half)
            break
    left = np.nan
    for i in range(i0, 0, -1):
        if y[i - 1] < half <= y[i]:
            left = _crossing(x[i], x[i - 1], y[i], y[i - 1], half)
            break
    return float(right - left), float(left), float(right)


def interval_above(x: np.ndarray, y: np.ndarray, level: float) -> tuple[float, float]:
    """回傳 y ≥ level 的連續區間（包含最大值的那一段）的兩端點（線性內插）。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    i0 = int(np.argmax(y))
    if y[i0] < level:
        return float("nan"), float("nan")
    lo = x[0]
    for i in range(i0, 0, -1):
        if y[i - 1] < level <= y[i]:
            lo = _crossing(x[i], x[i - 1], y[i], y[i - 1], level)
            break
    hi = x[-1]
    for i in range(i0, len(y) - 1):
        if y[i + 1] < level <= y[i]:
            hi = _crossing(x[i], x[i + 1], y[i], y[i + 1], level)
            break
    return float(lo), float(hi)


def bessel_j0_squared(r: np.ndarray, amplitude: float, k_r: float, r0: float = 0.0) -> np.ndarray:
    """理論模型 A · J0²(k_r (r − r0))。"""
    return amplitude * j0(k_r * (np.asarray(r) - r0)) ** 2


@dataclass(frozen=True)
class BesselFit:
    amplitude: float
    k_r: float
    offset: float
    r_squared: float


def fit_bessel(x: np.ndarray, intensity: np.ndarray, k_r_guess: float, n_rings: float = 3.0) -> BesselFit:
    """以 A·J0²(k_r (x−x0)) 擬合中心附近 ±n_rings 個環的剖面。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(intensity, dtype=float)
    window = (n_rings + 0.75) * np.pi / k_r_guess
    sel = np.abs(x) <= window
    p0 = (float(y[sel].max()), k_r_guess, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # 對稱剖面下 offset 的共變異數可能無法估計，不影響擬合值
        popt, _ = curve_fit(bessel_j0_squared, x[sel], y[sel], p0=p0, maxfev=20000)
    model = bessel_j0_squared(x[sel], *popt)
    ss_res = float(np.sum((y[sel] - model) ** 2))
    ss_tot = float(np.sum((y[sel] - y[sel].mean()) ** 2))
    return BesselFit(amplitude=float(popt[0]), k_r=float(abs(popt[1])), offset=float(popt[2]),
                     r_squared=1.0 - ss_res / ss_tot)


def ring_minima(x: np.ndarray, intensity: np.ndarray, max_radius: float) -> np.ndarray:
    """正 x 側（0 < x ≤ max_radius）的強度局部極小位置（暗環），以拋物線內插精修。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(intensity, dtype=float)
    idx = argrelextrema(y, np.less)[0]
    idx = idx[(x[idx] > 0) & (x[idx] <= max_radius)]
    out = []
    for i in idx:
        y0, y1, y2 = y[i - 1], y[i], y[i + 1]
        denom = y0 - 2 * y1 + y2
        shift = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
        out.append(x[i] + shift * (x[1] - x[0]))
    return np.array(out)


def ring_period(x: np.ndarray, intensity: np.ndarray, max_radius: float) -> float:
    """以相鄰暗環的平均間距估計徑向週期（排除第一暗環到中心的距離）。"""
    zeros = ring_minima(x, intensity, max_radius)
    if len(zeros) < 3:
        return float("nan")
    return float(np.mean(np.diff(zeros)))


def first_ring_peak(x: np.ndarray, intensity: np.ndarray, k_r: float) -> tuple[float, float]:
    """第一亮環的 (位置, 強度)：搜尋區間為第一與第二暗環之間。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(intensity, dtype=float)
    sel = (x > 2.0 / k_r) & (x < 5.8 / k_r)
    i = int(np.argmax(np.where(sel, y, -np.inf)))
    return float(x[i]), float(y[i])


# ----------------------------------------------------------------------
# 二維截面量測
# ----------------------------------------------------------------------
@lru_cache(maxsize=4)
def _radial_bins(n: int) -> tuple[np.ndarray, np.ndarray]:
    i = np.arange(n) - n // 2
    rbin = np.rint(np.hypot(i[None, :], i[:, None])).astype(np.int64).ravel()
    return rbin, np.bincount(rbin)


def azimuthal_average(intensity: np.ndarray, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """方位角平均徑向剖面 (r, I(r))，r 以 dx 為間隔。"""
    n = intensity.shape[0]
    rbin, counts = _radial_bins(n)
    sums = np.bincount(rbin, weights=intensity.ravel())
    nmax = n // 2
    r = np.arange(nmax) * dx
    return r, sums[:nmax] / np.maximum(counts[:nmax], 1)


def encircled_radius(r: np.ndarray, i_r: np.ndarray, fraction: float = 0.865) -> float:
    """由方位角平均剖面計算包含 fraction 比例功率的半徑（外圍環包絡大小）。"""
    dr = r[1] - r[0]
    cumulative = np.cumsum(2.0 * np.pi * r * i_r * dr)
    total = cumulative[-1]
    if total <= 0:
        return float("nan")
    return float(np.interp(fraction * total, cumulative, r))


def peak_ring_radius(r: np.ndarray, i_r: np.ndarray) -> float:
    """方位角平均強度最大處的半徑（貝塞爾區為 0；遠場為中空環半徑）。"""
    return float(r[int(np.argmax(i_r))])


def core_power_fraction(r: np.ndarray, i_r: np.ndarray, core_radius: float) -> float:
    """中心主斑（第一暗環以內）功率佔整個平面功率的比例。"""
    dr = r[1] - r[0]
    p = 2.0 * np.pi * r * i_r * dr
    return float(p[r <= core_radius].sum() / p.sum())


# ----------------------------------------------------------------------
# 縱向（軸上）量測
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class AxialMetrics:
    z_peak: float
    i_peak: float
    dof_fwhm: float
    z_half_lo: float
    z_half_hi: float


def axial_metrics(z: np.ndarray, i_axis: np.ndarray) -> AxialMetrics:
    """軸上強度峰值位置與半高全寬焦深（DOF_FWHM）。"""
    i0 = int(np.argmax(i_axis))
    lo, hi = interval_above(z, i_axis, 0.5 * i_axis[i0])
    return AxialMetrics(z_peak=float(z[i0]), i_peak=float(i_axis[i0]), dof_fwhm=hi - lo, z_half_lo=lo, z_half_hi=hi)


@dataclass(frozen=True)
class ModificationZone:
    threshold: float
    z_start: float
    z_end: float
    length: float
    max_diameter: float
    ring_exceeds: bool


def modification_zone(x: np.ndarray, z: np.ndarray, i_xz: np.ndarray, threshold: float,
                      core_radius: float) -> ModificationZone:
    """分析 X–Z 縱截面中強度 ≥ threshold 的改質區。

    * length       ：軸上連續超過閥值的長度（改質絲長度）
    * max_diameter ：改質區沿 x 的最大寬度
    * ring_exceeds ：是否有任何位於中心主斑之外（|x| > core_radius）的點超過閥值
    """
    mask = i_xz >= threshold  # shape (nz, nx)
    on_axis = i_xz[:, int(np.argmin(np.abs(x)))]
    lo, hi = interval_above(z, on_axis, threshold)
    widths = mask.sum(axis=1) * (x[1] - x[0])
    outside = np.abs(x) > core_radius
    return ModificationZone(threshold=float(threshold), z_start=lo, z_end=hi, length=hi - lo,
                            max_diameter=float(widths.max()), ring_exceeds=bool(mask[:, outside].any()))
