"""執行完整模擬並收集所有量化結果。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import analysis as an
from .optics import AngularSpectrumPropagator, Grid, initial_field
from .params import BesselSystem, GridConfig


@dataclass
class SimulationResult:
    system: BesselSystem
    grid_cfg: GridConfig
    x: np.ndarray                      # 橫向座標 [µm]
    # 縱截面
    z_xz: np.ndarray                   # [µm]
    i_xz: np.ndarray                   # (n_z, n) 強度，y = 0
    # 軸上
    z_axis: np.ndarray
    i_axis: np.ndarray
    # 中央截面（軸上峰值處）
    z_mid: float
    i_mid: np.ndarray                  # (n, n)
    # 多個 z 位置的 X–Y 快照
    z_slices: np.ndarray
    slices: list[np.ndarray]
    # 逐 z 的截面統計
    z_stats: np.ndarray
    stats: dict[str, np.ndarray]
    # 純量量測結果
    metrics: dict[str, float] = field(default_factory=dict)
    elapsed_s: float = 0.0


def _first_true(z: np.ndarray, cond: np.ndarray) -> float:
    idx = np.nonzero(cond)[0]
    return float(z[idx[0]]) if len(idx) else float("nan")


def run(system: BesselSystem | None = None, grid_cfg: GridConfig | None = None,
        n_stats: int = 90, verbose: bool = True) -> SimulationResult:
    """執行模擬。

    Parameters
    ----------
    n_stats : 進行完整 2D 截面統計（包絡半徑、環週期…）的 z 平面數量。
    """
    system = system or BesselSystem()
    grid_cfg = grid_cfg or GridConfig()
    log = print if verbose else (lambda *a, **k: None)
    t0 = time.perf_counter()

    for w in grid_cfg.check_sampling(system):
        log(f"[警告] {w}")

    grid = Grid.from_config(grid_cfg)
    x = grid.x
    prop = AngularSpectrumPropagator(initial_field(system, grid), grid.dx, system.wavelength_um,
                                     medium_index=system.medium_index)
    z_end = grid_cfg.z_end_factor * system.z_max_um

    # 1) 軸上強度（高解析度，每點只需 O(N²)）
    z_axis = np.linspace(0.0, z_end, grid_cfg.n_z_axis)
    i_axis = np.array([abs(prop.on_axis(z)) ** 2 for z in z_axis])
    ax = an.axial_metrics(z_axis, i_axis)
    log(f"  軸上強度完成：峰值 z = {ax.z_peak / 1e3:.3f} mm，DOF(FWHM) = {ax.dof_fwhm / 1e3:.3f} mm")

    # 2) X–Z 縱截面
    z_xz = np.linspace(0.0, z_end, grid_cfg.n_z)
    i_xz = np.empty((len(z_xz), grid.n))
    for j, z in enumerate(z_xz):
        i_xz[j] = np.abs(prop.center_row(z)) ** 2
    log(f"  X–Z 縱截面完成（{len(z_xz)} 個平面）")

    # 3) 中央截面：軸上峰值處的完整 X–Y 光場
    z_mid = ax.z_peak
    i_mid = np.abs(prop.field(z_mid)) ** 2

    # 4) 指定位置的 X–Y 快照
    z_slices = np.array(grid_cfg.slice_factors) * system.z_max_um
    slices = [np.abs(prop.field(z)) ** 2 for z in z_slices]

    # 5) 逐 z 的 2D 截面統計
    z_stats = np.linspace(z_end / n_stats, z_end, n_stats)
    keys = ("core_fwhm", "ring_period", "envelope_radius", "peak_ring_radius", "plane_peak",
            "core_power_fraction", "first_ring_ratio")
    stats = {k: np.full(n_stats, np.nan) for k in keys}
    for j, z in enumerate(z_stats):
        inten = np.abs(prop.field(z)) ** 2
        row = inten[grid.center]
        r, i_r = an.azimuthal_average(inten, grid.dx)
        stats["plane_peak"][j] = inten.max()
        stats["envelope_radius"][j] = an.encircled_radius(r, i_r, 0.865)
        stats["peak_ring_radius"][j] = an.peak_ring_radius(r, i_r)
        stats["core_power_fraction"][j] = an.core_power_fraction(r, i_r, system.core_radius_um)
        # 只有在中心為全域最亮點時（貝塞爾區），核心 / 環量測才有意義
        if row[grid.center] >= 0.9 * row.max():
            stats["core_fwhm"][j] = an.fwhm_about_peak(x, row, grid.center)[0]
            stats["ring_period"][j] = an.ring_period(x, row, 8 * system.ring_period_um)
            _, ring_i = an.first_ring_peak(x, row, system.k_r)
            stats["first_ring_ratio"][j] = ring_i / row[grid.center]
    log(f"  截面統計完成（{n_stats} 個平面）")

    # ------------------------------------------------------------------
    # 純量結果
    # ------------------------------------------------------------------
    row_mid = i_mid[grid.center]
    fit = an.fit_bessel(x, row_mid, system.k_r)
    fwhm, f_l, f_r = an.fwhm_about_peak(x, row_mid, grid.center)
    ring_x, ring_i = an.first_ring_peak(x, row_mid, system.k_r)
    period = an.ring_period(x, row_mid, 8 * system.ring_period_um)

    i_global = float(i_xz.max())
    threshold = system.threshold_ratio * i_global
    mod = an.modification_zone(x, z_xz, i_xz, threshold, system.core_radius_um)

    in_zone = (z_stats >= ax.z_half_lo) & (z_stats <= ax.z_half_hi)
    fwhm_zone = stats["core_fwhm"][in_zone]
    period_zone = stats["ring_period"][in_zone]

    metrics = {
        "k_r_theory": system.k_r,
        "k_r_fit": fit.k_r,
        "fit_r_squared": fit.r_squared,
        "core_fwhm_theory_um": system.core_fwhm_um,
        "core_fwhm_sim_um": fwhm,
        "core_fwhm_left_um": f_l,
        "core_fwhm_right_um": f_r,
        "core_diameter_theory_um": system.core_diameter_um,
        "ring_period_theory_um": system.ring_period_um,
        "ring_period_sim_um": period,
        "first_ring_x_um": ring_x,
        "first_ring_ratio": ring_i / row_mid[grid.center],
        "z_mid_mm": z_mid / 1e3,
        "z_max_geom_mm": system.z_max_um / 1e3,
        "z_peak_theory_mm": system.z_peak_theory_um / 1e3,
        "dof_fwhm_mm": ax.dof_fwhm / 1e3,
        "dof_start_mm": ax.z_half_lo / 1e3,
        "dof_end_mm": ax.z_half_hi / 1e3,
        "axial_peak_gain": ax.i_peak,  # 相對入射峰值強度的增益
        "core_fwhm_zone_mean_um": float(np.nanmean(fwhm_zone)),
        "core_fwhm_zone_std_um": float(np.nanstd(fwhm_zone)),
        "ring_period_zone_mean_um": float(np.nanmean(period_zone)),
        "ring_period_zone_std_um": float(np.nanstd(period_zone)),
        "threshold_abs": threshold,
        "threshold_ratio": system.threshold_ratio,
        "mod_z_start_mm": mod.z_start / 1e3,
        "mod_z_end_mm": mod.z_end / 1e3,
        "mod_length_mm": mod.length / 1e3,
        "mod_max_diameter_um": mod.max_diameter,
        "mod_ring_exceeds": float(mod.ring_exceeds),
        "z_annular_mm": _first_true(z_stats, stats["peak_ring_radius"] > 3 * system.core_radius_um) / 1e3,
        "power_conservation": prop.power(z_end) / prop.power(),
    }
    elapsed = time.perf_counter() - t0
    log(f"  模擬完成，耗時 {elapsed:.1f} s")
    return SimulationResult(system=system, grid_cfg=grid_cfg, x=x, z_xz=z_xz, i_xz=i_xz, z_axis=z_axis,
                            i_axis=i_axis, z_mid=z_mid, i_mid=i_mid, z_slices=z_slices, slices=slices,
                            z_stats=z_stats, stats=stats, metrics=metrics, elapsed_s=elapsed)
