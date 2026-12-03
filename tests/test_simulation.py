"""功能測試：完整模擬流程（小網格）驗證四項物理特性。"""

import json

import numpy as np
import pytest

from bessel_tgv.cli import main


def test_1_transverse_profile_is_j0_squared(small_result, small_system):
    m = small_result.metrics
    assert m["k_r_fit"] == pytest.approx(small_system.k_r, rel=5e-3)
    assert m["fit_r_squared"] > 0.999
    assert m["core_fwhm_sim_um"] == pytest.approx(small_system.core_fwhm_um, rel=0.03)
    # 測試系統僅約 12 個環，高斯包絡使外環略為偏移，故容許 5%
    assert m["ring_period_sim_um"] == pytest.approx(small_system.ring_period_um, rel=0.05)
    assert m["first_ring_ratio"] == pytest.approx(0.162, abs=0.02)


def test_2_axial_dof_matches_stationary_phase(small_result, small_system):
    m = small_result.metrics
    assert m["z_mid_mm"] == pytest.approx(m["z_peak_theory_mm"], rel=0.08)
    theory = small_system.on_axis_theory(small_result.z_axis)
    zt = small_result.z_axis
    above = zt[theory >= 0.5 * theory.max()]
    dof_theory = (above[-1] - above[0]) / 1e3
    assert m["dof_fwhm_mm"] == pytest.approx(dof_theory, rel=0.08)
    assert m["power_conservation"] == pytest.approx(1.0, abs=1e-3)


def test_3_rings_invariant_in_zone_then_annular(small_result, small_system):
    m, st, z = small_result.metrics, small_result.stats, small_result.z_stats
    assert m["core_fwhm_zone_std_um"] < 0.02 * small_system.core_fwhm_um
    # 包絡半徑先收縮（干涉區）再線性擴大（遠場）
    env = st["envelope_radius"]
    i_min = int(np.argmin(env))
    assert env[0] > env[i_min] < env[-1]
    far = z > 1.6 * small_system.z_max_um
    slope = np.polyfit(z[far], env[far], 1)[0]
    assert slope == pytest.approx(np.tan(small_system.beta_medium_rad), rel=0.15)
    # 遠場最亮處位於中空環上，且中心強度遠低於峰值
    assert st["peak_ring_radius"][-1] > 0.8 * z[-1] * np.tan(small_system.beta_medium_rad) - small_system.w_image_um
    assert np.isfinite(m["z_annular_mm"]) and m["z_annular_mm"] * 1e3 > small_system.z_max_um
    far_img = small_result.slices[-1]
    c = far_img.shape[0] // 2
    assert far_img[c, c] < 0.05 * far_img.max()


def test_4_threshold_only_core_modified(small_result, small_system):
    m = small_result.metrics
    assert m["mod_ring_exceeds"] == 0.0
    assert m["mod_max_diameter_um"] < small_system.core_diameter_um
    assert m["mod_length_mm"] > 0.5 * m["dof_fwhm_mm"]


def test_cli_end_to_end(tmp_path):
    out = tmp_path / "out"
    rc = main(["--f2", "6.0", "--base-angle", "0.4", "--n", "256", "--dx", "0.5", "--z-end", "2.5",
               "--nz", "41", "--n-stats", "8", "--out", str(out)])
    assert rc == 0
    for name in ("fig0_optical_layout.png", "fig1_main_4panel.png", "fig2_z_evolution.png", "fig3_metrics_vs_z.png", "metrics.json",
                 "fields.npz"):
        assert (out / name).stat().st_size > 1000
    report = json.loads((out / "metrics.json").read_text())
    assert {"inputs", "derived", "metrics", "grid"} <= set(report)
    data = np.load(out / "fields.npz")
    assert data["i_xz"].shape == (41, 256)
