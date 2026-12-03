"""Optiland 光線追跡與純量物理光學交叉驗證（未安裝 Optiland 時自動略過）。"""

import numpy as np
import pytest

pytest.importorskip("optiland")

from bessel_tgv.cli import main  # noqa: E402
from bessel_tgv.optiland_demo import build_optic, compare_wave, plot_optiland_demo, trace_rays  # noqa: E402
from bessel_tgv.params import BesselSystem  # noqa: E402


@pytest.fixture(scope="module")
def small_wave():
    s = BesselSystem(f1_mm=200.0, f2_mm=6.0, axicon_base_angle_deg=0.4)
    return s, compare_wave(s, n=768, dx_um=0.5, n_z=12, z_end_factor=1.5)


def test_ray_trace_matches_theory():
    s = BesselSystem()
    op = build_optic(s)
    rel = np.array([-1.0, -0.4, 0.2, 0.7, 1.0])
    tr = trace_rays(op, s, rel)
    m, tanb = s.magnification, np.tan(s.beta_image_rad)
    np.testing.assert_allclose(tr.h_in, rel * 1.5 * s.w0_mm)
    np.testing.assert_allclose(tr.y_img, -m * tr.h_in, atol=1e-4)
    np.testing.assert_allclose(np.abs(tr.slope_img), tanb, rtol=1e-6)
    np.testing.assert_allclose(tr.z_cross, m * np.abs(tr.h_in) / tanb, rtol=1e-3)
    # 全域 z：像面位於 Axicon 厚度 + 2(f1 + f2)
    assert tr.z[-1, 0] == pytest.approx(5.0 + 2 * (s.f1_mm + s.f2_mm))
    with pytest.raises(ValueError):
        trace_rays(op, s, np.array([0.0]))
    with pytest.raises(ValueError):
        build_optic(BesselSystem(use_telescope=False))


def test_two_independent_asm_agree(small_wave):
    _, w = small_wave
    assert w.max_rel_diff_profile < 1e-3
    assert w.max_rel_diff_axis < 1e-3
    assert w.img_optiland.shape == (768, 768)


def test_plot(tmp_path, small_wave):
    s, w = small_wave
    assert plot_optiland_demo(s, tmp_path / "ol.png", n_rays=6, wave=w).stat().st_size > 100_000


def test_cli_optiland_flag(tmp_path, monkeypatch):
    import bessel_tgv.optiland_demo as od

    orig = od.compare_wave
    monkeypatch.setattr(od, "compare_wave", lambda s: orig(s, n=512, dx_um=0.5, n_z=6, z_end_factor=1.3))
    out = tmp_path / "o"
    args = ["--f2", "6.0", "--base-angle", "0.4", "--n", "256", "--z-end", "2.5", "--nz", "21",
            "--n-stats", "4", "--optiland", "--out", str(out)]
    assert main(args) == 0
    assert (out / "fig6_optiland_demo.png").exists()
    assert main(args[:-3] + ["--no-telescope", "--optiland", "--out", str(out / "x")]) == 0
    assert not (out / "x" / "fig6_optiland_demo.png").exists()
