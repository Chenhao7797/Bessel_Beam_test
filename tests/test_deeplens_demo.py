"""DeepLens 光線追跡與波動傳播交叉驗證（未安裝 DeepLens 時自動略過）。"""

import numpy as np
import pytest

pytest.importorskip("deeplens")

from bessel_tgv.cli import main  # noqa: E402
from bessel_tgv.deeplens_demo import (  # noqa: E402
    AxiconSurface,
    build_geolens,
    compare_wave,
    plot_deeplens_demo,
    trace_rays,
)
from bessel_tgv.params import BesselSystem  # noqa: E402


@pytest.fixture(scope="module")
def system():
    return BesselSystem()


@pytest.fixture(scope="module")
def small_wave():
    # 小系統（w' = 60 µm）以加速
    s = BesselSystem(f1_mm=200.0, f2_mm=6.0, axicon_base_angle_deg=0.4)
    return s, compare_wave(s, n=768, dx_um=0.5, n_z=12, z_end_factor=1.5)


def test_axicon_surface_geometry():
    import torch

    surf = AxiconSurface(r=3.0, d_next=10.0, tan_gamma=0.1)
    x = torch.tensor([0.0, 1.0, 2.0])
    y = torch.zeros(3)
    assert torch.allclose(surf._sag(x, y), torch.tensor([0.0, -0.1, -0.2]), atol=1e-8)
    dx, dy = surf._dfdxy(x, y)
    assert torch.allclose(dx[1:], torch.tensor([-0.1, -0.1]))
    assert surf.max_height() == 3.0


def test_ray_trace_matches_theory(system):
    lens = build_geolens(system)
    assert float(lens.d_sensor) == pytest.approx(5 + 2 * (system.f1_mm + system.f2_mm))
    h = np.array([-3.0, -1.0, 0.5, 2.0, 3.0])
    tr = trace_rays(lens, system, h)
    m, tanb = system.magnification, np.tan(system.beta_image_rad)
    np.testing.assert_allclose(tr.x_img, -m * h, atol=1e-4)
    np.testing.assert_allclose(np.abs(tr.slope_img), tanb, rtol=1e-4)
    np.testing.assert_allclose(tr.z_cross, m * np.abs(h) / tanb, rtol=1e-3)
    assert tr.path_z.shape == tr.path_x.shape == (5, 6)
    with pytest.raises(ValueError):
        trace_rays(lens, system, np.array([0.0]))
    with pytest.raises(ValueError):
        build_geolens(BesselSystem(use_telescope=False))


def test_two_independent_asm_agree(small_wave):
    s, w = small_wave
    assert w.max_rel_diff_profile < 1e-4
    assert w.max_rel_diff_axis < 1e-4
    assert w.img_deeplens.shape == (768, 768)


def test_plot(tmp_path, small_wave):
    s, w = small_wave
    path = plot_deeplens_demo(s, tmp_path / "dl.png", n_rays=6, wave=w)
    assert path.stat().st_size > 100_000


def test_cli_deeplens_flag(tmp_path, monkeypatch):
    import bessel_tgv.deeplens_demo as dd

    # 縮短 CLI 測試時間：以小網格取代預設的波動比較
    orig = dd.compare_wave
    monkeypatch.setattr(dd, "compare_wave", lambda s: orig(s, n=512, dx_um=0.5, n_z=6, z_end_factor=1.3))
    out = tmp_path / "o"
    args = ["--f2", "6.0", "--base-angle", "0.4", "--n", "256", "--z-end", "2.5", "--nz", "21",
            "--n-stats", "4", "--deeplens", "--out", str(out)]
    assert main(args) == 0
    assert (out / "fig5_deeplens_demo.png").exists()
    assert main(args[:-3] + ["--no-telescope", "--deeplens", "--out", str(out / "x")]) == 0
    assert not (out / "x" / "fig5_deeplens_demo.png").exists()
