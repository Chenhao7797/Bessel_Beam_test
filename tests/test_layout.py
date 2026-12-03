import numpy as np
import pytest

from bessel_tgv.layout import compute_geometry, plot_layout, trace_ray
from bessel_tgv.params import BesselSystem


def test_trace_images_axicon_with_magnification():
    """4f 成像：像面高度 = −M·h，像空間斜率 = tan β'。"""
    s = BesselSystem()
    for h in (0.5, 1.0, 2.0, -1.5):
        z, y, u = trace_ray(s, h)
        assert z[-1] == pytest.approx(2 * (s.f1_mm + s.f2_mm))
        assert y[-1] == pytest.approx(-s.magnification * h, abs=1e-9)
        assert abs(u) == pytest.approx(np.tan(s.beta_image_rad), rel=1e-6)
        # 傅立葉面：所有光線落在半徑 f1·tanβ 的環上
        assert abs(y[2]) == pytest.approx(s.f1_mm * np.tan(s.beta_axicon_rad), rel=1e-9)


def test_geometry_values():
    s = BesselSystem()
    g = compute_geometry(s)
    assert g.total_length_mm == pytest.approx(425.0)
    assert (g.z_l1, g.z_fourier, g.z_l2, g.z_image) == (200.0, 400.0, 412.5, 425.0)
    assert g.l2_na == pytest.approx(0.100, abs=1e-3)
    assert g.ring_radius_mm == pytest.approx(1.2568, rel=1e-3)
    assert g.axicon_zone_mm == pytest.approx(318.3, rel=1e-3)
    assert g.dof_mm == pytest.approx(0.997, rel=0.02)
    assert g.mod_length_mm > g.dof_mm
    assert 2.5 < g.l2_aperture_mm < 3.5


def test_medium_slope_and_no_telescope_error():
    glass = BesselSystem(medium_index=1.5)
    _, _, u = trace_ray(glass, 1.0)
    assert abs(u) == pytest.approx(np.tan(glass.beta_medium_rad), rel=1e-6)
    with pytest.raises(ValueError):
        compute_geometry(BesselSystem(use_telescope=False))
    with pytest.raises(ValueError):
        trace_ray(BesselSystem(use_telescope=False), 1.0)


def test_plot_layout(tmp_path):
    path = plot_layout(BesselSystem(medium_index=1.5), tmp_path / "layout.png")
    assert path.stat().st_size > 50_000
