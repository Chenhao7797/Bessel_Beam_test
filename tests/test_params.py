import numpy as np
import pytest
from scipy.special import j0

from bessel_tgv.params import J0_FIRST_ZERO, J0_SQ_HALF, BesselSystem, GridConfig


def test_bessel_constants():
    assert J0_FIRST_ZERO == pytest.approx(2.404825557695773)
    assert j0(J0_SQ_HALF) ** 2 == pytest.approx(0.5, abs=1e-12)


def test_snell_deviation_matches_thin_prism_limit():
    s = BesselSystem(axicon_base_angle_deg=0.5)
    assert s.beta_axicon_rad == pytest.approx((s.axicon_index - 1) * s.gamma_rad, rel=1e-3)
    # 精確 Snell：n sinγ = sin(γ+β)
    assert np.sin(s.gamma_rad + s.beta_axicon_rad) == pytest.approx(s.axicon_index * np.sin(s.gamma_rad))


def test_default_design_meets_targets():
    s = BesselSystem()
    assert s.apex_angle_deg == pytest.approx(178.4)
    assert 3.0 <= s.core_diameter_um <= 10.0          # 中心斑直徑 3–10 µm
    assert 0.5e3 <= s.z_max_um <= 1.5e3               # 景深 0.5–1.5 mm
    assert s.magnification == pytest.approx(1 / 16)
    assert s.w_image_um == pytest.approx(125.0)


def test_telescope_scaling():
    a = BesselSystem(use_telescope=False)
    b = BesselSystem()
    assert np.tan(b.beta_image_rad) == pytest.approx(np.tan(a.beta_image_rad) / b.magnification)
    # Z_max ∝ M²
    assert b.z_max_um == pytest.approx(a.z_max_um * b.magnification**2, rel=1e-3)


def test_medium_preserves_core_extends_depth():
    air = BesselSystem()
    glass = BesselSystem(medium_index=1.5)
    assert glass.core_fwhm_um == pytest.approx(air.core_fwhm_um)
    assert glass.z_max_um > 1.45 * air.z_max_um


def test_core_formulae():
    s = BesselSystem()
    assert s.core_radius_um == pytest.approx(J0_FIRST_ZERO / s.k_r)
    assert s.ring_period_um == pytest.approx(np.pi / s.k_r)
    assert s.on_axis_theory(np.array([0.0]))[0] == 0.0
    z = np.linspace(0, 3 * s.z_max_um, 3001)
    assert z[np.argmax(s.on_axis_theory(z))] == pytest.approx(s.z_peak_theory_um, rel=2e-3)
    assert set(s.summary()) == {"inputs", "derived"}


@pytest.mark.parametrize("kwargs", [
    {"wavelength_um": 0}, {"w0_mm": -1}, {"axicon_index": 1.0}, {"axicon_base_angle_deg": 50},
    {"f1_mm": 0}, {"medium_index": 0.9}, {"threshold_ratio": 1.2},
])
def test_invalid_system(kwargs):
    with pytest.raises(ValueError):
        BesselSystem(**kwargs)


@pytest.mark.parametrize("kwargs", [{"n": 63}, {"n": 32}, {"dx_um": 0}])
def test_invalid_grid(kwargs):
    with pytest.raises(ValueError):
        GridConfig(**kwargs)


def test_sampling_checks():
    s = BesselSystem()
    assert GridConfig().check_sampling(s) == []
    warnings = GridConfig(n=256, dx_um=4.0).check_sampling(s)
    assert len(warnings) >= 2
