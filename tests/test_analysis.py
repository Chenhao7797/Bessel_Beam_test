import numpy as np
import pytest

from bessel_tgv import analysis as an


def test_fwhm_gaussian():
    x = np.linspace(-20, 20, 4001)
    sigma = 3.0
    y = np.exp(-x**2 / (2 * sigma**2))
    fwhm, left, right = an.fwhm_about_peak(x, y)
    assert fwhm == pytest.approx(2 * np.sqrt(2 * np.log(2)) * sigma, rel=1e-5)
    assert left == pytest.approx(-right)


def test_fwhm_no_crossing_returns_nan():
    x = np.linspace(-1, 1, 11)
    assert np.isnan(an.fwhm_about_peak(x, np.ones_like(x))[0])


def test_interval_above():
    x = np.linspace(0, 10, 1001)
    y = np.exp(-((x - 5) ** 2))
    lo, hi = an.interval_above(x, y, 0.5)
    assert hi - lo == pytest.approx(2 * np.sqrt(np.log(2)), rel=1e-4)
    assert np.isnan(an.interval_above(x, y, 2.0)[0])


def test_bessel_fit_and_rings():
    kr = 0.6
    x = np.arange(-60, 60, 0.25)
    y = an.bessel_j0_squared(x, 2.0, kr)
    fit = an.fit_bessel(x, y, kr * 1.05)
    assert fit.k_r == pytest.approx(kr, rel=1e-6)
    assert fit.amplitude == pytest.approx(2.0, rel=1e-6)
    assert fit.r_squared > 0.999999
    zeros = an.ring_minima(x, y, 30)
    assert zeros[0] == pytest.approx(2.404825557695773 / kr, abs=0.02)
    assert an.ring_period(x, y, 40) == pytest.approx(np.pi / kr, rel=0.02)
    assert np.isnan(an.ring_period(x, y, 5))
    rx, ri = an.first_ring_peak(x, y / 2, kr)
    assert ri == pytest.approx(0.1622, abs=2e-3)           # J0² 第一亮環峰值
    assert rx == pytest.approx(3.8317 / kr, abs=0.15)


def test_azimuthal_tools():
    n, dx = 256, 0.5
    x = (np.arange(n) - n // 2) * dx
    xx, yy = np.meshgrid(x, x)
    rr = np.hypot(xx, yy)
    w = 10.0
    img = np.exp(-2 * rr**2 / w**2)
    r, ir = an.azimuthal_average(img, dx)
    np.testing.assert_allclose(ir[:60], np.exp(-2 * r[:60] ** 2 / w**2), atol=0.02)
    # 高斯 1/e² 半徑內含 86.5% 功率
    assert an.encircled_radius(r, ir, 0.8647) == pytest.approx(w, rel=0.04)
    assert an.peak_ring_radius(r, ir) == 0.0
    ring = np.exp(-((rr - 30) ** 2) / 4)
    assert an.peak_ring_radius(*an.azimuthal_average(ring, dx)) == pytest.approx(30, abs=dx)
    assert an.core_power_fraction(r, ir, 1e6) == pytest.approx(1.0)
    assert np.isnan(an.encircled_radius(r, np.zeros_like(r)))


def test_axial_and_modification():
    z = np.linspace(0, 10, 1001)
    i = np.exp(-((z - 5) ** 2))
    m = an.axial_metrics(z, i)
    assert m.z_peak == pytest.approx(5)
    assert m.dof_fwhm == pytest.approx(2 * np.sqrt(np.log(2)), rel=1e-3)

    x = np.linspace(-10, 10, 201)
    ixz = np.exp(-((z[:, None] - 5) ** 2)) * np.exp(-x[None, :] ** 2)
    mz = an.modification_zone(x, z, ixz, 0.5, core_radius=2.0)
    assert mz.length == pytest.approx(2 * np.sqrt(np.log(2)), rel=1e-3)
    assert not mz.ring_exceeds
    assert an.modification_zone(x, z, ixz, 0.01, core_radius=1.0).ring_exceeds
