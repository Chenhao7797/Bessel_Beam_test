import numpy as np
import pytest

from bessel_tgv.optics import AngularSpectrumPropagator, Grid, gaussian_field, initial_field


def test_grid_centered():
    g = Grid(8, 1.0)
    assert g.x[g.center] == 0
    assert g.radius()[g.center, g.center] == 0
    with pytest.raises(ValueError):
        AngularSpectrumPropagator(np.zeros((4, 5)), 1.0, 1.0)


def test_gaussian_free_space_matches_analytic():
    """高斯光束自由傳播：模擬 w(z) 與 1/q 理論一致。"""
    lam, w0 = 1.03, 8.0
    g = Grid(512, 0.5)
    p = AngularSpectrumPropagator(gaussian_field(g.radius(), w0), g.dx, lam)
    zr = np.pi * w0**2 / lam
    for z in (0.0, 0.5 * zr, 2.0 * zr):
        row = np.abs(p.center_row(z)) ** 2
        w_sim = 2.0 * np.sqrt(np.sum(g.x**2 * row) / np.sum(row))  # D4σ/2 (1D)
        assert w_sim == pytest.approx(w0 * np.sqrt(1 + (z / zr) ** 2), rel=5e-3)
        # 軸上強度 = 1/(1+(z/zR)²)
        assert abs(p.on_axis(z)) ** 2 == pytest.approx(1 / (1 + (z / zr) ** 2), rel=1e-3)


def test_power_conservation_and_consistency(small_system):
    g = Grid(512, 0.5)
    p = AngularSpectrumPropagator(initial_field(small_system, g), g.dx, small_system.wavelength_um,
                                  support_tol=0)
    p0 = p.power()
    assert p0 == pytest.approx(np.sum(np.abs(initial_field(small_system, g)) ** 2) * g.dx**2, rel=1e-10)
    z = 200.0
    full = p.field(z)
    assert p.power(z) == pytest.approx(p0, rel=1e-4)
    np.testing.assert_allclose(p.center_row(z), full[g.center], atol=1e-10)
    assert p.on_axis(z) == pytest.approx(full[g.center, g.center], abs=1e-10)


def test_compact_support_accuracy(small_system):
    g = Grid(512, 0.5)
    u = initial_field(small_system, g)
    ref = AngularSpectrumPropagator(u, g.dx, small_system.wavelength_um, support_tol=0)
    fast = AngularSpectrumPropagator(u, g.dx, small_system.wavelength_um)
    assert fast.support_fraction < 1.0
    for z in (50.0, 150.0, 400.0):
        assert abs(fast.on_axis(z)) ** 2 == pytest.approx(abs(ref.on_axis(z)) ** 2, rel=2e-3)


def test_band_limit_mask_shrinks_with_distance():
    g = Grid(128, 0.5)
    p = AngularSpectrumPropagator(gaussian_field(g.radius(), 5.0), g.dx, 1.0)
    n_near = np.count_nonzero(p.transfer(1.0))
    n_far = np.count_nonzero(p.transfer(1e5))
    n_free = np.count_nonzero(AngularSpectrumPropagator(gaussian_field(g.radius(), 5.0), g.dx, 1.0,
                                                        band_limit=False).transfer(1e5))
    assert n_far < n_near <= n_free
    assert n_free == np.count_nonzero(p.propagating)
