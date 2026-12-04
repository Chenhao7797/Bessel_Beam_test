"""Optiland 互動模組與 notebook 端到端測試。"""

from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
pytest.importorskip("optiland")

from bessel_tgv import optiland_interactive as oi  # noqa: E402
from bessel_tgv.analysis import fwhm_about_peak  # noqa: E402
from bessel_tgv.interactive import figure_to_png, make_system  # noqa: E402

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "optiland_interactive.ipynb"
PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def small():
    """小系統（w' = 60 µm）讓波動計算快速。"""
    return make_system(f2_mm=6.0, base_angle_deg=0.4)


@pytest.fixture(scope="module")
def wave(small):
    return oi.compute_wave(small, "fast", n_z=24)


def test_prescription_contains_surfaces():
    text = oi.prescription_text(make_system())
    for key in ("Axicon 錐面", "L1", "L2", "像面", "Odd Asphere"):
        assert key in text
    assert oi.prescription_html(make_system()).startswith("<pre")


def test_layout_figure():
    for kw in ({}, {"medium_index": 1.45, "f2_mm": 6.0}):
        fig = oi.layout_figure(make_system(**kw))
        assert len(fig.axes) == 3
        assert figure_to_png(fig)[:8] == PNG


def test_trace_bundle_geometry():
    s = make_system()
    b = oi.trace_bundle(s, n_rays=20_000)
    # 像面高度 = −M·h，像空間斜率 = tanβ'
    slope = np.hypot(b.tx, b.ty)
    assert np.allclose(slope, np.tan(s.beta_image_rad), rtol=1e-3)
    assert np.hypot(b.x, b.y).max() * 1e3 == pytest.approx(1.5 * s.w_image_um, rel=1e-2)
    # 超過 Z_max 後中心沒有光線（幾何陰影半徑 = 1.6w' − 1.5w' = 0.1w'）
    x, y = b.at(1.6 * s.z_max_um)
    assert np.hypot(x, y).min() == pytest.approx(0.1 * s.w_image_um, rel=0.05)
    img = oi.ray_irradiance(b, 1.6 * s.z_max_um, 20.0, bins=41)
    assert img[20, 20] == 0 and img.max() == pytest.approx(1.0)


def test_bundle_in_glass_uses_snell():
    s = make_system(medium_index=1.5)
    b = oi.trace_bundle(s, n_rays=2000)
    x, y = b.at(1000.0)
    r = np.hypot(x - b.x * 1e3, y - b.y * 1e3)
    assert np.allclose(r, 1000.0 * np.tan(s.beta_medium_rad), rtol=1e-3)


def test_view_half(small):
    assert oi.view_half_um(small, "core") == pytest.approx(8 * small.ring_period_um)
    assert oi.view_half_um(small, "full") == pytest.approx(1.3 * small.w_image_um)
    with pytest.raises(ValueError):
        oi.view_half_um(small, "huge")


def test_wave_matches_theory(small, wave):
    assert wave.xz.shape == (24, len(wave.x_crop_um))
    i = int(np.argmin(np.abs(wave.z_um - 0.5 * small.z_max_um)))
    x, img = wave.xy(wave.z_um[i], 15.0)
    row = img[len(x) // 2]
    fw = fwhm_about_peak(x, row, len(x) // 2)[0]
    assert fw == pytest.approx(small.core_fwhm_um, rel=0.03)
    theory = small.on_axis_theory(wave.z_um[1:])
    assert np.argmax(wave.axis) == pytest.approx(np.argmax(theory) + 1, abs=2)
    x0, img0 = wave.xy(0.0, 10.0)
    assert img0.shape == (len(x0), len(x0))


def test_compare_figure(small, wave):
    b = oi.trace_bundle(small, n_rays=5000)
    for z, v in ((0.4 * small.z_max_um, "core"), (1.8 * small.z_max_um, "full")):
        fig = oi.compare_figure(wave, b, z, v)
        assert len(fig.axes) == 5
        assert figure_to_png(fig)[:8] == PNG


def test_notebook_executes_end_to_end():
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    nb = nbformat.read(NOTEBOOK, as_version=4)
    # 模擬使用者：調成小系統 → 計算波動場 → 拖動 z 與切換視野
    nb.cells.append(nbformat.v4.new_code_cell(
        "f2.value = 6.0\nbase_angle.value = 0.4\n"
        "assert '已變更' not in wave_msg.value\n"
        "compute()\nassert '完成' in wave_msg.value, wave_msg.value\n"
        "first = cmp_img.value\nz_frac.value = 1.8\nview.value = 'full'\n"
        "assert cmp_img.value != first and len(cmp_img.value) > 50_000\n"
        "assert len(layout_img.value) > 50_000 and 'Odd Asphere' in presc.value\n"
        "w0.value = 1.5\nassert '已變更' in wave_msg.value\n"
        "print('NB_OK')"))
    client = nbclient.NotebookClient(nb, timeout=600, kernel_name="python3",
                                     resources={"metadata": {"path": str(NOTEBOOK.parent)}})
    client.execute()
    outs = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", [])]
    assert "NB_OK" in "".join(o.get("text", "") for o in outs)
    assert not any(o.get("output_type") == "error" for o in outs)
