"""互動模組與 notebook 端到端測試。"""

from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

from bessel_tgv.interactive import (  # noqa: E402
    FIRST_RING_RATIO,
    auto_grid,
    figure_to_png,
    make_system,
    quick_figure,
    summary,
)
from bessel_tgv.params import BesselSystem  # noqa: E402
from bessel_tgv.special_check import j0_first_ring_ratio  # noqa: E402

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "bessel_interactive.ipynb"


def test_first_ring_constant():
    assert FIRST_RING_RATIO == pytest.approx(j0_first_ring_ratio(), abs=1e-4)


def test_make_system_defaults_match_project():
    assert make_system() == BesselSystem()


def test_summary_and_haz_flag():
    s = summary(make_system())
    assert s["中心斑 FWHM"] == "3.69 µm"
    assert s["外圍環是否超閥值"].startswith("否")
    assert summary(make_system(threshold_ratio=0.1))["外圍環是否超閥值"].startswith("是")


def test_quick_figure(tmp_path):
    for kw in ({}, {"medium_index": 1.5, "wavelength_um": 0.515}, {"base_angle_deg": 2.5, "f2_mm": 5.0}):
        fig = quick_figure(make_system(**kw))
        assert len(fig.axes) == 4
        png = figure_to_png(fig)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_auto_grid_sampling_ok():
    for kw in ({}, {"f2_mm": 6.0, "base_angle_deg": 0.4}, {"wavelength_um": 0.515}):
        s = make_system(**kw)
        for q in ("fast", "fine"):
            g = auto_grid(s, q)
            assert g.check_sampling(s) == []
            assert g.n % 512 == 0
    assert auto_grid(make_system(), "fast").n <= 2048
    with pytest.raises(ValueError):
        auto_grid(make_system(), "slow")


def test_notebook_executes_end_to_end():
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    nb = nbformat.read(NOTEBOOK, as_version=4)
    # 模擬使用者操作：調整拉桿為小系統後按下「執行完整模擬」
    nb.cells.append(nbformat.v4.new_code_cell(
        "f2.value = 6.0\nbase_angle.value = 0.4\nrun_full()\n"
        "assert '完成' in sim_msg.value, sim_msg.value\n"
        "assert all(len(i.value) > 50_000 for i in sim_imgs)\n"
        "assert len(quick_img.value) > 50_000 and len(layout_img.value) > 50_000\n"
        "print('NB_OK')"))
    client = nbclient.NotebookClient(nb, timeout=600, kernel_name="python3",
                                     resources={"metadata": {"path": str(NOTEBOOK.parent)}})
    client.execute()
    text = "".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []))
    assert "NB_OK" in text
    assert not any(o.get("output_type") == "error" for c in nb.cells if c.cell_type == "code"
                   for o in c.get("outputs", []))
