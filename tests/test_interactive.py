"""互動式 notebook 共用工具測試。"""

import matplotlib
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from bessel_tgv.interactive import auto_grid, figure_to_png, make_system  # noqa: E402
from bessel_tgv.params import BesselSystem  # noqa: E402


def test_make_system_defaults_match_project():
    assert make_system() == BesselSystem()


def test_figure_to_png():
    fig, ax = plt.subplots()
    ax.plot([0, 1])
    assert figure_to_png(fig)[:8] == b"\x89PNG\r\n\x1a\n"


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
