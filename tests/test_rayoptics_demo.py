"""rayoptics 真實光線追跡與解析解的交叉驗證（未安裝 rayoptics 時自動略過）。"""

import numpy as np
import pytest

pytest.importorskip("rayoptics")

from bessel_tgv.cli import main  # noqa: E402
from bessel_tgv.params import BesselSystem  # noqa: E402
from bessel_tgv.rayoptics_demo import build_model, plot_rayoptics_demo, prescription_text, trace_fan  # noqa: E402


@pytest.fixture(scope="module")
def model():
    s = BesselSystem()
    return s, build_model(s)


def test_prescription(model):
    _, opm = model
    txt = prescription_text(opm)
    assert "n:1.450" in txt and "200.000" in txt and "12.5000" in txt


def test_real_rays_match_paraxial_theory(model):
    s, opm = model
    rel = np.array([-1.0, -0.5, -0.2, 0.2, 0.5, 1.0])
    rays = trace_fan(opm, s, rel)
    tanb = np.tan(s.beta_image_rad)
    for r in rays:
        # 4f 成像：像高 = −M·h（容許錐面矢高造成的微小偏差）
        assert r.y_img == pytest.approx(-s.magnification * r.h_in, abs=5e-3)
        # 像空間圓錐角
        assert abs(r.slope_img) == pytest.approx(tanb, rel=5e-3)
        # 傅立葉面（L1 與 L2 之間的直線段上內插）：環半徑 f1·tanβ
        y_f = np.interp(2 * s.f1_mm, r.z[2:4], r.y[2:4])
        assert abs(y_f) == pytest.approx(s.f1_mm * np.tan(s.beta_axicon_rad), rel=1e-2)
        # 交軸位置：z_c = M·h / tanβ'（線焦點）
        assert r.z_cross == pytest.approx(s.magnification * abs(r.h_in) / tanb, rel=3e-2)
    # 對稱性
    assert rays[0].y_img == pytest.approx(-rays[-1].y_img)


def test_errors(model):
    s, opm = model
    with pytest.raises(ValueError):
        trace_fan(opm, s, np.array([0.0]))
    with pytest.raises(ValueError):
        build_model(BesselSystem(use_telescope=False))


def test_plot(tmp_path):
    path = plot_rayoptics_demo(BesselSystem(), tmp_path / "ro.png", n_rays=8)
    assert path.stat().st_size > 100_000
    assert not (tmp_path / "ro_layout_tmp.png").exists()


def test_cli_rayoptics_flag(tmp_path):
    out = tmp_path / "o"
    args = ["--f2", "6.0", "--base-angle", "0.4", "--n", "256", "--z-end", "2.5", "--nz", "21",
            "--n-stats", "4", "--rayoptics", "--out", str(out)]
    assert main(args) == 0
    assert (out / "fig4_rayoptics_demo.png").exists()
    assert main(args[:-3] + ["--no-telescope", "--rayoptics", "--out", str(out / "x")]) == 0
    assert not (out / "x" / "fig4_rayoptics_demo.png").exists()
