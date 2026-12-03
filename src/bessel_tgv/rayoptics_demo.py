"""以 rayoptics（https://github.com/mjhoptics/ray-optics）建立實體光路並做真實光線追跡。

與 :mod:`bessel_tgv.layout`（自寫近軸追跡）的差異：
* Axicon 以 **真實錐面** 建模：``RadialPolynomial`` 的一次項 a₁·r，sag z = −tan γ · r，
  光線在錐面上以完整 Snell 定律折射（非近軸）。
* L1、L2 使用 rayoptics 的理想薄透鏡 ``ThinLens``（相位元件），代表無像差的 4f 系統。
* 與解析解交叉驗證：像高 −M·h、像空間圓錐角 tan β'、各環帶光線與光軸交點 z_c = M·h / tan β'。

需安裝選用相依套件：``uv sync --extra rayoptics``。
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .params import BesselSystem  # noqa: E402

C_BEAM = "#c0392b"
C_ZONE = "#f5b041"
C_THEORY = "#2b7bba"


def _import_rayoptics():
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from rayoptics.elem.profiles import RadialPolynomial
            from rayoptics.environment import FieldSpec, OpticalModel, PupilSpec, WvlSpec
            from rayoptics.raytr.trace import trace_base
    except ImportError as exc:  # pragma: no cover - 依環境而定
        raise ImportError("需要 rayoptics：請執行 `uv sync --extra rayoptics`") from exc
    return OpticalModel, PupilSpec, FieldSpec, WvlSpec, RadialPolynomial, trace_base


def build_model(system: BesselSystem, axicon_thickness_mm: float = 5.0, aperture_factor: float = 1.5):
    """建立 rayoptics 序列模型：Axicon（平面＋錐面）→ L1 → L2 → 像面。

    入瞳直徑 = 2 · aperture_factor · w0（預設涵蓋 1.5 w0，> 99.99% 功率）。
    像空間一律為空氣（medium_index 不影響此幾何光學模型）。
    回傳 OpticalModel。
    """
    if not system.use_telescope:
        raise ValueError("rayoptics 示範需要 4f 系統（use_telescope=True）")
    OpticalModel, PupilSpec, FieldSpec, WvlSpec, RadialPolynomial, _ = _import_rayoptics()

    opm = OpticalModel()
    opm.radius_mode = True
    sm, osp = opm["seq_model"], opm["optical_spec"]
    osp.pupil = PupilSpec(osp, key=["object", "epd"], value=2 * aperture_factor * system.w0_mm)
    osp.field_of_view = FieldSpec(osp, key=["object", "angle"], flds=[0.0])
    wvl_nm = system.wavelength_um * 1e3
    osp.spectral_region = WvlSpec([(wvl_nm, 1.0)], ref_wl=0)
    sm.gaps[0].thi = 1e10  # 平行光入射

    sd = 1.05 * aperture_factor * system.w0_mm
    sm.add_surface([0.0, axicon_thickness_mm, system.axicon_index], sd=sd)   # Axicon 平面入射
    sm.add_surface([0.0, system.f1_mm], sd=sd)                                     # Axicon 錐面 → L1
    sm.ifcs[sm.cur_surface].profile = RadialPolynomial(coefs=[-np.tan(system.gamma_rad)])
    opm.add_thinlens(power=1.0 / system.f1_mm, indx=1.5, sd=sd, t=system.f1_mm + system.f2_mm)
    opm.add_thinlens(power=1.0 / system.f2_mm, indx=1.5, sd=0.6 * sd, t=system.f2_mm)
    sm.cur_surface = 1
    sm.set_stop()
    opm.update_model()
    return opm


@dataclass
class TracedRay:
    h_in: float                 # 入射高度 [mm]
    z: np.ndarray               # 各介面的全域 z [mm]（以 Axicon 錐面頂點為 0）
    y: np.ndarray               # 各介面的高度 [mm]
    y_img: float                # 像面高度 [mm]
    slope_img: float            # 像空間斜率 dy/dz（空氣中）
    z_cross: float              # 與光軸交點（相對像面）[mm]


def trace_fan(opm, system: BesselSystem, rel_heights: np.ndarray) -> list[TracedRay]:
    """沿 y 方向追跡一組光線扇（rel_heights 為相對入瞳半徑，不可為 0：錐尖無定義法線）。"""
    *_, trace_base = _import_rayoptics()
    sm, osp = opm["seq_model"], opm["optical_spec"]
    fld = osp.field_of_view.fields[0]
    wvl = system.wavelength_um * 1e3
    r_pupil = osp.pupil.value / 2
    z_cone = sm.gbl_tfrms[2][1][2]
    rays = []
    for p in rel_heights:
        if p == 0:
            raise ValueError("rel_heights 不可為 0（錐尖）")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ray, _, _ = trace_base(opm, [0.0, float(p)], fld, wvl)
        zs, ys = [], []
        for k in range(1, len(ray)):
            rot, trans = sm.gbl_tfrms[k]
            g = rot.dot(ray[k][0]) + trans
            zs.append(g[2] - z_cone)
            ys.append(g[1])
        d = ray[-1][1]
        slope = d[1] / d[2]
        rays.append(TracedRay(h_in=float(p) * r_pupil, z=np.array(zs), y=np.array(ys), y_img=ys[-1],
                              slope_img=float(slope), z_cross=float(-ys[-1] / slope)))
    return rays


def prescription_text(opm) -> str:
    """rayoptics 的 list_model() 輸出（處方表）。"""
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        opm["seq_model"].list_model()
    return buf.getvalue()


def plot_rayoptics_demo(system: BesselSystem, path: Path, n_rays: int = 16) -> Path:
    """四格示範圖：(a) rayoptics 原生元件圖＋光線扇 (b) 像空間 Bessel 區 (c) 交叉驗證 (d) 處方表。"""
    from rayoptics.mpl.interactivelayout import InteractiveLayout

    from .plotting import setup_style

    setup_style()
    opm = build_model(system)
    rel = np.concatenate([-np.linspace(1, 0.06, n_rays // 2), np.linspace(0.06, 1, n_rays // 2)])
    rays = trace_fan(opm, system, rel)
    m = system.magnification
    tanb = np.tan(system.beta_image_rad)

    # ---------------- (a) rayoptics 原生 layout ----------------
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lay = plt.figure(FigureClass=InteractiveLayout, opt_model=opm, do_draw_rays=True,
                         do_draw_beams=False, do_draw_edge_rays=False, do_draw_ray_fans=True,
                         num_rays_in_fan=14, do_paraxial_layout=False, figsize=(18, 4.2))
        lay.plot()
    ax_l = lay.ax
    ax_l.set_aspect("auto")
    z_cone = opm["seq_model"].gbl_tfrms[2][1][2]
    ax_l.set_xlim(-12, z_cone + 2 * (system.f1_mm + system.f2_mm) + 6)
    ax_l.set_ylim(-1.3 * 1.5 * system.w0_mm, 1.3 * 1.5 * system.w0_mm)
    ax_l.set_axis_on()
    ax_l.set_xlabel("z [mm]（rayoptics 全域座標，原點 = Axicon 入射面）")
    ax_l.set_ylabel("y [mm]")
    ax_l.set_title("(a) rayoptics 原生 InteractiveLayout：Axicon（錐面）→ L1 → L2 光線扇（縱向拉伸顯示）",
                   fontsize=12)
    for zz, lab in ((0, "Axicon"), (z_cone + system.f1_mm, "L1\nf=%g" % system.f1_mm),
                    (z_cone + 2 * system.f1_mm, "傅立葉面"),
                    (z_cone + 2 * system.f1_mm + system.f2_mm, "L2\nf=%g" % system.f2_mm),
                    (z_cone + 2 * (system.f1_mm + system.f2_mm), "像面")):
        ax_l.text(zz, 1.18 * 1.5 * system.w0_mm, lab, ha="center", va="top", fontsize=9)
    for t in (ax_l.title, ax_l.xaxis.label, ax_l.yaxis.label):
        t.set_fontsize(12)
    ax_l.tick_params(labelsize=10)
    for t in ax_l.texts:
        t.set_fontsize(11)
    lay.set_size_inches(18, 4.2)
    lay.tight_layout()
    tmp_layout = path.with_name(path.stem + "_layout_tmp.png")
    lay.savefig(tmp_layout, dpi=150)
    plt.close(lay)
    setup_style()  # rayoptics 會改寫全域樣式，繪製其餘子圖前還原

    fig = plt.figure(figsize=(18, 15))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.62, 1.0, 0.72], hspace=0.28, wspace=0.18)
    a0 = fig.add_subplot(gs[0, :])
    a0.imshow(plt.imread(tmp_layout))
    a0.axis("off")
    tmp_layout.unlink()

    # ---------------- (b) 像空間 Bessel 區（rayoptics 真實光線） ----------------
    b = fig.add_subplot(gs[1, 0])
    zi = np.linspace(-0.3, 2.3 * system.z_max_um / 1e3, 200)
    for r in rays:
        w = np.exp(-2 * (r.h_in / system.w0_mm) ** 2)
        b.plot(zi, (r.y_img + r.slope_img * zi) * 1e3, color=C_BEAM, lw=0.9, alpha=0.25 + 0.7 * w)
    zz = np.linspace(0, system.z_max_um, 200)
    half = np.minimum(zz * tanb, system.w_image_um - zz * tanb)
    b.fill_between(zz / 1e3, -half, half, color=C_ZONE, alpha=0.35, lw=0, label="解析幾何干涉區")
    b.axvline(0, color="0.4", ls=":", lw=1)
    b.axvline(system.z_max_um / 1e3, color="0.4", ls="-.", lw=1)
    b.text(system.z_max_um / 1e3 + 0.03, 0.85 * 1.6 * system.w_image_um, "Z_max", fontsize=9)
    b.set(xlim=(zi[0], zi[-1]), ylim=(-1.6 * system.w_image_um, 1.6 * system.w_image_um),
          xlabel="像面後距離 z' [mm]", ylabel="y [µm]",
          title="(b) rayoptics 真實光線：像空間圓錐交會形成 Bessel 區")
    b.legend(loc="upper right")

    # ---------------- (c) 交叉驗證 ----------------
    c = fig.add_subplot(gs[1, 1])
    pos = [r for r in rays if r.h_in > 0]
    h = np.array([r.h_in for r in pos])
    zc = np.array([r.z_cross for r in pos])
    hh = np.linspace(0, h.max(), 100)
    c.plot(hh, m * hh / tanb, "-", color=C_THEORY, lw=1.5, label="近軸解析 z_c = M·h / tanβ'")
    c.plot(h, zc, "o", color=C_BEAM, ms=6, label="rayoptics 真實光線")
    c.axhline(system.z_max_um / 1e3, color="0.4", ls="-.", lw=1)
    c.axvline(system.w0_mm, color="0.6", ls=":", lw=1)
    c.text(system.w0_mm, 0.05, " h = w₀", fontsize=9, color="0.4")
    c.set(xlabel="入射光線高度 h [mm]", ylabel="與光軸交點 z_c（像面後）[mm]",
          title="(c) 交叉驗證：每個環帶聚焦於不同 z → 線焦點（長景深的來源）")
    c2 = c.twinx()
    c2.plot(h, 100 * (np.abs([r.slope_img for r in pos]) / tanb - 1), "s--", color="0.45", ms=3,
            label="像空間斜率相對誤差")
    c2.set_ylabel("tanβ' 相對誤差 [%]", color="0.4")
    c2.set_ylim(-2, 2)
    hl, ll = c.get_legend_handles_labels()
    h2, l2 = c2.get_legend_handles_labels()
    c.legend(hl + h2, ll + l2, loc="upper left")
    err_y = max(abs(r.y_img + m * r.h_in) for r in rays) * 1e3
    c.text(0.98, 0.04, f"像高最大偏差 |y_img + M·h| = {err_y:.2f} µm\n"
           f"（錐面矢高與精確 Snell 折射造成）", transform=c.transAxes, ha="right", fontsize=9,
           bbox=dict(fc="white", ec="0.8"))

    # ---------------- (d) 處方表 ----------------
    d = fig.add_subplot(gs[2, :])
    d.axis("off")
    txt = prescription_text(opm)
    d.text(0.0, 1.0, "rayoptics 處方表 seq_model.list_model()", fontsize=11, weight="semibold",
           va="top", transform=d.transAxes)
    d.text(0.0, 0.9, txt, family=["Menlo", "DejaVu Sans Mono"], fontsize=10, va="top", transform=d.transAxes)
    d.text(0.56, 1.0,
           "模型說明\n"
           f"• 面 1：Axicon 平面入射，厚 5 mm，n = {system.axicon_index}\n"
           f"• 面 2：Axicon 錐面，RadialPolynomial(coefs=[−tan γ])，γ = {system.axicon_base_angle_deg}°\n"
           f"• 面 3：L1 理想薄透鏡 ThinLens，f1 = {system.f1_mm:g} mm\n"
           f"• Stop 後：L2 理想薄透鏡，f2 = {system.f2_mm:g} mm\n"
           f"• 入瞳 Ø{2 * 1.5 * system.w0_mm:g} mm（±1.5 w₀），λ = {system.wavelength_um * 1e3:.0f} nm\n\n"
           f"rayoptics 平均像空間 tanβ' = {np.mean(np.abs([r.slope_img for r in rays])):.5f}"
           f"（解析 {tanb:.5f}）\n"
           f"rayoptics h = w₀ 光線交軸 z_c = {np.interp(system.w0_mm, h, zc):.4f} mm"
           f"（解析 Z_max = {system.z_max_um / 1e3:.4f} mm）",
           fontsize=10.5, va="top", transform=d.transAxes,
           bbox=dict(fc="#f4f6f7", ec="0.8", boxstyle="round,pad=0.6"))
    fig.suptitle("以 rayoptics 演示準貝塞爾光束光路（真實錐面 Axicon ＋ 理想 4f 薄透鏡）",
                 fontsize=15, weight="semibold", y=0.92)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return path
