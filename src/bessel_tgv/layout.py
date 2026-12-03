"""光路架構圖：Axicon + 4f 縮小投影系統的近軸光線追跡示意圖（含尺寸參數）。

所有位置與尺寸皆由 :class:`BesselSystem` 推導，修改參數後重新繪圖即可同步更新。
座標原點：Axicon 錐面頂點 z = 0（實體座標，單位 mm）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

from .params import BesselSystem  # noqa: E402

C_BEAM = "#c0392b"
C_LENS = "#5dade2"
C_GLASS = "#a9dfbf"
C_ZONE = "#f5b041"
C_DIM = "#2c3e50"


@dataclass(frozen=True)
class LayoutGeometry:
    """光路各元件的軸向位置 [mm] 與關鍵尺寸。"""

    z_axicon: float
    z_l1: float
    z_fourier: float
    z_l2: float
    z_image: float
    beam_diameter_mm: float
    axicon_zone_mm: float          # Axicon 本身的幾何干涉長度 w0/tanβ
    axicon_core_um: float          # Axicon 本身的中心斑直徑
    ring_radius_mm: float          # 傅立葉面環半徑 f1·tanβ
    ring_width_mm: float           # 傅立葉面環寬（1/e² 全寬）
    l1_aperture_mm: float          # L1 建議通光孔徑（涵蓋 1.5 w0 光線）
    l2_aperture_mm: float          # L2 建議通光孔徑
    l2_na: float                   # L2 所需 NA = sin β'
    dof_lo_mm: float               # 像面後 DOF(FWHM) 起點（駐相近似）
    dof_hi_mm: float
    mod_lo_mm: float               # 像面後改質絲起點（閥值）
    mod_hi_mm: float
    total_length_mm: float         # Axicon → 像面

    @property
    def dof_mm(self) -> float:
        return self.dof_hi_mm - self.dof_lo_mm

    @property
    def mod_length_mm(self) -> float:
        return self.mod_hi_mm - self.mod_lo_mm


def _interval(z: np.ndarray, y: np.ndarray, level: float) -> tuple[float, float]:
    above = z[y >= level]
    return float(above[0]), float(above[-1])


def trace_ray(system: BesselSystem, h_mm: float) -> tuple[np.ndarray, np.ndarray, float]:
    """近軸光線追跡：入射高度 h 的光線經 Axicon、L1、L2。

    回傳 (各元件處的 z [mm], 對應高度 y [mm], 像空間斜率 u)。
    像空間斜率 u 在介質中以 tan β_m / tan β' 修正。
    """
    if not system.use_telescope:
        raise ValueError("光路圖需要 4f 系統（use_telescope=True）")
    b = np.tan(system.beta_axicon_rad)
    f1, f2 = system.f1_mm, system.f2_mm
    u0 = -b * np.sign(h_mm)
    y1 = h_mm + u0 * f1                      # L1
    u1 = u0 - y1 / f1
    y_f = y1 + u1 * f1                       # 傅立葉面
    y2 = y1 + u1 * (f1 + f2)                 # L2
    u2 = u1 - y2 / f2
    y3 = y2 + u2 * f2                        # 像面
    z = np.array([0.0, f1, 2 * f1, 2 * f1 + f2, 2 * f1 + 2 * f2])
    y = np.array([h_mm, y1, y_f, y2, y3])
    u_med = u2 * np.tan(system.beta_medium_rad) / np.tan(system.beta_image_rad)
    return z, y, float(u_med)


def compute_geometry(system: BesselSystem) -> LayoutGeometry:
    if not system.use_telescope:
        raise ValueError("光路圖需要 4f 系統（use_telescope=True）")
    w0 = system.w0_mm
    f1, f2 = system.f1_mm, system.f2_mm
    tanb = np.tan(system.beta_axicon_rad)
    hs = np.linspace(-1.5 * w0, 1.5 * w0, 61)
    ys = np.array([trace_ray(system, h)[1] for h in hs if h != 0])
    l1_ap = 2.0 * np.abs(ys[:, 1]).max()
    l2_ap = 2.0 * np.abs(ys[:, 3]).max()

    z_um = np.linspace(0, 4 * system.z_max_um, 8001)
    ia = system.on_axis_theory(z_um)
    dof = _interval(z_um, ia, 0.5 * ia.max())
    mod = _interval(z_um, ia, system.threshold_ratio * ia.max())
    return LayoutGeometry(
        z_axicon=0.0, z_l1=f1, z_fourier=2 * f1, z_l2=2 * f1 + f2, z_image=2 * f1 + 2 * f2,
        beam_diameter_mm=2 * w0,
        axicon_zone_mm=w0 / tanb,
        axicon_core_um=2 * 2.404825557695773 / (system.k0 * np.sin(system.beta_axicon_rad)),
        ring_radius_mm=f1 * tanb,
        ring_width_mm=2 * system.wavelength_um * 1e-3 * f1 / (np.pi * w0),
        l1_aperture_mm=float(l1_ap), l2_aperture_mm=float(l2_ap), l2_na=system.sin_beta,
        dof_lo_mm=dof[0] / 1e3, dof_hi_mm=dof[1] / 1e3, mod_lo_mm=mod[0] / 1e3, mod_hi_mm=mod[1] / 1e3,
        total_length_mm=2 * f1 + 2 * f2,
    )


# ----------------------------------------------------------------------
# 繪圖輔助
# ----------------------------------------------------------------------
class _AxisMap:
    """分段線性 z → 顯示座標映射（非等比例示意）。"""

    def __init__(self, z_mm: list[float], disp: list[float]) -> None:
        self.z = np.asarray(z_mm, float)
        self.d = np.asarray(disp, float)

    def __call__(self, z):
        return np.interp(z, self.z, self.d)


def _dim(ax, x0: float, x1: float, y: float, text: str, color: str = C_DIM, above: bool = True,
         fontsize: float = 9) -> None:
    ax.annotate("", xy=(x0, y), xytext=(x1, y), arrowprops=dict(arrowstyle="<->", color=color, lw=1.0))
    for x in (x0, x1):
        ax.plot([x, x], [y - 0.12, y + 0.12], color=color, lw=0.8)
    ax.text(0.5 * (x0 + x1), y + (0.12 if above else -0.15), text, ha="center",
            va="bottom" if above else "top", color=color, fontsize=fontsize)


def _lens(ax, x: float, aperture: float, width: float = 0.16) -> None:
    ax.add_patch(Ellipse((x, 0), width, aperture, fc=C_LENS, ec="#1b4f72", lw=1.2, alpha=0.75, zorder=4))


def plot_layout(system: BesselSystem, path: Path) -> Path:
    """繪製光路架構圖並存檔。"""
    from .plotting import setup_style

    setup_style()
    g = compute_geometry(system)
    w0 = system.w0_mm
    tanb = np.tan(system.beta_axicon_rad)
    tanbm = np.tan(system.beta_medium_rad)
    z_end = g.z_image + 2.2 * system.z_max_um / 1e3
    zmap = _AxisMap([-80.0, g.z_axicon, g.z_l1, g.z_fourier, g.z_l2, g.z_image, z_end],
                    [0.0, 3.3, 7.5, 11.1, 13.3, 15.9, 18.7])

    fig = plt.figure(figsize=(19, 13.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], width_ratios=[1.0, 1.05], hspace=0.16, wspace=0.08)
    ax = fig.add_subplot(gs[0, :])
    axz = fig.add_subplot(gs[1, 0])
    axt = fig.add_subplot(gs[1, 1])

    # ---------------- 主光路 ----------------
    ymax = 1.1 * max(1.5 * w0, g.l1_aperture_mm / 2, 3.0)
    ax.axhline(0, color="0.55", lw=0.8, ls=(0, (8, 4)), zorder=1)

    # 光線
    for frac in (0.25, 0.5, 0.75, 1.0, 1.25):
        alpha = 0.25 + 0.7 * np.exp(-2 * frac**2)
        for sign in (1, -1):
            h = sign * frac * w0
            zs, ys, u = trace_ray(system, h)
            z_all = np.concatenate([[-30.0], zs, [z_end]])
            y_all = np.concatenate([[h], ys, [ys[-1] + u * (z_end - g.z_image)]])
            # 像面後的直線需在映射中保持直線：多取樣
            zz = np.concatenate([z_all[:-1], np.linspace(g.z_image, z_end, 20)])
            yy = np.concatenate([y_all[:-1], ys[-1] + u * (np.linspace(g.z_image, z_end, 20) - g.z_image)])
            ax.plot(zmap(zz), yy, color=C_BEAM, lw=1.1 if frac == 1.0 else 0.8, alpha=alpha, zorder=3)

    # Axicon 本身的干涉區（截至 L1）
    zz = np.linspace(0, min(g.axicon_zone_mm, g.z_l1), 200)
    half = np.minimum(zz * tanb, w0 - zz * tanb)
    ax.fill_between(zmap(zz), -half, half, color=C_ZONE, alpha=0.35, lw=0, zorder=2)
    ax.text(zmap(0.45 * g.z_l1), 0.15, f"Axicon 自身干涉區\n（長 {g.axicon_zone_mm:.0f} mm，"
            f"中心斑 Ø{g.axicon_core_um:.0f} µm）", ha="center", va="bottom", fontsize=8.5, color="#7e5109")

    # 雷射
    ax.add_patch(FancyBboxPatch((zmap(-80) + 0.05, -1.2 * w0), 1.25, 2.4 * w0, boxstyle="round,pad=0.05",
                                fc="#34495e", ec="k", zorder=4))
    ax.text(zmap(-80) + 0.68, 0, "超快\n雷射", color="w", ha="center", va="center", fontsize=11, zorder=5)
    ax.plot([zmap(-80) + 1.35, zmap(0)], [w0, w0], color=C_BEAM, lw=1.2)
    ax.plot([zmap(-80) + 1.35, zmap(0)], [-w0, -w0], color=C_BEAM, lw=1.2)
    ax.annotate("", xy=(zmap(-25), w0), xytext=(zmap(-25), -w0),
                arrowprops=dict(arrowstyle="<->", color=C_DIM, lw=1.0))
    ax.text(zmap(-25) + 0.08, 0.35 * w0, f"Ø{g.beam_diameter_mm:.1f} mm\n(2w₀，1/e²)", fontsize=8.5, color=C_DIM,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5), zorder=6)

    # Axicon（平面入射、錐面出射；錐角誇大顯示）
    xa = zmap(0)
    ha = 1.45 * w0
    ax.add_patch(Polygon([(xa - 0.12, ha), (xa - 0.12, -ha), (xa + 0.02, -ha), (xa + 0.22, 0), (xa + 0.02, ha)],
                         closed=True, fc=C_LENS, ec="#1b4f72", lw=1.2, alpha=0.8, zorder=4))

    # 透鏡
    _lens(ax, zmap(g.z_l1), max(g.l1_aperture_mm, 1.3 * w0 * 2) * 1.05)
    _lens(ax, zmap(g.z_l2), g.l2_aperture_mm * 1.25, width=0.22)

    # 傅立葉面與像面
    for z, lab in ((g.z_fourier, "傅立葉面\n(L1 後焦面)"), (g.z_image, "像面 z' = 0\n(Axicon 共軛面)")):
        ax.axvline(zmap(z), color="0.4", ls=":", lw=1.0, zorder=1)
        ax.text(zmap(z) - 0.06, 0.8 * ymax, lab, ha="right", va="center", fontsize=8.5, color="0.3")
    xf = zmap(g.z_fourier)
    ax.plot([xf, xf], [g.ring_radius_mm, -g.ring_radius_mm], "o", color=C_BEAM, ms=6, zorder=5)
    ax.annotate(f"環形光斑 R = f1·tanβ = {g.ring_radius_mm:.3f} mm\n環寬 ≈ {g.ring_width_mm * 1e3:.0f} µm (1/e²)",
                xy=(xf, g.ring_radius_mm), xytext=(xf - 2.9, -0.62 * ymax), fontsize=8.5, color=C_DIM,
                arrowprops=dict(arrowstyle="->", color=C_DIM, lw=0.8))

    # 玻璃基板與 Bessel 區
    xg0, xg1 = zmap(g.z_image + g.dof_lo_mm), zmap(g.z_image + g.dof_hi_mm)
    ax.add_patch(Rectangle((xg0, -0.75 * ymax), xg1 - xg0, 1.5 * ymax, fc=C_GLASS, ec="#1e8449", alpha=0.45,
                           lw=1.0, zorder=0))
    ax.plot([xg0, xg1], [0, 0], color=C_ZONE, lw=4, solid_capstyle="butt", zorder=5)
    ax.text(0.5 * (xg0 + xg1), 0.6 * ymax, "玻璃基板\n（TGV）", ha="center", fontsize=9, color="#1e8449")
    ax.text(0.5 * (xg0 + xg1), 0.12, "Bessel 光柱", ha="center", va="bottom", fontsize=8.5, color="#7e5109")

    # 元件標籤（上方）
    labels = [
        (zmap(0), f"Axicon\nn = {system.axicon_index}，γ = {system.axicon_base_angle_deg}°\n"
                  f"頂角 {system.apex_angle_deg:.1f}°，β = {np.rad2deg(system.beta_axicon_rad):.3f}°"),
        (zmap(g.z_l1), f"L1（準直／傅立葉透鏡）\nf1 = {system.f1_mm:g} mm\n通光 ≥ Ø{np.ceil(g.l1_aperture_mm):.0f} mm"),
        (zmap(g.z_l2), f"L2（聚焦物鏡）\nf2 = {system.f2_mm:g} mm，NA ≥ {g.l2_na:.3f}\n通光 ≥ Ø{np.ceil(g.l2_aperture_mm * 10) / 10:.1f} mm"),
    ]
    for x, t in labels:
        ax.text(x, 1.02 * ymax, t, ha="center", va="bottom", fontsize=9.5, color=C_DIM,
                bbox=dict(fc="white", ec="0.75", boxstyle="round,pad=0.3"))
    ax.text(zmap(-80) + 0.65, 1.02 * ymax, f"光源\nλ = {system.wavelength_um * 1e3:.0f} nm\nw₀ = {w0:g} mm（TEM₀₀）",
            ha="center", va="bottom", fontsize=9.5, color=C_DIM, bbox=dict(fc="white", ec="0.75", boxstyle="round,pad=0.3"))
    ax.text(0.5 * (xg0 + xg1), 1.02 * ymax,
            f"像空間 Bessel 區\nβ' = {np.rad2deg(system.beta_medium_rad):.2f}°，FWHM {system.core_fwhm_um:.2f} µm\n"
            f"DOF ≈ {g.dof_mm:.2f} mm", ha="center", va="bottom", fontsize=9.5, color=C_DIM,
            bbox=dict(fc="#fef9e7", ec=C_ZONE, boxstyle="round,pad=0.3"))

    # 尺寸標註（下方）
    yd = -0.86 * ymax
    _dim(ax, zmap(0), zmap(g.z_l1), yd, f"f1 = {system.f1_mm:g} mm")
    _dim(ax, zmap(g.z_l1), zmap(g.z_fourier), yd, f"f1 = {system.f1_mm:g} mm")
    _dim(ax, zmap(g.z_fourier), zmap(g.z_l2), yd, f"f2 = {system.f2_mm:g}")
    _dim(ax, zmap(g.z_l2), zmap(g.z_image), yd, f"f2 = {system.f2_mm:g} mm")
    _dim(ax, zmap(g.z_image), zmap(g.z_image + system.z_max_um / 1e3), yd,
         f"Z_max = {system.z_max_um / 1e3:.2f} mm")
    _dim(ax, zmap(0), zmap(g.z_image), -1.02 * ymax,
         f"4f 系統總長（Axicon → 像面）= 2(f1 + f2) = {g.total_length_mm:g} mm，橫向縮小 M = f2/f1 = 1/{1 / system.magnification:g}",
         above=False, fontsize=10)

    ax.set_xlim(-0.1, zmap(z_end) + 0.1)
    ax.set_ylim(-1.2 * ymax, 1.55 * ymax)
    ax.set_ylabel("光線高度 [mm]")
    tick = np.floor(0.75 * ymax)
    ax.set_yticks(np.arange(-tick, tick + 1, 1.0))
    ax.set_xticks([zmap(z) for z in (0, g.z_l1, g.z_fourier, g.z_l2, g.z_image)])
    ax.set_xticklabels([f"{z:g}" for z in (0, g.z_l1, g.z_fourier, g.z_l2, g.z_image)])
    ax.set_xlabel("軸向位置 z [mm]（以 Axicon 頂點為原點；水平方向分段非等比例）")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("準貝塞爾光束 TGV 加工光路架構（近軸光線追跡；光線高度為真實尺寸）", fontsize=14,
                 weight="semibold", pad=12)

    # ---------------- 放大圖：像空間 Bessel 區 ----------------
    zi = np.linspace(-0.25, 2.2 * system.z_max_um / 1e3, 400)  # 像面後 [mm]
    for frac in (0.25, 0.5, 0.75, 1.0, 1.25):
        alpha = 0.25 + 0.7 * np.exp(-2 * frac**2)
        for sign in (1, -1):
            _, ys, u = trace_ray(system, sign * frac * w0)
            ax_y = (ys[-1] + u * zi) * 1e3  # µm
            axz.plot(zi, ax_y, color=C_BEAM, lw=0.9, alpha=alpha)
    wim = system.w_image_um
    zz = np.linspace(0, system.z_max_um, 300)
    half = np.minimum(zz * tanbm, wim - zz * tanbm)
    axz.fill_between(zz / 1e3, -half, half, color=C_ZONE, alpha=0.35, lw=0, label="幾何干涉區（Bessel zone）")
    axz.axvspan(g.dof_lo_mm, g.dof_hi_mm, color=C_GLASS, alpha=0.35, label="建議玻璃基板位置（DOF 內）")
    axz.plot([g.mod_lo_mm, g.mod_hi_mm], [0, 0], color="#6c3483", lw=4, solid_capstyle="butt",
             label=f"改質絲（閥值 {system.threshold_ratio:.0%}）≈ {g.mod_length_mm:.2f} mm × Ø{system.core_fwhm_um:.1f} µm")
    axz.axvline(0, color="0.4", ls=":", lw=1)
    axz.axvline(system.z_max_um / 1e3, color="0.4", ls="-.", lw=1)
    yl = 1.25 * wim
    _dim(axz, g.dof_lo_mm, g.dof_hi_mm, 0.78 * yl, f"DOF(FWHM) ≈ {g.dof_mm:.3f} mm", fontsize=9.5)
    _dim(axz, 0, system.z_max_um / 1e3, -0.62 * yl, f"Z_max = w'/tanβ' = {system.z_max_um / 1e3:.3f} mm",
         above=False, fontsize=9.5)
    axz.annotate("", xy=(0, wim), xytext=(0, -wim), arrowprops=dict(arrowstyle="<->", color=C_DIM))
    axz.text(0.02, 0.55 * wim, f"2w' = {2 * wim:.0f} µm", fontsize=9, color=C_DIM)
    # 圓錐角示意
    zc = 0.5 * system.z_max_um / 1e3
    axz.text(zc + 0.05, -0.42 * wim, f"β' = {np.rad2deg(system.beta_medium_rad):.2f}°", fontsize=10, color=C_BEAM)
    axz.set(xlim=(zi[0], zi[-1]), ylim=(-yl, yl), xlabel="像面後距離 z' [mm]", ylabel="x [µm]",
            title="放大圖：像空間 Bessel 區（真實比例，x 單位 µm）")
    axz.legend(loc="lower right", fontsize=8.5, framealpha=0.9)
    medium = "空氣" if system.medium_index == 1 else f"n = {system.medium_index}"
    axz.text(0.99, 0.98, f"傳播介質：{medium}", transform=axz.transAxes, ha="right", va="top", fontsize=8.5, color="0.35")

    # ---------------- 參數表 ----------------
    axt.axis("off")
    rows = [
        ["雷射光源", "—", f"λ = {system.wavelength_um * 1e3:.0f} nm，TEM₀₀，w₀ = {w0:g} mm（Ø{2 * w0:g} mm）"],
        ["Axicon", "0", f"熔融石英 n = {system.axicon_index}，底角 {system.axicon_base_angle_deg}°，頂角 {system.apex_angle_deg:.1f}°"],
        ["", "", f"偏折角 β = {np.rad2deg(system.beta_axicon_rad):.3f}°（{system.beta_axicon_rad * 1e3:.2f} mrad）"],
        ["L1", f"{g.z_l1:g}", f"f1 = {system.f1_mm:g} mm，通光孔徑 ≥ Ø{np.ceil(g.l1_aperture_mm):.0f} mm"],
        ["傅立葉面", f"{g.z_fourier:g}", f"環半徑 {g.ring_radius_mm:.3f} mm，環寬 ≈ {g.ring_width_mm * 1e3:.0f} µm（可放空間濾波）"],
        ["L2 物鏡", f"{g.z_l2:g}", f"f2 = {system.f2_mm:g} mm，NA ≥ {g.l2_na:.3f}，通光 ≥ Ø{g.l2_aperture_mm:.2f} mm"],
        ["像面", f"{g.z_image:g}", f"M = 1/{1 / system.magnification:g}，w' = {system.w_image_um:.0f} µm，β' = {np.rad2deg(system.beta_image_rad):.2f}°"],
        ["Bessel 中心斑", "—", f"FWHM {system.core_fwhm_um:.2f} µm，第一暗環直徑 {system.core_diameter_um:.2f} µm"],
        ["同心環", "—", f"徑向週期 π/k_r = {system.ring_period_um:.2f} µm，第一亮環 16% 峰值"],
        ["焦深", f"{g.z_image:g} + {g.dof_lo_mm:.2f}–{g.dof_hi_mm:.2f}", f"DOF(FWHM) ≈ {g.dof_mm:.3f} mm，Z_max = {system.z_max_um / 1e3:.3f} mm"],
        ["改質絲", f"{g.z_image:g} + {g.mod_lo_mm:.2f}–{g.mod_hi_mm:.2f}", f"長 ≈ {g.mod_length_mm:.2f} mm（閥值 {system.threshold_ratio:.0%} I_max）"],
        ["系統總長", "—", f"Axicon → 像面 {g.total_length_mm:g} mm；工作距離（L2 → 像面）{system.f2_mm:g} mm"],
    ]
    table = axt.table(cellText=rows, colLabels=["元件／特性", "z 位置 [mm]", "尺寸參數"], loc="center",
                      cellLoc="left", colLoc="left", colWidths=[0.17, 0.2, 0.63])
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1, 1.75)
    for (r, _c), cell in table.get_celld().items():
        cell.set_edgecolor("0.8")
        if r == 0:
            cell.set_facecolor("#d6eaf8")
            cell.set_text_props(weight="semibold")
    axt.set_title("系統尺寸參數表（由 BesselSystem 自動推導）", fontsize=12)

    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
