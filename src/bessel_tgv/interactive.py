"""互動式探索用的即時計算與繪圖（供 notebooks/bessel_interactive.ipynb 使用）。

即時區只用解析／半解析公式（毫秒級），拉桿調整時可流暢更新：

* 橫截面：理想貝塞爾 J₀²(k_r r)，k_r = k₀ sin β'
* 軸上強度：駐相近似 I(0, z) ≈ 2π k sin²β · z · |E_in(z tan β)|²
* 光路：近軸光線追跡（:func:`bessel_tgv.layout.trace_ray`）

需要真實波動光學結果時，再用 :func:`bessel_tgv.simulation.run` 跑完整 ASM。
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from .analysis import bessel_j0_squared
from .layout import compute_geometry, trace_ray
from .params import J0_SQ_HALF, BesselSystem, GridConfig

C_BEAM = "#c0392b"
C_THEORY = "#2b7bba"
C_ZONE = "#f5b041"
C_GLASS = "#a9dfbf"
C_THRESH = "#e8452c"
C_FILAMENT = "#6c3483"

#: J0² 第一亮環峰值（相對中心）
FIRST_RING_RATIO = 0.16225


def make_system(wavelength_um: float = 1.03, w0_mm: float = 2.0, base_angle_deg: float = 0.8,
                f1_mm: float = 200.0, f2_mm: float = 12.5, medium_index: float = 1.0,
                threshold_ratio: float = 0.30, axicon_index: float = 1.45) -> BesselSystem:
    """由拉桿數值建立 BesselSystem（一律使用 4f 系統）。"""
    return BesselSystem(wavelength_um=wavelength_um, w0_mm=w0_mm, axicon_index=axicon_index,
                        axicon_base_angle_deg=base_angle_deg, f1_mm=f1_mm, f2_mm=f2_mm,
                        medium_index=medium_index, threshold_ratio=threshold_ratio)


def summary(system: BesselSystem) -> dict[str, str]:
    """重點數值（字串，已含單位），供表格顯示。"""
    g = compute_geometry(system)
    ring_ok = system.threshold_ratio > FIRST_RING_RATIO
    return {
        "Axicon 頂角": f"{system.apex_angle_deg:.2f}°",
        "Axicon 偏折角 β": f"{np.rad2deg(system.beta_axicon_rad):.3f}°",
        "4f 縮小倍率 M": f"1/{1 / system.magnification:.1f}",
        "像空間圓錐角 β'": f"{np.rad2deg(system.beta_medium_rad):.2f}°",
        "L2 所需 NA": f"{g.l2_na:.3f}",
        "中心斑 FWHM": f"{system.core_fwhm_um:.2f} µm",
        "中心斑直徑（第一暗環）": f"{system.core_diameter_um:.2f} µm",
        "同心環週期": f"{system.ring_period_um:.2f} µm",
        "有效焦深 DOF(FWHM)": f"{g.dof_mm:.3f} mm",
        "Z_max（幾何）": f"{system.z_max_um / 1e3:.3f} mm",
        "改質絲長度": f"{g.mod_length_mm:.3f} mm",
        "外圍環是否超閥值": "否（零 HAZ）" if ring_ok else "是（閥值 < 16.2%，外環也會改質）",
        "深寬比（改質絲長／FWHM）": f"{g.mod_length_mm * 1e3 / system.core_fwhm_um:.0f} : 1",
        "系統總長（Axicon → 像面）": f"{g.total_length_mm:g} mm",
    }


def quick_figure(system: BesselSystem, figsize=(15, 9.5)):
    """即時四格圖：(a) 像空間光線與 Bessel 區 (b) 橫截面 J₀² (c) 軸上強度 (d) 重點數值。"""
    from .plotting import setup_style

    setup_style()
    g = compute_geometry(system)
    tanbm = np.tan(system.beta_medium_rad)
    w = system.w_image_um
    zmax_mm = system.z_max_um / 1e3
    fig, axes = plt.subplots(2, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.15, 1.0]})
    (a, b), (c, d) = axes

    # (a) 像空間光線
    zi = np.linspace(-0.15 * zmax_mm, 2.0 * zmax_mm, 200)
    for frac in (0.25, 0.5, 0.75, 1.0, 1.25):
        alpha = 0.25 + 0.7 * np.exp(-2 * frac**2)
        for sign in (1, -1):
            _, ys, u = trace_ray(system, sign * frac * system.w0_mm)
            a.plot(zi, (ys[-1] + u * zi) * 1e3, color=C_BEAM, lw=0.9, alpha=alpha)
    zz = np.linspace(0, system.z_max_um, 200)
    half = np.minimum(zz * tanbm, w - zz * tanbm)
    a.fill_between(zz / 1e3, -half, half, color=C_ZONE, alpha=0.35, lw=0, label="幾何干涉區")
    a.axvspan(g.dof_lo_mm, g.dof_hi_mm, color=C_GLASS, alpha=0.35, label=f"DOF ≈ {g.dof_mm:.3f} mm")
    a.plot([g.mod_lo_mm, g.mod_hi_mm], [0, 0], color=C_FILAMENT, lw=4, solid_capstyle="butt",
           label=f"改質絲 ≈ {g.mod_length_mm:.3f} mm")
    a.axvline(zmax_mm, color="0.4", ls="-.", lw=1)
    a.set(xlim=(zi[0], zi[-1]), ylim=(-1.3 * w, 1.3 * w), xlabel="像面後距離 z' [mm]", ylabel="x [µm]",
          title=f"(a) 像空間：β' = {np.rad2deg(system.beta_medium_rad):.2f}°，Z_max = {zmax_mm:.3f} mm")
    a.legend(loc="upper right", fontsize=8.5)

    # (b) 橫截面 J0²
    half_x = 6.5 * system.ring_period_um
    x = np.linspace(-half_x, half_x, 2001)
    i = bessel_j0_squared(x, 1.0, system.k_r)
    b.plot(x, i, "k-", lw=1.6, label="J₀²(k_r r)")
    b.axhline(system.threshold_ratio, color=C_THRESH, ls="--", lw=1.4, label=f"改質閥值 {system.threshold_ratio:.0%}")
    b.fill_between(x, system.threshold_ratio, i, where=i >= system.threshold_ratio, color=C_THRESH, alpha=0.3)
    xh = J0_SQ_HALF / system.k_r
    b.annotate("", xy=(-xh, 0.5), xytext=(xh, 0.5), arrowprops=dict(arrowstyle="<->", color="#1e8449", lw=1.6))
    b.text(xh + 0.4, 0.53, f"FWHM {system.core_fwhm_um:.2f} µm", color="#1e8449", fontsize=10)
    b.set(xlim=(-half_x, half_x), ylim=(0, 1.08), xlabel="r [µm]", ylabel="I / I₀",
          title=f"(b) 橫截面：k_r = {system.k_r:.4f} /µm，環週期 {system.ring_period_um:.2f} µm")
    b.legend(loc="upper right", fontsize=8.5)

    # (c) 軸上強度
    z = np.linspace(0, 2.2 * system.z_max_um, 1500)
    ia = system.on_axis_theory(z)
    c.plot(z / 1e3, ia, "k-", lw=1.6, label="駐相近似")
    c.axhline(system.threshold_ratio * ia.max(), color=C_THRESH, ls="--", lw=1.4, label="改質閥值")
    c.axvspan(g.dof_lo_mm, g.dof_hi_mm, color=C_GLASS, alpha=0.35, label="DOF(FWHM)")
    c.axvline(zmax_mm, color="0.4", ls="-.", lw=1)
    c.set(xlim=(0, z[-1] / 1e3), ylim=(0, 1.1 * ia.max()), xlabel="z' [mm]", ylabel="I(0, z) / I_in",
          title=f"(c) 軸上強度：峰值增益 ≈ {ia.max():.0f}×")
    c.legend(loc="upper right", fontsize=8.5)

    # (d) 數值表
    d.axis("off")
    rows = list(summary(system).items())
    tbl = d.table(cellText=[[k, v] for k, v in rows], colLabels=["項目", "數值"], bbox=[0, 0, 1, 0.94],
                  cellLoc="left", colLoc="left", colWidths=[0.55, 0.45])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    for (r_, _c), cell in tbl.get_celld().items():
        cell.set_edgecolor("0.8")
        if r_ == 0:
            cell.set_facecolor("#d6eaf8")
    d.set_title("(d) 重點數值", fontsize=12)
    fig.tight_layout()
    return fig


def auto_grid(system: BesselSystem, quality: str = "fast") -> GridConfig:
    """依系統尺寸自動挑選 ASM 網格，保證通過 :meth:`GridConfig.check_sampling`。

    * dx：不超過 0.5 µm，且中心斑 FWHM 至少 5（fast）／7（fine）個取樣點
    * n：視窗需涵蓋遠場環外緣（/0.9 安全係數）與 3w'，取 512 的倍數
    * fast：z 終點 2.2 Z_max、較少 z 取樣；fine：2.5 Z_max、較密 z 取樣
    """
    if quality not in ("fast", "fine"):
        raise ValueError("quality 必須是 'fast' 或 'fine'")
    fast = quality == "fast"
    dx = min(0.5, system.core_fwhm_um / (5.2 if fast else 7.0))
    z_end = 2.2 if fast else 2.5
    outer = z_end * system.z_max_um * np.tan(system.beta_medium_rad) + 0.5 * system.w_image_um
    half = max(outer / 0.88, 2.6 * system.w_image_um)
    n = int(np.ceil(2 * half / dx / 512) * 512)
    if fast:
        return GridConfig(n=n, dx_um=dx, z_end_factor=z_end, n_z=161, n_z_axis=801,
                          slice_factors=(0.3, 0.6, 1.2, 2.1))
    return GridConfig(n=n, dx_um=dx, z_end_factor=z_end, n_z=321, n_z_axis=1601,
                      slice_factors=(0.2, 0.5, 0.85, 1.2, 2.0, 2.4))


def figure_to_png(fig, dpi: int = 90) -> bytes:
    """把 matplotlib Figure 轉成 PNG 位元組並關閉（供 ipywidgets.Image 即時更新用）。"""
    import io

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()
