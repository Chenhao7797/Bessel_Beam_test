"""視覺化：主圖（四子圖）、沿 Z 演化快照、量化指標圖。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import PowerNorm  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from . import analysis as an  # noqa: E402
from .simulation import SimulationResult  # noqa: E402

CJK_FONTS = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "Noto Sans CJK TC", "Microsoft JhengHei", "DejaVu Sans"]


def setup_style() -> None:
    # 先回到預設值：某些套件（如 rayoptics）匯入時會改寫全域樣式
    matplotlib.rcdefaults()
    plt.rcParams.update({
        "font.sans-serif": CJK_FONTS,
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "axes.grid": False,
    })


C_THRESH = "#e8452c"
C_THEORY = "#2b7bba"
C_ZONE = "#3aa655"


def _sub(r: SimulationResult, img: np.ndarray, half: float) -> tuple[np.ndarray, list[float]]:
    """擷取以中心為準、半寬 half 的子區域，並回傳 imshow extent。"""
    x = r.x
    sel = np.abs(x) <= half
    i0, i1 = np.nonzero(sel)[0][[0, -1]]
    return img[i0:i1 + 1, i0:i1 + 1], [x[i0], x[i1], x[i0], x[i1]]


# ----------------------------------------------------------------------
# 圖一：四子圖主圖
# ----------------------------------------------------------------------
def plot_main(r: SimulationResult, path: Path) -> Path:
    s, m = r.system, r.metrics
    i_max = r.i_xz.max()
    thr = m["threshold_abs"]
    fig, axes = plt.subplots(2, 2, figsize=(16, 12.5))
    (a1, a2), (a3, a4) = axes

    # ---------------- Subplot 1：X–Y 截面 ----------------
    half = 6.5 * s.ring_period_um
    img, ext = _sub(r, r.i_mid / r.i_mid.max(), half)
    im = a1.imshow(img, extent=ext, origin="lower", cmap="inferno", norm=PowerNorm(0.5, 0, 1))
    a1.add_patch(Circle((0, 0), s.core_radius_um, fill=False, ls="--", lw=1.0, ec="cyan"))
    a1.contour(np.linspace(ext[0], ext[1], img.shape[1]), np.linspace(ext[2], ext[3], img.shape[0]),
               img * r.i_mid.max(), levels=[thr], colors=[C_THRESH], linewidths=1.6)
    a1.text(0.02, 0.97, f"z = {r.z_mid / 1e3:.3f} mm（軸上峰值，有效焦深中央）\n"
            f"青色虛線：第一暗環 r₀ = 2.405/k_r = {s.core_radius_um:.2f} µm\n"
            f"紅色實線：改質閥值等強度線（{s.threshold_ratio:.0%} I_max）",
            transform=a1.transAxes, va="top", ha="left", color="w", fontsize=9,
            bbox=dict(fc="black", alpha=0.45, ec="none"))
    a1.set(xlabel="x [µm]", ylabel="y [µm]", title="① X–Y 橫截面光強（γ = 0.5 顯示以凸顯外環）")
    fig.colorbar(im, ax=a1, label="I / I_max", fraction=0.046, pad=0.03)

    # ---------------- Subplot 2：徑向剖面 ----------------
    row = r.i_mid[r.grid_cfg.n // 2]
    sel = np.abs(r.x) <= half
    xs, ys = r.x[sel], row[sel] / row.max()
    xf = np.linspace(-half, half, 3000)
    a2.plot(xs, ys, "k-", lw=1.6, label="ASM 數值模擬")
    a2.plot(xf, an.bessel_j0_squared(xf, 1.0, s.k_r), "--", color=C_THEORY, lw=1.2,
            label=f"理論 J₀²(k_r r)，k_r = k₀ sinβ = {s.k_r:.4f} /µm")
    thr_rel = thr / row.max()
    a2.axhline(thr_rel, color=C_THRESH, ls="--", lw=1.5, label=f"玻璃改質閥值 = {thr_rel:.2f} I₀")
    a2.fill_between(xs, thr_rel, ys, where=ys >= thr_rel, color=C_THRESH, alpha=0.3, label="超過閥值 → 單擊改質")
    fl, fr = m["core_fwhm_left_um"], m["core_fwhm_right_um"]
    a2.annotate("", xy=(fl, 0.5), xytext=(fr, 0.5), arrowprops=dict(arrowstyle="<->", color=C_ZONE, lw=1.8))
    a2.text(fr + 0.8, 0.52, f"FWHM = {m['core_fwhm_sim_um']:.2f} µm\n(理論 {s.core_fwhm_um:.2f} µm)",
            color=C_ZONE, fontsize=10, va="bottom")
    rx, rr = m["first_ring_x_um"], m["first_ring_ratio"]
    a2.annotate(f"第一亮環 {rr:.3f} I₀\n< 閥值（零 HAZ）", xy=(rx, rr), xytext=(rx + 6, rr + 0.25),
                arrowprops=dict(arrowstyle="->", color="0.3"), fontsize=9)
    a2.text(0.02, 0.97, f"擬合 k_r = {m['k_r_fit']:.4f} /µm（R² = {m['fit_r_squared']:.5f}）\n"
            f"環週期 Δr = {m['ring_period_sim_um']:.3f} µm（理論 π/k_r = {s.ring_period_um:.3f} µm）\n"
            f"中心斑直徑（第一暗環）= {s.core_diameter_um:.2f} µm",
            transform=a2.transAxes, va="top", fontsize=9, bbox=dict(fc="white", alpha=0.85, ec="0.8"))
    a2.set(xlabel="x [µm]（y = 0）", ylabel="I / I₀", title="② 徑向光強分佈、FWHM 與改質閥值",
           xlim=(-half, half), ylim=(0, 1.08))
    a2.legend(loc="upper right")

    # ---------------- Subplot 3：X–Z 縱截面 ----------------
    z_mm = r.z_xz / 1e3
    tanb = np.tan(s.beta_medium_rad)
    w = s.w_image_um
    x_half = min(r.z_xz[-1] * tanb + 0.55 * w, r.x[-1])
    selx = np.abs(r.x) <= x_half
    logi = np.log10(np.maximum(r.i_xz[:, selx].T / i_max, 1e-12))
    im3 = a3.imshow(logi, extent=[z_mm[0], z_mm[-1], r.x[selx][0], r.x[selx][-1]], origin="lower",
                    aspect="auto", cmap="magma", vmin=-4.5, vmax=0)
    zz = np.linspace(0, r.z_xz[-1], 400)
    zzm = zz / 1e3
    for sign in (1, -1):
        a3.plot(zzm, sign * zz * tanb, color="cyan", ls="--", lw=1.0)
        a3.plot(zzm, sign * np.abs(w - zz * tanb), color="w", ls=":", lw=1.2)
    a3.axvline(s.z_max_um / 1e3, color="w", ls="-.", lw=1.0)
    a3.axvspan(m["dof_start_mm"], m["dof_end_mm"], ymin=0.47, ymax=0.53, color=C_ZONE, alpha=0.25)
    zm = s.z_max_um / 1e3
    a3.annotate("Axicon 幾何交會區（菱形）\n圓錐波前自干涉", xy=(0.5 * zm, 0.3 * w), xytext=(0.04 * zm, 0.72 * x_half),
                color="w", ha="left", fontsize=9, arrowprops=dict(arrowstyle="->", color="w"))
    a3.annotate("連續無繞射光柱\n（Bessel 長景深區）", xy=(0.55 * zm, 0), xytext=(0.6 * zm, -0.62 * x_half),
                color=C_ZONE, fontsize=10, ha="center", arrowprops=dict(arrowstyle="->", color=C_ZONE))
    a3.text(1.0 * zm + 0.05, 0.86 * x_half, f"Z_max = w'/tanβ = {zm:.2f} mm", color="w", fontsize=9)
    a3.text(2.25 * zm, 0.05 * x_half, "遠場：中空環形光斑\n（半徑 ≈ z·tanβ 線性擴大）", color="w",
            ha="center", fontsize=9, bbox=dict(fc="black", alpha=0.4, ec="none"))
    a3.text(0.01, 0.02, "青色虛線 |x| = z·tanβ ；白點線 |x| = |w' − z·tanβ|",
            transform=a3.transAxes, color="w", fontsize=8)
    a3.set(xlabel="z [mm]", ylabel="x [µm]", title="③ X–Z 縱截面光強（log₁₀ I/I_max）")
    fig.colorbar(im3, ax=a3, label="log₁₀(I / I_max)", fraction=0.046, pad=0.03)

    # ---------------- Subplot 4：軸上強度 ----------------
    za = r.z_axis / 1e3
    a4.plot(za, r.i_axis, "k-", lw=1.6, label="ASM 數值模擬 I(r=0, z)")
    a4.plot(za, s.on_axis_theory(r.z_axis), "--", color=C_THEORY, lw=1.2,
            label="駐相近似 2πk sin²β·z·|E(z tanβ)|²")
    a4.axhline(thr, color=C_THRESH, ls="--", lw=1.5, label=f"改質閥值（{s.threshold_ratio:.0%} I_max）")
    a4.axvspan(m["dof_start_mm"], m["dof_end_mm"], color=C_ZONE, alpha=0.15, label="有效焦深（FWHM）")
    ymax = r.i_axis.max()
    a4.annotate("", xy=(m["dof_start_mm"], 0.5 * ymax), xytext=(m["dof_end_mm"], 0.5 * ymax),
                arrowprops=dict(arrowstyle="<->", color=C_ZONE, lw=1.8))
    a4.text(0.5 * (m["dof_start_mm"] + m["dof_end_mm"]), 0.53 * ymax, f"DOF(FWHM) = {m['dof_fwhm_mm']:.3f} mm",
            ha="center", color=C_ZONE, fontsize=11, weight="semibold")
    a4.annotate("", xy=(m["mod_z_start_mm"], thr), xytext=(m["mod_z_end_mm"], thr),
                arrowprops=dict(arrowstyle="|-|", color=C_THRESH, lw=1.2))
    a4.text(m["mod_z_end_mm"] + 0.03, thr * 1.05, f"改質絲長度 ≈ {m['mod_length_mm']:.3f} mm",
            color=C_THRESH, fontsize=9)
    a4.axvline(zm, color="0.4", ls="-.", lw=1.0)
    a4.text(zm + 0.03, 0.9 * ymax, "Z_max（幾何）", color="0.3", fontsize=9)
    a4.text(0.98, 0.6, f"峰值位置 z = {m['z_mid_mm']:.3f} mm（理論 {m['z_peak_theory_mm']:.3f} mm）\n"
            f"軸上峰值增益 = {m['axial_peak_gain']:.0f} × 入射峰值強度",
            transform=a4.transAxes, ha="right", fontsize=9, bbox=dict(fc="white", alpha=0.85, ec="0.8"))
    a4.set(xlabel="z [mm]", ylabel="I(0, z) / I_in", title="④ 軸上光強分佈（Axial Intensity Profile）",
           xlim=(0, za[-1]), ylim=(0, 1.1 * ymax))
    a4.legend(loc="upper right")

    medium = "空氣" if s.medium_index == 1 else f"介質 n = {s.medium_index}"
    fig.suptitle(
        f"準貝塞爾光束 TGV 加工模擬｜λ = {s.wavelength_um * 1e3:.0f} nm，w₀ = {s.w0_mm} mm，"
        f"Axicon n = {s.axicon_index}、頂角 {s.apex_angle_deg:.1f}°"
        + (f"，4f 縮小 1/{1 / s.magnification:.0f}" if s.use_telescope else "")
        + f"，像空間 β = {np.rad2deg(s.beta_medium_rad):.2f}°（{medium}）",
        fontsize=14, weight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------
# 圖二：沿 Z 的 X–Y 快照
# ----------------------------------------------------------------------
def plot_z_evolution(r: SimulationResult, path: Path) -> Path:
    s = r.system
    tanb = np.tan(s.beta_medium_rad)
    w = s.w_image_um
    n = len(r.z_slices)
    fig, axes = plt.subplots(2, n, figsize=(4.0 * n, 9.4), gridspec_kw={"hspace": 0.35})
    i_ref = r.i_xz.max()
    for j, (z, img) in enumerate(zip(r.z_slices, r.slices)):
        half = min(max(1.25 * w, z * tanb + 0.6 * w), r.x[-1])
        sub, ext = _sub(r, img, half)
        peak = sub.max()
        ax = axes[0, j]
        ax.imshow(sub / peak, extent=ext, origin="lower", cmap="inferno", norm=PowerNorm(0.5, 0, 1),
                  interpolation="antialiased")
        z_ann = r.metrics.get("z_annular_mm", np.inf) * 1e3
        zone = ("Bessel 干涉區" if z < s.z_max_um else
                "過渡區（干涉殘餘 + 外擴環）" if z < z_ann else "遠場（中空環）")
        ax.set_title(f"z = {z / 1e3:.2f} mm（{z / s.z_max_um:.2f} Z_max）\n{zone}", fontsize=10)
        ax.text(0.03, 0.03, f"峰值 = {peak / i_ref:.3f} I_max", transform=ax.transAxes, color="w", fontsize=8)
        ax.set_xlabel("x [µm]")
        if j == 0:
            ax.set_ylabel("y [µm]")

        rr, ir = an.azimuthal_average(img, r.grid_cfg.dx_um)
        b = axes[1, j]
        b.semilogy(rr, np.maximum(ir / i_ref, 1e-7), "k-", lw=0.7)
        b.axhline(s.threshold_ratio, color=C_THRESH, ls="--", lw=1.0)
        b.axvline(z * tanb, color="cyan", ls="--", lw=1.0)
        if z < s.z_max_um:
            b.axvline(w - z * tanb, color=C_ZONE, ls=":", lw=1.2)
        else:
            b.axvline(z * tanb - w, color=C_ZONE, ls=":", lw=1.2)
        b.set(xlim=(0, half), ylim=(1e-6, 2), xlabel="r [µm]")
        if j == 0:
            b.set_ylabel("方位角平均 I(r) / I_max")
    axes[1, 0].legend(["I(r)", "改質閥值", "r = z·tanβ", "r = |w' − z·tanβ|"], loc="upper right", fontsize=8)
    fig.suptitle("沿 Z 傳播之同心環演化：干涉區內環間距固定、包絡收縮；超出 Z_max 後退化為線性擴大的中空環",
                 fontsize=13, weight="semibold")
    fig.subplots_adjust(left=0.04, right=0.99, top=0.88, bottom=0.07, wspace=0.28, hspace=0.32)
    fig.savefig(path)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------
# 圖三：量化指標隨 Z 變化 + 改質絲
# ----------------------------------------------------------------------
def plot_metrics(r: SimulationResult, path: Path) -> Path:
    s, m, st = r.system, r.metrics, r.stats
    z = r.z_stats / 1e3
    zm = s.z_max_um / 1e3
    tanb = np.tan(s.beta_medium_rad)
    w = s.w_image_um
    fig, axes = plt.subplots(2, 2, figsize=(16, 11.5))
    (a, b), (c, d) = axes

    for ax in (a, b, c):
        ax.axvspan(m["dof_start_mm"], m["dof_end_mm"], color=C_ZONE, alpha=0.12)
        ax.axvline(zm, color="0.4", ls="-.", lw=1)

    # (a) 核心 FWHM 與環週期
    a.plot(z, st["core_fwhm"], "o-", ms=3, color="k", label="中心斑 FWHM（模擬）")
    a.axhline(s.core_fwhm_um, color="k", ls="--", lw=1, label=f"FWHM 理論 {s.core_fwhm_um:.3f} µm")
    a.plot(z, st["ring_period"], "s-", ms=3, color=C_THEORY, label="同心環徑向週期（模擬）")
    a.axhline(s.ring_period_um, color=C_THEORY, ls="--", lw=1, label=f"π/k_r = {s.ring_period_um:.3f} µm")
    a.set(xlabel="z [mm]", ylabel="[µm]", title="(a) 干涉區內中心斑與環週期維持恆定（無繞射特性）",
          ylim=(0, 1.6 * s.ring_period_um), xlim=(0, z[-1]))
    a.text(0.02, 0.04, f"焦深內 FWHM = {m['core_fwhm_zone_mean_um']:.3f} ± {m['core_fwhm_zone_std_um']:.3f} µm\n"
           f"焦深內環週期 = {m['ring_period_zone_mean_um']:.3f} ± {m['ring_period_zone_std_um']:.3f} µm",
           transform=a.transAxes, fontsize=9, bbox=dict(fc="white", alpha=0.85, ec="0.8"))
    a.legend(loc="upper right")

    # (b) 外圍包絡與中空環半徑
    zz = np.linspace(0, r.z_stats[-1], 300)
    b.plot(z, st["envelope_radius"], "o-", ms=3, color="k", label="包含 86.5% 功率之包絡半徑")
    b.plot(z, st["peak_ring_radius"], "s-", ms=3, color=C_THRESH, label="最亮處半徑（0 = 中心主斑）")
    b.plot(zz / 1e3, zz * tanb, "--", color=C_THEORY, lw=1, label="幾何 r = z·tanβ")
    b.plot(zz / 1e3, np.abs(w - zz * tanb), ":", color=C_ZONE, lw=1.5, label="幾何 r = |w' − z·tanβ|")
    if np.isfinite(m["z_annular_mm"]):
        b.axvline(m["z_annular_mm"], color=C_THRESH, ls=":", lw=1)
        b.text(m["z_annular_mm"] - 0.03, 0.92 * b.get_ylim()[1] if b.get_ylim()[1] > 0 else 1,
               "中空環成為最亮結構 →", ha="right", fontsize=9, color=C_THRESH)
    b.set(xlabel="z [mm]", ylabel="半徑 [µm]", title="(b) 外圍環包絡先收縮再隨 z 線性擴大（遠場中空環）",
          xlim=(0, z[-1]))
    b.legend(loc="upper left")

    # (c) 截面峰值強度與核心功率比例
    c.semilogy(z, st["plane_peak"], "k-", lw=1.5, label="截面最大強度 / I_in")
    c.semilogy(r.z_axis / 1e3, np.maximum(r.i_axis, 1e-6), color="0.6", lw=1, label="軸上強度 / I_in")
    c.axhline(m["threshold_abs"], color=C_THRESH, ls="--", lw=1.2, label="改質閥值")
    c.set(xlabel="z [mm]", ylabel="強度 / 入射峰值強度", title="(c) 整體強度與中心主斑功率占比隨 z 變化",
          xlim=(0, z[-1]), ylim=(1e-2, 3 * st["plane_peak"].max()))
    c2 = c.twinx()
    c2.plot(z, 100 * st["core_power_fraction"], "-", color=C_THEORY, lw=1.5, label="中心斑功率占比")
    c2.set_ylabel("中心主斑功率占截面總功率 [%]", color=C_THEORY)
    h1, l1 = c.get_legend_handles_labels()
    h2, l2 = c2.get_legend_handles_labels()
    c.legend(h1 + h2, l1 + l2, loc="upper right")

    # (d) 改質絲（X–Z 線性放大）
    half = 4 * s.ring_period_um
    selx = np.abs(r.x) <= half
    zsel = r.z_xz <= 1.4 * s.z_max_um
    data = r.i_xz[np.ix_(zsel, selx)].T / r.i_xz.max()
    ext = [r.z_xz[zsel][0] / 1e3, r.z_xz[zsel][-1] / 1e3, r.x[selx][0], r.x[selx][-1]]
    im = d.imshow(data, extent=ext, origin="lower", aspect="auto", cmap="inferno", norm=PowerNorm(0.5, 0, 1))
    d.contour(r.z_xz[zsel] / 1e3, r.x[selx], data, levels=[s.threshold_ratio], colors=["cyan"], linewidths=1.5)
    d.text(0.02, 0.96, f"青色等值線 = 改質閥值 {s.threshold_ratio:.0%} I_max\n"
           f"改質絲：z = {m['mod_z_start_mm']:.3f}–{m['mod_z_end_mm']:.3f} mm（長 {m['mod_length_mm']:.3f} mm）\n"
           f"最大改質直徑 ≈ {m['mod_max_diameter_um']:.1f} µm；外圍環超閥值："
           f"{'是' if m['mod_ring_exceeds'] else '否（零 HAZ）'}",
           transform=d.transAxes, va="top", color="w", fontsize=9, bbox=dict(fc="black", alpha=0.45, ec="none"))
    d.set(xlabel="z [mm]", ylabel="x [µm]", title="(d) 非線性閥值改質區：僅中心光柱突破閥值")
    fig.colorbar(im, ax=d, label="I / I_max（γ = 0.5）")
    fig.tight_layout(w_pad=3.0)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_all(r: SimulationResult, outdir: Path) -> list[Path]:
    setup_style()
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    if r.system.use_telescope:
        from .layout import plot_layout

        paths.append(plot_layout(r.system, outdir / "fig0_optical_layout.png"))
    return paths + [
        plot_main(r, outdir / "fig1_main_4panel.png"),
        plot_z_evolution(r, outdir / "fig2_z_evolution.png"),
        plot_metrics(r, outdir / "fig3_metrics_vs_z.png"),
    ]


__all__ = ["plot_all", "plot_main", "plot_z_evolution", "plot_metrics", "setup_style"]
