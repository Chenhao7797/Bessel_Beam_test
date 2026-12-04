"""以 Optiland 為計算核心的互動式探索（供 notebooks/optiland_interactive.ipynb 使用）。

三個部分全部由 Optiland 計算：

1. **光路**：:func:`bessel_tgv.optiland_demo.build_optic` 建立序列模型，``Optic.draw`` 繪圖、
   ``Optic.info`` 產生處方表、``trace_generic`` 驗證環帶線焦點（毫秒級，可隨拉桿即時更新）。
2. **幾何光線分佈**：以 ``trace_generic`` 追跡整個入瞳（極座標網格，依高斯強度加權），
   再沿真實出射方向傳播到任意 z，得到「光線光學」預測的橫截面分佈。
3. **波動光學**：``optiland.physical_optics.angular_spectrum`` 傳播像空間入射場，
   產生 X–Z 縱截面、軸上強度與任意 z 的 X–Y 截面，並與幾何光線結果並排比較。
"""

from __future__ import annotations

import contextlib
import html
import io
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm

from .analysis import bessel_j0_squared
from .interactive import auto_grid
from .optics import Grid, initial_field
from .optiland_demo import C_BEAM, C_OL, C_THEORY, build_optic, trace_rays
from .params import BesselSystem

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from optiland.physical_optics import ScalarField, angular_spectrum


# --------------------------------------------------------------------------- 光路


def prescription_text(system: BesselSystem) -> str:
    """Optiland ``Optic.info()`` 的處方表文字。"""
    op = build_optic(system)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        op.info()
    return buf.getvalue().rstrip()


def prescription_html(system: BesselSystem) -> str:
    return ("<pre style='font-size:12px;line-height:1.25;margin:0'>"
            f"{html.escape(prescription_text(system))}</pre>")


def layout_figure(system: BesselSystem, n_rays: int = 14, figsize=(15, 8.5)):
    """(a) Optiland 原生 Optic.draw (b) 光線交叉點與解析解 (c) 像空間放大圖。"""
    from .plotting import setup_style

    op = build_optic(system)
    rel = np.concatenate([-np.linspace(1, 0.08, n_rays // 2), np.linspace(0.08, 1, n_rays // 2)])
    tr = trace_rays(op, system, rel)
    m = system.magnification
    tanb = np.tan(system.beta_image_rad)
    hmax = 0.5 * float(op.aperture.value)
    z_img = float(tr.z[-1, 0])

    setup_style()
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.38, wspace=0.22)

    a = fig.add_subplot(gs[0, :])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        op.draw(ax=a, num_rays=n_rays, distribution="line_y", show=False, title="")
    setup_style()
    a.set_aspect("auto")
    a.set_xlim(-0.03 * z_img, 1.03 * z_img)
    a.set_ylim(-1.5 * hmax, 1.5 * hmax)
    a.set(xlabel="z [mm]（Optiland 全域座標，原點 = Axicon 入射面）", ylabel="y [mm]")
    a.set_title(f"(a) Optiland Optic.draw：Axicon（γ = {np.rad2deg(system.gamma_rad):.2f}°） → "
                f"L1（f1 = {system.f1_mm:g} mm） → L2（f2 = {system.f2_mm:g} mm） → 像面，總長 {z_img:.1f} mm",
                fontsize=12)

    b = fig.add_subplot(gs[1, 0])
    pos = tr.h_in > 0
    hh = np.linspace(0, hmax, 100)
    b.plot(hh, m * hh / tanb, "-", color=C_THEORY, lw=1.5, label="近軸解析 z_c = M·h / tanβ'")
    b.plot(tr.h_in[pos], tr.z_cross[pos], "o", color=C_BEAM, ms=6, label="Optiland 真實光線")
    zmax_air = system.w_image_um / tanb / 1e3  # Optiland 模型像空間為空氣
    b.axhline(zmax_air, color="0.4", ls="-.", lw=1)
    b.axvline(system.w0_mm, color="0.6", ls=":", lw=1)
    b.text(system.w0_mm, 0.6, " w₀", transform=b.get_xaxis_transform(), fontsize=9, color="0.4")
    err = np.max(np.abs(tr.z_cross[pos] - m * tr.h_in[pos] / tanb)) * 1e3
    b.text(0.98, 0.04, f"交點最大偏差 = {err:.3f} µm", transform=b.transAxes, ha="right", fontsize=9.5,
           bbox=dict(fc="white", ec="0.8"))
    b.set(xlabel="入射光線高度 h [mm]", ylabel="與光軸交點 z_c（像面後）[mm]",
          title="(b) 環帶線焦點（空氣中）：Optiland 光線追跡 vs 解析解")
    b.legend(loc="upper left", fontsize=9)

    c = fig.add_subplot(gs[1, 1])
    zmax = zmax_air
    zi = np.linspace(-0.1 * zmax, 1.8 * zmax, 50)
    for k, h in enumerate(tr.h_in):
        alpha = 0.3 + 0.6 * np.exp(-2 * (h / system.w0_mm) ** 2)
        c.plot(zi, (tr.y_img[k] + tr.slope_img[k] * zi) * 1e3, color=C_BEAM, lw=0.9, alpha=alpha)
    c.axvline(zmax, color="0.4", ls="-.", lw=1)
    c.text(zmax, 0.97, " Z_max", transform=c.get_xaxis_transform(), va="top", fontsize=9)
    w = system.w_image_um
    c.set(xlim=(zi[0], zi[-1]), ylim=(-1.6 * w, 1.6 * w), xlabel="像面後距離 z' [mm]", ylabel="y [µm]",
          title=f"(c) 像空間光線（Optiland，空氣中）：β' = {np.rad2deg(system.beta_image_rad):.2f}°")
    return fig


# --------------------------------------------------------------------------- 幾何光線


@dataclass
class RayBundle:
    """像面上的光線束（mm、方向斜率），依入射高斯強度加權。"""

    x: np.ndarray
    y: np.ndarray
    tx: np.ndarray
    ty: np.ndarray
    weight: np.ndarray
    medium_index: float

    def at(self, z_um: float) -> tuple[np.ndarray, np.ndarray]:
        """傳播到像面後 z（µm，介質內）的光線位置 [µm]。

        Optiland 模型在空氣中追跡；介質中依 Snell 定律把斜率換成介質內斜率。
        """
        s = np.hypot(self.tx, self.ty)
        sin_air = s / np.sqrt(1 + s**2)
        sin_med = sin_air / self.medium_index
        scale = np.where(s > 0, sin_med / np.sqrt(1 - sin_med**2) / np.where(s > 0, s, 1), 1.0)
        return self.x * 1e3 + self.tx * scale * z_um, self.y * 1e3 + self.ty * scale * z_um


def trace_bundle(system: BesselSystem, n_rays: int = 200_000, seed: int = 0) -> RayBundle:
    """以 Optiland 追跡整個入瞳（均勻隨機取樣，避開錐尖），權重 = 入射高斯強度 exp(−2h²/w₀²)。"""
    op = build_optic(system)
    r_pupil = 0.5 * float(op.aperture.value)
    rng = np.random.default_rng(seed)
    rel = np.sqrt(rng.uniform(1e-6, 1.0, n_rays))
    phi = rng.uniform(0, 2 * np.pi, n_rays)
    px, py = rel * np.cos(phi), rel * np.sin(phi)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rays = op.trace_generic(Hx=0.0, Hy=0.0, Px=px, Py=py, wavelength=system.wavelength_um)
    n_ = np.asarray(rays.N)
    h = rel * r_pupil
    return RayBundle(x=np.asarray(rays.x), y=np.asarray(rays.y), tx=np.asarray(rays.L) / n_,
                     ty=np.asarray(rays.M) / n_, weight=np.exp(-2 * (h / system.w0_mm) ** 2),
                     medium_index=system.medium_index)


def ray_irradiance(bundle: RayBundle, z_um: float, half_um: float, bins: int = 161) -> np.ndarray:
    """幾何光線在 z 的加權 2D 直方圖（≈ 光線光學照度），已正規化為最大值 1。"""
    x, y = bundle.at(z_um)
    hist, _, _ = np.histogram2d(y, x, bins=bins, range=[[-half_um, half_um]] * 2, weights=bundle.weight)
    return hist / hist.max() if hist.max() > 0 else hist


# --------------------------------------------------------------------------- 波動光學


@dataclass
class OptilandWave:
    """Optiland angular_spectrum 的計算結果（µm）。"""

    system: BesselSystem
    x_um: np.ndarray
    field0: ScalarField
    z_um: np.ndarray
    xz: np.ndarray          # (n_z, n_x_crop) 中心列強度
    x_crop_um: np.ndarray
    axis: np.ndarray        # 軸上強度（相對入射峰值）
    elapsed_s: float

    def xy(self, z_um: float, half_um: float) -> tuple[np.ndarray, np.ndarray]:
        """任意 z 的 X–Y 強度截面（裁切到 ±half_um），回傳 (座標, 影像)。"""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = np.asarray(angular_spectrum(self.field0, float(z_um)).data) if z_um > 0 else \
                np.asarray(self.field0.data)
        c = len(self.x_um) // 2
        k = int(min(c - 1, round(half_um / (self.x_um[1] - self.x_um[0]))))
        return self.x_um[c - k:c + k + 1], np.abs(data[c - k:c + k + 1, c - k:c + k + 1]) ** 2


def compute_wave(system: BesselSystem, quality: str = "fast", n_z: int | None = None,
                 progress: Callable[[float], None] | None = None) -> OptilandWave:
    """以 Optiland angular_spectrum 逐 z 傳播，建立 X–Z 縱截面與軸上強度。"""
    t0 = time.perf_counter()
    cfg = auto_grid(system, quality)
    n_z = n_z or (70 if quality == "fast" else 140)
    grid = Grid(cfg.n, cfg.dx_um)
    u0 = initial_field(system, grid)
    field0 = ScalarField(u0, dx=cfg.dx_um, wavelength=system.wavelength_um, refractive_index=system.medium_index)
    z = np.linspace(0, cfg.z_end_factor * system.z_max_um, n_z)
    c = grid.center
    half = min(0.5 * cfg.n * cfg.dx_um, 1.3 * system.w_image_um + system.z_max_um * cfg.z_end_factor *
               np.tan(system.beta_medium_rad) * 0.3)
    k = int(min(c - 1, round(half / cfg.dx_um)))
    rows = np.empty((n_z, 2 * k + 1))
    for i, zi in enumerate(z):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = np.asarray(angular_spectrum(field0, float(zi)).data) if zi > 0 else u0
        rows[i] = np.abs(data[c, c - k:c + k + 1]) ** 2
        if progress:
            progress((i + 1) / n_z)
    return OptilandWave(system=system, x_um=grid.x, field0=field0, z_um=z, xz=rows,
                        x_crop_um=grid.x[c - k:c + k + 1], axis=rows[:, k].copy(),
                        elapsed_s=time.perf_counter() - t0)


# --------------------------------------------------------------------------- 比較圖


def view_half_um(system: BesselSystem, view: str) -> float:
    """XY 視野半寬：'core' = ±8 個環週期；'full' = ±1.3 w'。"""
    if view not in ("core", "full"):
        raise ValueError("view 必須是 'core' 或 'full'")
    return 8 * system.ring_period_um if view == "core" else 1.3 * system.w_image_um


def compare_figure(wave: OptilandWave, bundle: RayBundle, z_um: float, view: str = "core", figsize=(16, 10)):
    """上排：幾何光線 X–Y｜Optiland ASM X–Y｜橫截面；下排：X–Z 縱截面（含目前 z）｜軸上強度。"""
    from .plotting import setup_style

    s = wave.system
    half = view_half_um(s, view)
    zmax = s.z_max_um
    setup_style()
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.9], hspace=0.32, wspace=0.28)
    ext = [-half, half, -half, half]

    a = fig.add_subplot(gs[0, 0])
    a.imshow(ray_irradiance(bundle, z_um, half), extent=ext, origin="lower", cmap="magma",
             norm=PowerNorm(0.4, 0, 1))
    a.set(xlabel="x [µm]", ylabel="y [µm]", title=f"(a) 幾何光線（Optiland trace）\nz' = {z_um / 1e3:.3f} mm")

    b = fig.add_subplot(gs[0, 1])
    x, img = wave.xy(z_um, half)
    b.imshow(img / img.max(), extent=[x[0], x[-1], x[0], x[-1]], origin="lower", cmap="viridis",
             norm=PowerNorm(0.5, 0, 1))
    b.set(xlabel="x [µm]", ylabel="y [µm]", title=f"(b) 波動光學（Optiland angular_spectrum）\nz' = {z_um / 1e3:.3f} mm")

    c = fig.add_subplot(gs[0, 2])
    row = img[len(x) // 2]
    c.plot(x, row / row.max(), "-", color=C_OL, lw=1.8, label="Optiland ASM")
    if z_um < zmax:
        c.plot(x, bessel_j0_squared(x, 1.0, s.k_r), ":", color=C_THEORY, lw=1.4, label="理論 J₀²")
        c.axhline(s.threshold_ratio, color="#e8452c", ls="--", lw=1.2, label=f"閥值 {s.threshold_ratio:.0%}")
    peak_ratio = row.max() / wave.axis.max()
    c.text(0.02, 0.97, f"本截面峰值 = 軸上最大值的 {peak_ratio:.1%}", transform=c.transAxes, va="top",
           fontsize=9, bbox=dict(fc="white", ec="0.8"))
    c.set(xlim=(-half, half), ylim=(0, 1.1), xlabel="x [µm]（y = 0）", ylabel="I / I_max",
          title=f"(c) 橫截面（{'Bessel 區' if z_um < zmax else '超過 Z_max：環形光束'}）")
    c.legend(loc="upper right", fontsize=8.5)

    d = fig.add_subplot(gs[1, :2])
    xz = wave.xz / wave.xz.max()
    d.imshow(xz.T, extent=[0, wave.z_um[-1] / 1e3, wave.x_crop_um[0], wave.x_crop_um[-1]], origin="lower",
             aspect="auto", cmap="inferno", norm=PowerNorm(0.4, 0, 1))
    d.axvline(z_um / 1e3, color="cyan", lw=1.5, ls="--")
    d.axvline(zmax / 1e3, color="white", lw=1, ls="-.")
    d.text(zmax / 1e3, wave.x_crop_um[-1] * 0.9, " Z_max", color="white", fontsize=9, va="top")
    d.set(xlabel="z' [mm]", ylabel="x [µm]", title="(d) X–Z 縱截面（Optiland angular_spectrum，虛線 = 目前 z）")

    e = fig.add_subplot(gs[1, 2])
    zf = np.linspace(0, wave.z_um[-1], 600)
    e.plot(zf / 1e3, s.on_axis_theory(zf), ":", color=C_THEORY, lw=1.4, label="駐相近似")
    e.plot(wave.z_um / 1e3, wave.axis, "-", color=C_OL, lw=1.8, label="Optiland ASM")
    e.axvline(z_um / 1e3, color="cyan", lw=1.5, ls="--")
    e.axhline(s.threshold_ratio * wave.axis.max(), color="#e8452c", ls="--", lw=1.2, label="改質閥值")
    e.set(xlim=(0, wave.z_um[-1] / 1e3), ylim=(0, 1.15 * wave.axis.max()), xlabel="z' [mm]",
          ylabel="I(0, z) / I_in", title="(e) 軸上強度")
    e.legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Optiland：幾何光線 vs 波動光學（同一個 Axicon + 4f 模型）", fontsize=14, weight="semibold")
    return fig
