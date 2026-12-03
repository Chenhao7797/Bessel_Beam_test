"""以 Optiland（https://github.com/optiland/optiland）演示並交叉驗證準貝塞爾光束光路。

Optiland 是開源的 Python 光學設計平台，本模組使用：

1. **序列光線追跡（Optic）**：Axicon 錐面直接以內建 ``odd_asphere`` 幾何描述
   （係數 C₁·r¹，C₁ = −tan γ，無需自訂曲面），L1、L2 使用 ``paraxial`` 理想薄透鏡，
   Axicon 玻璃為 ``IdealMaterial(n)``；以原生 ``Optic.draw`` 繪製光路。
2. **純量物理光學**：``optiland.physical_optics.angular_spectrum``（標準角譜法，
   無帶限濾波、無零填充）傳播同一個像空間入射場，與本專案的帶限角譜法比對。

需安裝選用相依套件：``uv sync --extra optiland``。
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .analysis import bessel_j0_squared, fwhm_about_peak  # noqa: E402
from .optics import AngularSpectrumPropagator, Grid, initial_field  # noqa: E402
from .params import BesselSystem  # noqa: E402

try:  # pragma: no cover - 依環境而定
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from optiland.materials import IdealMaterial
        from optiland.optic import Optic
        from optiland.physical_optics import ScalarField, angular_spectrum
except ImportError as exc:  # pragma: no cover
    raise ImportError("需要 Optiland：請執行 `uv sync --extra optiland`") from exc

C_BEAM = "#c0392b"
C_THEORY = "#2b7bba"
C_OURS = "#222222"
C_OL = "#16a085"


def build_optic(system: BesselSystem, axicon_thickness_mm: float = 5.0, aperture_factor: float = 1.5) -> Optic:
    """建立 Optiland 序列模型：物面(∞) → Axicon 平面(stop) → 錐面(odd_asphere) → L1 → L2 → 像面。"""
    if not system.use_telescope:
        raise ValueError("Optiland 示範需要 4f 系統（use_telescope=True）")
    op = Optic()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        op.surfaces.add(index=0, thickness=np.inf)
        op.surfaces.add(index=1, thickness=axicon_thickness_mm, material=IdealMaterial(n=system.axicon_index),
                        is_stop=True, comment="Axicon 平面")
        op.surfaces.add(index=2, surface_type="odd_asphere", radius=np.inf,
                        coefficients=[-np.tan(system.gamma_rad)], thickness=system.f1_mm, comment="Axicon 錐面")
        op.surfaces.add(index=3, surface_type="paraxial", f=system.f1_mm, thickness=system.f1_mm + system.f2_mm,
                        comment="L1")
        op.surfaces.add(index=4, surface_type="paraxial", f=system.f2_mm, thickness=system.f2_mm, comment="L2")
        op.surfaces.add(index=5, comment="像面")
        op.set_aperture("EPD", 2 * aperture_factor * system.w0_mm)
        op.fields.set_type("angle")
        op.fields.add(y=0)
        op.wavelengths.add(value=system.wavelength_um, is_primary=True)
    return op


@dataclass
class OptilandTrace:
    h_in: np.ndarray          # 入射高度 [mm]
    z: np.ndarray             # (n_surf, n_rays) 各面全域 z [mm]
    y: np.ndarray             # (n_surf, n_rays)
    y_img: np.ndarray
    slope_img: np.ndarray

    @property
    def z_cross(self) -> np.ndarray:
        return -self.y_img / self.slope_img


def trace_rays(op: Optic, system: BesselSystem, rel_pupil: np.ndarray) -> OptilandTrace:
    """以 trace_generic 追跡 y 方向光線扇（相對入瞳座標，不可為 0：錐尖）。"""
    rel = np.asarray(rel_pupil, float)
    if np.any(rel == 0):
        raise ValueError("rel_pupil 不可為 0（錐尖）")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rays = op.trace_generic(Hx=0.0, Hy=0.0, Px=np.zeros_like(rel), Py=rel, wavelength=system.wavelength_um)
    sg = op.surfaces
    r_pupil = 0.5 * float(op.aperture.value)
    return OptilandTrace(h_in=rel * r_pupil, z=np.asarray(sg.z), y=np.asarray(sg.y), y_img=np.asarray(rays.y),
                         slope_img=np.asarray(rays.M) / np.asarray(rays.N))


@dataclass
class WaveComparison:
    x_um: np.ndarray
    z_mid_um: float
    row_ours: np.ndarray
    row_optiland: np.ndarray
    img_optiland: np.ndarray
    z_axis_um: np.ndarray
    axis_ours: np.ndarray
    axis_optiland: np.ndarray

    @property
    def max_rel_diff_profile(self) -> float:
        return float(np.max(np.abs(self.row_optiland - self.row_ours)) / self.row_ours.max())

    @property
    def max_rel_diff_axis(self) -> float:
        return float(np.max(np.abs(self.axis_optiland - self.axis_ours)) / self.axis_ours.max())


def compare_wave(system: BesselSystem, n: int = 1536, dx_um: float = 0.5, n_z: int = 41,
                 z_end_factor: float = 1.7) -> WaveComparison:
    """以相同像空間入射場比較 Optiland angular_spectrum 與本專案 ASM（單位統一為 µm）。"""
    grid = Grid(n, dx_um)
    u0 = initial_field(system, grid)
    ours = AngularSpectrumPropagator(u0, dx_um, system.wavelength_um, system.medium_index, support_tol=0)
    field0 = ScalarField(u0, dx=dx_um, wavelength=system.wavelength_um, refractive_index=system.medium_index)

    def ol_field(z_um: float) -> np.ndarray:
        return np.asarray(angular_spectrum(field0, float(z_um)).data)

    c = grid.center
    z_mid = system.z_peak_theory_um
    img = np.abs(ol_field(z_mid)) ** 2
    z_axis = np.linspace(z_end_factor * system.z_max_um / n_z, z_end_factor * system.z_max_um, n_z)
    axis_ol = np.array([np.abs(ol_field(z)[c, c]) ** 2 for z in z_axis])
    axis_ours = np.array([abs(ours.on_axis(z)) ** 2 for z in z_axis])
    return WaveComparison(x_um=grid.x, z_mid_um=z_mid, row_ours=np.abs(ours.center_row(z_mid)) ** 2,
                          row_optiland=img[c], img_optiland=img, z_axis_um=z_axis, axis_ours=axis_ours,
                          axis_optiland=axis_ol)


def plot_optiland_demo(system: BesselSystem, path: Path, n_rays: int = 14, wave: WaveComparison | None = None) -> Path:
    """五格示範圖：(a) Optiland 原生 draw (b) 光線交叉驗證 (c) 橫截面 (d) 2D 截面 (e) 軸上強度。"""
    from matplotlib.colors import PowerNorm

    from .plotting import setup_style

    op = build_optic(system)
    rel = np.concatenate([-np.linspace(1, 0.08, n_rays // 2), np.linspace(0.08, 1, n_rays // 2)])
    tr = trace_rays(op, system, rel)
    wave = wave or compare_wave(system)
    m = system.magnification
    tanb = np.tan(system.beta_image_rad)
    hmax = 0.5 * float(op.aperture.value)

    setup_style()
    fig = plt.figure(figsize=(18, 16.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.78, 1.0, 1.0], hspace=0.33, wspace=0.2)

    # ---------------- (a) Optiland 原生 draw ----------------
    a = fig.add_subplot(gs[0, :])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        op.draw(ax=a, num_rays=n_rays, distribution="line_y", show=False, title="")
    setup_style()  # Optiland 繪圖可能改寫樣式
    a.set_aspect("auto")
    z_img = float(tr.z[-1, 0])
    a.set_xlim(-12, z_img + 8)
    a.set_ylim(-1.6 * hmax, 1.6 * hmax)
    a.set_xlabel("z [mm]（Optiland 全域座標，原點 = Axicon 入射面）")
    a.set_ylabel("y [mm]")
    zc = system.f1_mm + 5.0
    for z, lab, top, ha in ((0, "Axicon：IdealMaterial ＋ odd_asphere 錐面", True, "left"),
                            (zc, f"paraxial  f1 = {system.f1_mm:g} mm", True, "center"),
                            (5.0 + 2 * system.f1_mm, "傅立葉面", False, "right"),
                            (zc + system.f1_mm + system.f2_mm, f"paraxial  f2 = {system.f2_mm:g} mm", True, "right"),
                            (z_img, "像面", False, "right")):
        a.text(z, (1.42 if top else -1.42) * hmax, lab, ha=ha, va="center", fontsize=10,
               bbox=dict(fc="white", ec="0.8", pad=2))
    a.axvline(5.0 + 2 * system.f1_mm, color="0.5", ls=":", lw=1)
    a.set_title("(a) Optiland 原生 Optic.draw：odd_asphere 錐面 Axicon ＋ paraxial 理想透鏡 4f 系統"
                "（真實光線追跡，縱向拉伸顯示）", fontsize=12)

    # ---------------- (b) 光線交叉驗證 ----------------
    b = fig.add_subplot(gs[1, 0])
    pos = tr.h_in > 0
    hh = np.linspace(0, hmax, 100)
    b.plot(hh, m * hh / tanb, "-", color=C_THEORY, lw=1.5, label="近軸解析 z_c = M·h / tanβ'")
    b.plot(tr.h_in[pos], tr.z_cross[pos], "o", color=C_BEAM, ms=6, label="Optiland 真實光線")
    b.axhline(system.z_max_um / 1e3, color="0.4", ls="-.", lw=1)
    b.text(0.02, system.z_max_um / 1e3 + 0.03, "Z_max", fontsize=9)
    err_y = np.max(np.abs(tr.y_img + m * tr.h_in)) * 1e3
    err_s = np.max(np.abs(np.abs(tr.slope_img) / tanb - 1)) * 100
    b.text(0.98, 0.04, f"像高最大偏差 |y_img + M·h| = {err_y:.3f} µm\n像空間 tanβ' 最大相對誤差 = {err_s:.1e} %",
           transform=b.transAxes, ha="right", fontsize=9.5, bbox=dict(fc="white", ec="0.8"))
    b.set(xlabel="入射光線高度 h [mm]", ylabel="與光軸交點 z_c（像面後）[mm]",
          title="(b) Optiland 光線追跡：環帶線焦點與解析解比對")
    b.legend(loc="upper left")

    # ---------------- (c) 橫截面 ----------------
    c = fig.add_subplot(gs[1, 1])
    half = 6 * system.ring_period_um
    sel = np.abs(wave.x_um) <= half
    peak = wave.row_ours.max()
    c.plot(wave.x_um[sel], wave.row_ours[sel] / peak, "-", color=C_OURS, lw=2.2, label="本專案 BL-ASM")
    c.plot(wave.x_um[sel], wave.row_optiland[sel] / peak, "--", color=C_OL, lw=1.6,
           label="Optiland angular_spectrum")
    xf = np.linspace(-half, half, 2000)
    c.plot(xf, bessel_j0_squared(xf, 1.0, system.k_r), ":", color=C_THEORY, lw=1.4, label="理論 J₀²(k_r r)")
    fw = fwhm_about_peak(wave.x_um, wave.row_optiland, len(wave.x_um) // 2)[0]
    c.text(0.02, 0.97, f"z = {wave.z_mid_um / 1e3:.3f} mm\nFWHM：Optiland {fw:.3f} µm／理論 {system.core_fwhm_um:.3f} µm\n"
           f"兩種 ASM 最大差異 = {100 * wave.max_rel_diff_profile:.2e} %", transform=c.transAxes, va="top",
           fontsize=9.5, bbox=dict(fc="white", ec="0.8"))
    c.set(xlabel="x [µm]（y = 0）", ylabel="I / I₀", xlim=(-half, half), ylim=(0, 1.1),
          title="(c) 純量物理光學：橫截面 J₀² 分佈（兩套獨立 ASM 實作）")
    c.legend(loc="upper right")

    # ---------------- (d) 2D 截面 ----------------
    d = fig.add_subplot(gs[2, 0])
    cidx = len(wave.x_um) // 2
    k = int(round(half / (wave.x_um[1] - wave.x_um[0])))
    sub = wave.img_optiland[cidx - k:cidx + k + 1, cidx - k:cidx + k + 1]
    im = d.imshow(sub / sub.max(), extent=[-half, half, -half, half], origin="lower", cmap="viridis",
                  norm=PowerNorm(0.5, 0, 1))
    fig.colorbar(im, ax=d, label="I / I_max（γ = 0.5）", fraction=0.046)
    d.set(xlabel="x [µm]", ylabel="y [µm]", title="(d) Optiland angular_spectrum：X–Y 截面（軸上峰值附近）")

    # ---------------- (e) 軸上強度 ----------------
    e = fig.add_subplot(gs[2, 1])
    zf = np.linspace(0, wave.z_axis_um[-1], 600)
    e.plot(zf / 1e3, system.on_axis_theory(zf), ":", color=C_THEORY, lw=1.4, label="駐相近似")
    e.plot(wave.z_axis_um / 1e3, wave.axis_ours, "-", color=C_OURS, lw=2.0, label="本專案 BL-ASM")
    e.plot(wave.z_axis_um / 1e3, wave.axis_optiland, "s", color=C_OL, ms=5, label="Optiland angular_spectrum")
    e.axvline(system.z_max_um / 1e3, color="0.4", ls="-.", lw=1)
    e.text(0.98, 0.6, f"兩種 ASM 軸上強度最大差異\n= {100 * wave.max_rel_diff_axis:.2e} %（相對峰值）",
           transform=e.transAxes, ha="right", fontsize=9.5, bbox=dict(fc="white", ec="0.8"))
    e.set(xlabel="z [mm]（像面後）", ylabel="I(0, z) / I_in", title="(e) 軸上強度：長景深 Bessel 光柱",
          xlim=(0, wave.z_axis_um[-1] / 1e3))
    e.legend(loc="upper right")

    fig.suptitle("以 Optiland 演示準貝塞爾光束：序列光線追跡 ＋ 純量物理光學交叉驗證", fontsize=15,
                 weight="semibold", y=0.925)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return path
