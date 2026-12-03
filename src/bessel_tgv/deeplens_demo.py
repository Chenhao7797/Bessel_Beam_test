"""以 DeepLens（https://github.com/vccimaging/deeplens）演示並交叉驗證準貝塞爾光束光路。

DeepLens 是以 PyTorch 實作的可微分光學模擬器，本模組使用它的兩個部分：

1. **幾何光學（GeoLens）**：DeepLens 沒有內建 Axicon，因此繼承 ``Surface`` 自訂
   :class:`AxiconSurface`（sag z = −tan γ · r，解析法向量），搭配 DeepLens 的
   ``Plane``（Axicon 平面入射面）與理想薄透鏡 ``ThinLens``（L1、L2）組成 4f 系統，
   以向量 Snell 定律做真實光線追跡，並用原生 ``draw_lens_2d`` / ``draw_ray_2d`` 繪圖。
2. **波動光學**：以 DeepLens 的 ``BandLimitedASM``（與本專案自寫 ASM 完全獨立的實作，
   含零填充）傳播同一個像空間入射場，與本專案的帶限角譜法、J₀² 理論比對。

需安裝選用相依套件（僅支援 Python 3.12）：``uv sync --extra deeplens``。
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
        import torch
        from deeplens import GeoLens
        from deeplens.geometric_surface import Plane, ThinLens
        from deeplens.geometric_surface.base_surface import Surface
        from deeplens.light.ray import Ray
        from deeplens.light.wave import BandLimitedASM
except ImportError as exc:  # pragma: no cover
    raise ImportError("需要 DeepLens：請執行 `uv sync --extra deeplens`") from exc

C_BEAM = "#c0392b"
C_THEORY = "#2b7bba"
C_OURS = "#222222"
C_DL = "#e67e22"


class AxiconSurface(Surface):
    """錐面（Axicon 出射面）：sag z(r) = −tan γ · r，頂點朝 +z。

    法向量由解析導數 ∂z/∂x = −tan γ · x / r 提供；r = 0（錐尖）以極小值正則化。
    """

    def __init__(self, r, d_next, tan_gamma, mat2="air", device="cpu"):
        super().__init__(r=r, d_next=d_next, mat2=mat2, device=device)
        self.tan_gamma = float(tan_gamma)

    def _sag(self, x, y):
        return -self.tan_gamma * torch.sqrt(x**2 + y**2 + 1e-18)

    def _dfdxy(self, x, y):
        rr = torch.sqrt(x**2 + y**2 + 1e-18)
        return -self.tan_gamma * x / rr, -self.tan_gamma * y / rr

    def max_height(self):
        return self.r


def build_geolens(system: BesselSystem, axicon_thickness_mm: float = 5.0, aperture_factor: float = 1.5):
    """建立 DeepLens GeoLens：Plane(玻璃) → AxiconSurface → ThinLens(f1) → ThinLens(f2) → 像面（sensor）。

    Axicon 材料以 ``"n/V"`` 行內寫法指定，V 取 1e6（等效無色散），使工作波長下 n 精確等於設定值。
    座標原點為 Axicon 平面入射面；錐面頂點位於 z = axicon_thickness_mm。
    """
    if not system.use_telescope:
        raise ValueError("DeepLens 示範需要 4f 系統（use_telescope=True）")
    torch.set_default_dtype(torch.float64)
    r0 = 1.05 * aperture_factor * system.w0_mm
    lens = GeoLens(dtype=torch.float64, primary_wvln=system.wavelength_um)
    lens.surfaces = [
        Plane(r=r0, d_next=axicon_thickness_mm, mat2=f"{system.axicon_index}/1e6"),
        AxiconSurface(r=r0, d_next=system.f1_mm, tan_gamma=np.tan(system.gamma_rad)),
        ThinLens(r=r0, d_next=system.f1_mm + system.f2_mm, f=system.f1_mm),
        ThinLens(r=0.6 * r0, d_next=system.f2_mm, f=system.f2_mm),
    ]
    lens.r_sensor = 0.4
    lens.to("cpu")
    return lens


@dataclass
class DeepLensTrace:
    h_in: np.ndarray            # 入射高度 [mm]
    path_z: np.ndarray          # (n_rays, n_points) 全域 z [mm]（原點 = Axicon 入射面）
    path_x: np.ndarray          # (n_rays, n_points) x [mm]
    x_img: np.ndarray           # 像面高度 [mm]
    slope_img: np.ndarray       # 像空間斜率 dx/dz
    z_image: float              # 像面全域 z [mm]

    @property
    def z_cross(self) -> np.ndarray:
        """與光軸交點（相對像面）[mm]。"""
        return -self.x_img / self.slope_img


def trace_rays(lens, system: BesselSystem, heights_mm: np.ndarray) -> DeepLensTrace:
    """在 x–z（sagittal）平面追跡平行入射光線（入射高度不可為 0：錐尖）。"""
    h = torch.as_tensor(np.asarray(heights_mm, float))
    if torch.any(h == 0):
        raise ValueError("入射高度不可為 0（錐尖）")
    o = torch.stack([h, torch.zeros_like(h), torch.full_like(h, -1.0)], dim=-1)
    d = torch.tensor([[0.0, 0.0, 1.0]]).repeat(len(h), 1)
    ray = Ray(o, d, wvln=system.wavelength_um)
    with torch.no_grad():
        ray_out, record = lens.trace2sensor(ray, record=True)
    path = torch.stack(record, dim=-2).numpy()  # (n_rays, n_points, 3)
    dirs = ray_out.d.numpy()
    return DeepLensTrace(h_in=h.numpy(), path_z=path[..., 2], path_x=path[..., 0],
                         x_img=ray_out.o[:, 0].numpy(), slope_img=dirs[:, 0] / dirs[:, 2],
                         z_image=float(lens.d_sensor))


@dataclass
class WaveComparison:
    x_um: np.ndarray
    z_mid_um: float
    row_ours: np.ndarray        # 本專案 ASM，y = 0 剖面（相對入射峰值強度）
    row_deeplens: np.ndarray    # DeepLens BandLimitedASM
    img_deeplens: np.ndarray    # DeepLens 於 z_mid 的 2D 強度
    z_axis_um: np.ndarray
    axis_ours: np.ndarray
    axis_deeplens: np.ndarray

    @property
    def max_rel_diff_profile(self) -> float:
        return float(np.max(np.abs(self.row_deeplens - self.row_ours)) / self.row_ours.max())

    @property
    def max_rel_diff_axis(self) -> float:
        return float(np.max(np.abs(self.axis_deeplens - self.axis_ours)) / self.axis_ours.max())


def compare_wave(system: BesselSystem, n: int = 1536, dx_um: float = 0.5, n_z: int = 41,
                 z_end_factor: float = 1.7) -> WaveComparison:
    """以相同像空間入射場，比較 DeepLens BandLimitedASM 與本專案 ASM。"""
    grid = Grid(n, dx_um)
    u0 = initial_field(system, grid)
    ours = AngularSpectrumPropagator(u0, dx_um, system.wavelength_um, system.medium_index, support_tol=0)
    u0_t = torch.as_tensor(u0)
    ps_mm = dx_um * 1e-3

    def dl_field(z_um: float) -> np.ndarray:
        with torch.no_grad():
            u = BandLimitedASM(u0_t, z_um * 1e-3, system.wavelength_um, ps_mm, n=system.medium_index,
                               padding=True)
        return u.numpy()

    z_mid = system.z_peak_theory_um
    c = grid.center
    img_dl = np.abs(dl_field(z_mid)) ** 2
    row_ours = np.abs(ours.center_row(z_mid)) ** 2
    z_axis = np.linspace(z_end_factor * system.z_max_um / n_z, z_end_factor * system.z_max_um, n_z)
    axis_dl = np.array([np.abs(dl_field(z)[c, c]) ** 2 for z in z_axis])
    axis_ours = np.array([abs(ours.on_axis(z)) ** 2 for z in z_axis])
    return WaveComparison(x_um=grid.x, z_mid_um=z_mid, row_ours=row_ours, row_deeplens=img_dl[c],
                          img_deeplens=img_dl, z_axis_um=z_axis, axis_ours=axis_ours, axis_deeplens=axis_dl)


def plot_deeplens_demo(system: BesselSystem, path: Path, n_rays: int = 14, wave: WaveComparison | None = None) -> Path:
    """五格示範圖：(a) DeepLens 原生光路 (b) 光線交叉驗證 (c) 橫截面 (d) 2D 截面 (e) 軸上強度。"""
    from matplotlib.colors import PowerNorm

    from .plotting import setup_style

    setup_style()
    lens = build_geolens(system)
    hmax = 1.5 * system.w0_mm
    heights = np.concatenate([-np.linspace(hmax, 0.08 * hmax, n_rays // 2), np.linspace(0.08 * hmax, hmax, n_rays // 2)])
    tr = trace_rays(lens, system, heights)
    wave = wave or compare_wave(system)
    m = system.magnification
    tanb = np.tan(system.beta_image_rad)

    fig = plt.figure(figsize=(18, 16.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.78, 1.0, 1.0], hspace=0.33, wspace=0.2)

    # ---------------- (a) DeepLens 原生 layout ----------------
    a = fig.add_subplot(gs[0, :])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lens.draw_lens_2d(ax=a, fig=fig, color="k")
        lens.draw_ray_2d([torch.as_tensor(np.stack([tr.path_x[:, k], np.zeros(len(heights)), tr.path_z[:, k]], -1))
                          for k in range(tr.path_z.shape[1])], ax=a, fig=fig, color=C_BEAM)
    a.set_aspect("auto")
    a.set_xlim(-8, tr.z_image + 6)
    a.set_ylim(-1.6 * hmax, 1.6 * hmax)
    a.set_yticks(np.arange(-np.floor(hmax), np.floor(hmax) + 1))
    a.minorticks_off()
    a.set_xlabel("z [mm]（DeepLens 全域座標，原點 = Axicon 入射面）")
    a.set_ylabel("x [mm]")
    zc = lens.surf_d(1).item()
    # 標籤上下交錯，避免右側三個元件擠在一起
    for z, lab, top, ha in ((0, "Plane(玻璃) + AxiconSurface", True, "left"),
                            (zc + system.f1_mm, f"ThinLens  f1 = {system.f1_mm:g} mm", True, "center"),
                            (zc + 2 * system.f1_mm, "傅立葉面", False, "right"),
                            (zc + 2 * system.f1_mm + system.f2_mm, f"ThinLens  f2 = {system.f2_mm:g} mm", True, "right"),
                            (tr.z_image, "像面（sensor）", False, "right")):
        a.text(z, (1.45 if top else -1.45) * hmax, lab, ha=ha, va="center", fontsize=10,
               bbox=dict(fc="white", ec="0.8", pad=2))
    a.axvline(zc + 2 * system.f1_mm, color="0.5", ls=":", lw=1)
    a.set_title("(a) DeepLens 原生 draw_lens_2d / draw_ray_2d：自訂錐面 Axicon ＋ ThinLens 4f 系統"
                "（向量 Snell 真實光線追跡，縱向拉伸顯示）", fontsize=12)

    # ---------------- (b) 光線交叉驗證 ----------------
    b = fig.add_subplot(gs[1, 0])
    pos = tr.h_in > 0
    hh = np.linspace(0, hmax, 100)
    b.plot(hh, m * hh / tanb, "-", color=C_THEORY, lw=1.5, label="近軸解析 z_c = M·h / tanβ'")
    b.plot(tr.h_in[pos], tr.z_cross[pos], "o", color=C_BEAM, ms=6, label="DeepLens 真實光線")
    b.axhline(system.z_max_um / 1e3, color="0.4", ls="-.", lw=1)
    b.text(0.02, system.z_max_um / 1e3 + 0.03, "Z_max", fontsize=9)
    b.set(xlabel="入射光線高度 h [mm]", ylabel="與光軸交點 z_c（像面後）[mm]",
          title="(b) DeepLens 光線追跡：環帶線焦點與解析解比對")
    err_x = np.max(np.abs(tr.x_img + m * tr.h_in)) * 1e3
    err_s = np.max(np.abs(np.abs(tr.slope_img) / tanb - 1)) * 100
    b.text(0.98, 0.04, f"像高最大偏差 |x_img + M·h| = {err_x:.3f} µm\n像空間 tanβ' 最大相對誤差 = {err_s:.4f} %",
           transform=b.transAxes, ha="right", fontsize=9.5, bbox=dict(fc="white", ec="0.8"))
    b.legend(loc="upper left")

    # ---------------- (c) 橫截面比對 ----------------
    c = fig.add_subplot(gs[1, 1])
    half = 6 * system.ring_period_um
    sel = np.abs(wave.x_um) <= half
    peak = wave.row_ours.max()
    c.plot(wave.x_um[sel], wave.row_ours[sel] / peak, "-", color=C_OURS, lw=2.2, label="本專案 BL-ASM")
    c.plot(wave.x_um[sel], wave.row_deeplens[sel] / peak, "--", color=C_DL, lw=1.6, label="DeepLens BandLimitedASM")
    xf = np.linspace(-half, half, 2000)
    c.plot(xf, bessel_j0_squared(xf, 1.0, system.k_r), ":", color=C_THEORY, lw=1.4, label="理論 J₀²(k_r r)")
    fw_dl = fwhm_about_peak(wave.x_um, wave.row_deeplens, len(wave.x_um) // 2)[0]
    c.text(0.02, 0.97, f"z = {wave.z_mid_um / 1e3:.3f} mm\nFWHM：DeepLens {fw_dl:.3f} µm／理論 {system.core_fwhm_um:.3f} µm\n"
           f"兩種 ASM 最大差異 = {100 * wave.max_rel_diff_profile:.2e} %", transform=c.transAxes, va="top",
           fontsize=9.5, bbox=dict(fc="white", ec="0.8"))
    c.set(xlabel="x [µm]（y = 0）", ylabel="I / I₀", xlim=(-half, half), ylim=(0, 1.1),
          title="(c) 波動光學：橫截面 J₀² 分佈（兩套獨立 ASM 實作）")
    c.legend(loc="upper right")

    # ---------------- (d) DeepLens 2D 截面 ----------------
    d = fig.add_subplot(gs[2, 0])
    cidx = len(wave.x_um) // 2
    k = int(round(half / (wave.x_um[1] - wave.x_um[0])))
    sub = wave.img_deeplens[cidx - k:cidx + k + 1, cidx - k:cidx + k + 1]
    im = d.imshow(sub / sub.max(), extent=[-half, half, -half, half], origin="lower", cmap="inferno",
                  norm=PowerNorm(0.5, 0, 1))
    fig.colorbar(im, ax=d, label="I / I_max（γ = 0.5）", fraction=0.046)
    d.set(xlabel="x [µm]", ylabel="y [µm]", title="(d) DeepLens BandLimitedASM：X–Y 截面（軸上峰值附近）")

    # ---------------- (e) 軸上強度 ----------------
    e = fig.add_subplot(gs[2, 1])
    zf = np.linspace(0, wave.z_axis_um[-1], 600)
    e.plot(zf / 1e3, system.on_axis_theory(zf), ":", color=C_THEORY, lw=1.4, label="駐相近似")
    e.plot(wave.z_axis_um / 1e3, wave.axis_ours, "-", color=C_OURS, lw=2.0, label="本專案 BL-ASM")
    e.plot(wave.z_axis_um / 1e3, wave.axis_deeplens, "o", color=C_DL, ms=5, label="DeepLens BandLimitedASM")
    e.axvline(system.z_max_um / 1e3, color="0.4", ls="-.", lw=1)
    e.text(0.98, 0.6, f"兩種 ASM 軸上強度最大差異\n= {100 * wave.max_rel_diff_axis:.2e} %（相對峰值）",
           transform=e.transAxes, ha="right", fontsize=9.5, bbox=dict(fc="white", ec="0.8"))
    e.set(xlabel="z [mm]（像面後）", ylabel="I(0, z) / I_in", title="(e) 軸上強度：長景深 Bessel 光柱",
          xlim=(0, wave.z_axis_um[-1] / 1e3))
    e.legend(loc="upper right")

    fig.suptitle("以 DeepLens 演示準貝塞爾光束：幾何光線追跡 ＋ 波動傳播交叉驗證", fontsize=15,
                 weight="semibold", y=0.925)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return path
