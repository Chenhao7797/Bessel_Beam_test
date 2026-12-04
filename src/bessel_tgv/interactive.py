"""互動式 notebook 共用工具：由拉桿數值建立系統、自動挑選網格、圖片轉 PNG。

供 notebooks/optiland_interactive.ipynb（經 :mod:`bessel_tgv.optiland_interactive`）使用。
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from .params import BesselSystem, GridConfig


def make_system(wavelength_um: float = 1.03, w0_mm: float = 2.0, base_angle_deg: float = 0.8,
                f1_mm: float = 200.0, f2_mm: float = 12.5, medium_index: float = 1.0,
                threshold_ratio: float = 0.30, axicon_index: float = 1.45) -> BesselSystem:
    """由拉桿數值建立 BesselSystem（一律使用 4f 系統）。"""
    return BesselSystem(wavelength_um=wavelength_um, w0_mm=w0_mm, axicon_index=axicon_index,
                        axicon_base_angle_deg=base_angle_deg, f1_mm=f1_mm, f2_mm=f2_mm,
                        medium_index=medium_index, threshold_ratio=threshold_ratio)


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
