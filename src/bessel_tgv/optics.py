"""光場建構與帶限角譜繞射傳播（Band-Limited Angular Spectrum Method）。

角譜法對任意傳播距離 z 都是 Helmholtz 方程的精確解（非近軸），只要：
1. 橫向取樣滿足 Nyquist（dx 足夠小）；
2. 長距離傳播時以 Matsushima & Shimobaba (2009) 的帶限條件抑制轉移函數
   相位的混疊（aliasing）；
3. 視窗夠大，讓光場在邊界處可忽略（FFT 的週期性回繞）。

因為每個 z 平面都是由 z = 0 的角譜「一次」傳過去（而非逐步累加），
數值誤差不會隨步數累積，近場干涉與遠場轉換精度一致。

參考文獻
--------
K. Matsushima and T. Shimobaba, "Band-limited angular spectrum method for
numerical simulation of free-space propagation in far and near fields,"
Opt. Express 17, 19662–19673 (2009).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft as sfft

from .params import BesselSystem, GridConfig


@dataclass(frozen=True)
class Grid:
    """以 x = 0 位於索引 n/2 的置中正方網格。"""

    n: int
    dx: float

    @property
    def x(self) -> np.ndarray:
        return (np.arange(self.n) - self.n // 2) * self.dx

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        x = self.x
        return np.meshgrid(x, x, indexing="xy")

    def radius(self) -> np.ndarray:
        xx, yy = self.mesh()
        return np.hypot(xx, yy)

    @property
    def center(self) -> int:
        return self.n // 2

    @classmethod
    def from_config(cls, cfg: GridConfig) -> "Grid":
        return cls(n=cfg.n, dx=cfg.dx_um)


def gaussian_field(r: np.ndarray, w: float) -> np.ndarray:
    """基模高斯光束振幅，w 為 1/e² 強度半徑；峰值強度正規化為 1。"""
    return np.exp(-((r / w) ** 2)).astype(np.complex128)


def axicon_transmission(r: np.ndarray, k0: float, sin_beta: float) -> np.ndarray:
    """理想（薄元件）Axicon 的相位透射函數 exp(−i k0 sin β · r)。

    使用 sin β（由 Snell 定律推得）可使出射平面波分量的橫向波數精確等於
    k_r = k0 sin β，因此貝塞爾核心的尺寸與非近軸理論一致。
    """
    return np.exp(-1j * k0 * sin_beta * r)


def initial_field(system: BesselSystem, grid: Grid) -> np.ndarray:
    """像空間 z = 0 的入射場：高斯振幅 × 等效 Axicon 錐面相位。"""
    r = grid.radius()
    return gaussian_field(r, system.w_image_um) * axicon_transmission(r, system.k0, system.sin_beta)


class AngularSpectrumPropagator:
    """預先計算入射角譜，之後可快速取得任一 z 的全平面、中心列或軸上光場。"""

    def __init__(self, field0: np.ndarray, dx: float, wavelength: float, medium_index: float = 1.0,
                 band_limit: bool = True, workers: int = -1, support_tol: float = 1e-4) -> None:
        if field0.ndim != 2 or field0.shape[0] != field0.shape[1]:
            raise ValueError("field0 必須為正方形二維陣列")
        self.n = field0.shape[0]
        self.dx = float(dx)
        self.wavelength = float(wavelength)
        self.medium_index = float(medium_index)
        self.band_limit = band_limit
        self.workers = workers

        # 將 x=0 移到索引 0 再做 FFT，使軸上值 = 角譜總和 / N²
        self.spectrum = sfft.fft2(sfft.ifftshift(field0), workers=workers)

        f = sfft.fftfreq(self.n, d=self.dx)
        self.fx, self.fy = np.meshgrid(f, f, indexing="xy")
        inv_lambda = self.medium_index / self.wavelength
        arg = inv_lambda**2 - self.fx**2 - self.fy**2
        self.propagating = arg > 0
        self.kz = 2.0 * np.pi * np.sqrt(np.where(self.propagating, arg, 0.0))
        self.df = 1.0 / (self.n * self.dx)

        # 緊緻支撐：只保留振幅 > support_tol × 最大值的頻率分量，
        # 使軸上值與中心列的計算從 O(N²) 降為 O(支撐點數)。
        # Axicon 錐尖 (r = 0) 的相位轉折會產生 ~1/f³ 的微弱高頻尾巴；
        # 預設 1e-4 只保留約 13% 的頻率點，軸上強度誤差 < 0.05%。
        # 完整二維光場 field() 一律使用全部頻譜。
        amp = np.abs(self.spectrum)
        keep = (amp > support_tol * amp.max()) & self.propagating
        self._c_spec = self.spectrum[keep]
        self._c_kz = self.kz[keep]
        self._c_fx = self.fx[keep]
        self._c_fy = self.fy[keep]
        self._c_col = np.nonzero(keep)[1]
        self.support_fraction = float(keep.mean())

    # ------------------------------------------------------------------
    def transfer(self, z: float) -> np.ndarray:
        """傳遞函數 H(fx, fy; z)，含消逝波截斷與帶限濾波。"""
        h = np.exp(1j * self.kz * z)
        mask = self.propagating.copy()
        if self.band_limit and z != 0:
            f_limit = self._f_limit(z)
            mask &= (np.abs(self.fx) < f_limit) & (np.abs(self.fy) < f_limit)
        return np.where(mask, h, 0.0)

    def _f_limit(self, z: float) -> float:
        return 1.0 / (self.wavelength / self.medium_index * np.sqrt((2.0 * self.df * z) ** 2 + 1.0))

    def _compact(self, z: float) -> np.ndarray:
        """緊緻支撐上的 S(fx, fy)·H(z)。"""
        g = self._c_spec * np.exp(1j * self._c_kz * z)
        if self.band_limit and z != 0:
            fl = self._f_limit(z)
            g = np.where((np.abs(self._c_fx) < fl) & (np.abs(self._c_fy) < fl), g, 0.0)
        return g

    def field(self, z: float) -> np.ndarray:
        """傳播距離 z 後的完整二維複數光場（中心置於 n/2）。"""
        g = self.spectrum * self.transfer(z)
        return sfft.fftshift(sfft.ifft2(g, workers=self.workers))

    def center_row(self, z: float) -> np.ndarray:
        """只計算 y = 0 那一列（X–Z 縱截面用），成本為 O(N²) + 一次 1D FFT。"""
        g = self._compact(z)
        # 對 fy 求和 ⇒ y = 0（依 fx 欄位分組累加）
        s = (np.bincount(self._c_col, weights=g.real, minlength=self.n)
             + 1j * np.bincount(self._c_col, weights=g.imag, minlength=self.n))
        return sfft.fftshift(sfft.ifft(s, workers=self.workers)) / self.n

    def on_axis(self, z: float) -> complex:
        """只計算 r = 0 的光場值（軸上強度曲線用）。"""
        return complex(self._compact(z).sum() / self.n**2)

    def power(self, z: float | None = None) -> float:
        """光場總功率 Σ|U|² dx²（由 Parseval 定理於頻域計算）。"""
        g = self.spectrum if z is None else self.spectrum * self.transfer(z)
        return float(np.sum(np.abs(g) ** 2) / self.n**2 * self.dx**2)
