"""光學系統參數與理論推導值。

座標約定
--------
* 模擬是在「4f 縮小投影系統的像空間」中進行：Axicon 頂點平面經 4f 成像後的
  等效平面定義為 z = 0。4f 望遠鏡（f1 → f2，橫向放大率 M = f2/f1）在近軸
  條件下把 Axicon 出射場 E(r) 映射為 E(r/M)，因此：
    - 等效高斯腰斑半徑 w' = M · w0
    - 等效圓錐半角   tan β' = tan β / M
  這等價於一個「虛擬 Axicon」直接放在像空間，可避免對兩片大口徑透鏡做數值
  繞射（那需要極大網格），卻保留完全相同的近軸物理。
* 若 ``use_telescope=False``，則直接模擬 Axicon 後方的自由空間（M = 1）。
* ``medium_index`` 為傳播介質折射率（1.0 = 空氣，1.45–1.51 = 玻璃）。
  進入介質後橫向波數 k_r 守恆，因此中心斑直徑不變，但圓錐角變小、焦深變長。

所有長度單位一律為 µm（微米），除非變數名稱另外標示 ``_mm``。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import cached_property

import numpy as np
from scipy.optimize import brentq
from scipy.special import j0, jn_zeros

#: J0 的第一個零點 (2.404825...)
J0_FIRST_ZERO: float = float(jn_zeros(0, 1)[0])
#: J0(x)^2 = 0.5 的解 (≈1.12638)，用於 FWHM 理論值
J0_SQ_HALF: float = float(brentq(lambda x: j0(x) ** 2 - 0.5, 0.5, 2.0))


@dataclass(frozen=True)
class BesselSystem:
    """準貝塞爾光束加工系統的物理參數。"""

    wavelength_um: float = 1.03
    """真空波長 λ [µm]（1.03 或 0.515）。"""

    w0_mm: float = 2.0
    """入射基模高斯光束腰斑半徑（1/e² 強度半徑）[mm]。"""

    axicon_index: float = 1.45
    """Axicon 材料折射率（熔融石英 ≈ 1.45）。"""

    axicon_base_angle_deg: float = 0.80
    """Axicon 底角 γ [deg]（頂角 = 180° − 2γ）。"""

    use_telescope: bool = True
    """是否加入 4f 縮小投影系統。"""

    f1_mm: float = 200.0
    """4f 系統第一片透鏡焦距 [mm]。"""

    f2_mm: float = 12.5
    """4f 系統第二片（物鏡）焦距 [mm]。"""

    medium_index: float = 1.0
    """傳播介質折射率（1.0 = 空氣；玻璃基板內可設 1.45–1.51）。"""

    threshold_ratio: float = 0.30
    """玻璃改質閥值，以光場最大強度的比例表示（0–1）。"""

    def __post_init__(self) -> None:
        if self.wavelength_um <= 0:
            raise ValueError("wavelength_um 必須為正值")
        if self.w0_mm <= 0:
            raise ValueError("w0_mm 必須為正值")
        if self.axicon_index <= 1.0:
            raise ValueError("axicon_index 必須大於 1")
        if not 0 < self.axicon_base_angle_deg < 45:
            raise ValueError("axicon_base_angle_deg 必須介於 0–45 度")
        if self.use_telescope and (self.f1_mm <= 0 or self.f2_mm <= 0):
            raise ValueError("4f 焦距必須為正值")
        if self.medium_index < 1.0:
            raise ValueError("medium_index 不可小於 1")
        if not 0 < self.threshold_ratio < 1:
            raise ValueError("threshold_ratio 必須介於 0–1")

    # ------------------------------------------------------------------
    # Axicon 本身
    # ------------------------------------------------------------------
    @cached_property
    def gamma_rad(self) -> float:
        """Axicon 底角 γ [rad]。"""
        return float(np.deg2rad(self.axicon_base_angle_deg))

    @cached_property
    def apex_angle_deg(self) -> float:
        """Axicon 頂角 [deg]。"""
        return 180.0 - 2.0 * self.axicon_base_angle_deg

    @cached_property
    def beta_axicon_rad(self) -> float:
        """Axicon 出射後（空氣中）的偏折半角 β，依 Snell 定律精確計算。

        平面入射、錐面出射：n·sin γ = sin(γ + β)。
        """
        return float(np.arcsin(self.axicon_index * np.sin(self.gamma_rad)) - self.gamma_rad)

    # ------------------------------------------------------------------
    # 4f 投影後的像空間
    # ------------------------------------------------------------------
    @cached_property
    def magnification(self) -> float:
        """4f 橫向放大率 M = f2/f1（縮小時 < 1）。"""
        return self.f2_mm / self.f1_mm if self.use_telescope else 1.0

    @cached_property
    def w_image_um(self) -> float:
        """像空間等效高斯半徑 w' [µm]。"""
        return self.w0_mm * 1e3 * self.magnification

    @cached_property
    def beta_image_rad(self) -> float:
        """像空間（空氣中）圓錐半角 β'：tan β' = tan β / M。"""
        return float(np.arctan(np.tan(self.beta_axicon_rad) / self.magnification))

    @cached_property
    def sin_beta(self) -> float:
        """sin β'（空氣）＝ 橫向波數 / k0，於介質界面守恆。"""
        return float(np.sin(self.beta_image_rad))

    @cached_property
    def beta_medium_rad(self) -> float:
        """介質中的圓錐半角 β_m：sin β_m = sin β' / n_m。"""
        return float(np.arcsin(self.sin_beta / self.medium_index))

    # ------------------------------------------------------------------
    # 波數
    # ------------------------------------------------------------------
    @cached_property
    def k0(self) -> float:
        """真空波數 [rad/µm]。"""
        return 2.0 * np.pi / self.wavelength_um

    @cached_property
    def k_medium(self) -> float:
        """介質中波數 [rad/µm]。"""
        return self.k0 * self.medium_index

    @cached_property
    def k_r(self) -> float:
        """橫向（徑向）波數 k_r = k0 sin β' [rad/µm]。"""
        return self.k0 * self.sin_beta

    # ------------------------------------------------------------------
    # 理論貝塞爾特性
    # ------------------------------------------------------------------
    @cached_property
    def core_radius_um(self) -> float:
        """中心主斑半徑（J0 第一零點）[µm]。"""
        return J0_FIRST_ZERO / self.k_r

    @cached_property
    def core_diameter_um(self) -> float:
        """中心主斑直徑（第一暗環直徑）[µm]。"""
        return 2.0 * self.core_radius_um

    @cached_property
    def core_fwhm_um(self) -> float:
        """中心主斑強度半高全寬 FWHM [µm]。"""
        return 2.0 * J0_SQ_HALF / self.k_r

    @cached_property
    def ring_period_um(self) -> float:
        """同心環的漸近徑向週期 π / k_r [µm]。"""
        return np.pi / self.k_r

    @cached_property
    def z_max_um(self) -> float:
        """幾何最大干涉距離 Z_max = w' / tan β_m [µm]（1/e² 半徑之光線交會軸點）。"""
        return self.w_image_um / np.tan(self.beta_medium_rad)

    @cached_property
    def z_peak_theory_um(self) -> float:
        """駐相近似下軸上強度峰值位置 z = w'/(2 tan β_m) [µm]。"""
        return 0.5 * self.z_max_um

    def on_axis_theory(self, z_um: np.ndarray) -> np.ndarray:
        """駐相法（stationary phase）軸上強度，以入射峰值強度為 1 做正規化。

        I(0, z) ≈ 2π k_m sin²β_m · z · |E_in(r = z tan β_m)|²
        """
        z = np.asarray(z_um, dtype=float)
        r = z * np.tan(self.beta_medium_rad)
        intensity_in = np.exp(-2.0 * (r / self.w_image_um) ** 2)
        return 2.0 * np.pi * self.k_medium * np.sin(self.beta_medium_rad) ** 2 * np.clip(z, 0, None) * intensity_in

    def summary(self) -> dict:
        """所有輸入與推導參數（供列印 / 存檔）。"""
        derived = {
            "apex_angle_deg": self.apex_angle_deg,
            "beta_axicon_mrad": self.beta_axicon_rad * 1e3,
            "magnification": self.magnification,
            "w_image_um": self.w_image_um,
            "beta_image_deg": float(np.rad2deg(self.beta_image_rad)),
            "beta_medium_deg": float(np.rad2deg(self.beta_medium_rad)),
            "k_r_per_um": self.k_r,
            "core_diameter_um": self.core_diameter_um,
            "core_fwhm_um": self.core_fwhm_um,
            "ring_period_um": self.ring_period_um,
            "z_max_mm": self.z_max_um * 1e-3,
            "z_peak_theory_mm": self.z_peak_theory_um * 1e-3,
        }
        return {"inputs": asdict(self), "derived": derived}


@dataclass(frozen=True)
class GridConfig:
    """數值網格設定。"""

    n: int = 2560
    """橫向取樣點數（每軸），建議為 2 的次方。"""

    dx_um: float = 0.5
    """橫向取樣間距 [µm]。"""

    z_end_factor: float = 3.0
    """縱向模擬終點 = z_end_factor × Z_max。"""

    n_z: int = 441
    """X–Z 縱截面的 z 取樣數。"""

    n_z_axis: int = 2001
    """軸上強度曲線的 z 取樣數。"""

    slice_factors: tuple[float, ...] = field(default=(0.2, 0.5, 0.85, 1.2, 2.0, 2.9))
    """X–Y 截面快照位置（以 Z_max 為單位）。"""

    def __post_init__(self) -> None:
        if self.n < 64 or self.n % 2:
            raise ValueError("n 必須為 ≥ 64 的偶數")
        if self.dx_um <= 0:
            raise ValueError("dx_um 必須為正值")

    @property
    def half_width_um(self) -> float:
        return 0.5 * self.n * self.dx_um

    def check_sampling(self, system: BesselSystem) -> list[str]:
        """回傳取樣條件警告（空串列代表取樣充足）。"""
        warnings: list[str] = []
        nyquist = 1.0 / (2.0 * self.dx_um)
        f_r = system.k_r / (2.0 * np.pi)
        if f_r > 0.5 * nyquist:
            warnings.append(
                f"橫向頻率 {f_r:.3f}/µm 超過 Nyquist 的一半 ({0.5 * nyquist:.3f}/µm)，請減小 dx_um"
            )
        if system.core_fwhm_um / self.dx_um < 5:
            warnings.append("中心斑 FWHM 取樣點少於 5 點，FWHM 量測精度將下降")
        z_end = self.z_end_factor * system.z_max_um
        outer = z_end * np.tan(system.beta_medium_rad) + 0.5 * system.w_image_um
        if outer > 0.9 * self.half_width_um:
            warnings.append(
                f"遠場環外緣 ≈{outer:.0f} µm 接近視窗邊界 {self.half_width_um:.0f} µm，可能產生週期性回繞"
            )
        if 2.5 * system.w_image_um > self.half_width_um:
            warnings.append("入射高斯光束在視窗邊界未充分衰減，請加大 n 或 dx_um")
        return warnings
