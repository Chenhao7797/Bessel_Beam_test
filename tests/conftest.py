"""共用測試設定：使用縮小版系統（w' = 60 µm，約 12 個環）以加速。"""

import pytest

from bessel_tgv.params import BesselSystem, GridConfig
from bessel_tgv.simulation import run


@pytest.fixture(scope="session")
def small_system() -> BesselSystem:
    # M = 6/200 → w' = 60 µm；β' ≈ 6°；Z_max ≈ 0.57 mm
    return BesselSystem(f1_mm=200.0, f2_mm=6.0, axicon_base_angle_deg=0.4)


@pytest.fixture(scope="session")
def small_grid() -> GridConfig:
    return GridConfig(n=1024, dx_um=0.5, z_end_factor=3.2, n_z=121, n_z_axis=601,
                      slice_factors=(0.5, 3.1))


@pytest.fixture(scope="session")
def small_result(small_system, small_grid):
    return run(small_system, small_grid, n_stats=30, verbose=False)
