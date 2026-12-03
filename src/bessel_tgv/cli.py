"""命令列介面：`uv run bessel-tgv --help`。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .params import BesselSystem, GridConfig
from .plotting import plot_all
from .simulation import run


def build_parser() -> argparse.ArgumentParser:
    d, g = BesselSystem(), GridConfig()
    p = argparse.ArgumentParser(prog="bessel-tgv", description="準貝塞爾光束 TGV 玻璃加工：角譜法光場模擬")
    p.add_argument("--wavelength", type=float, default=d.wavelength_um, help="波長 [µm]，例如 1.03 或 0.515")
    p.add_argument("--w0", type=float, default=d.w0_mm, help="入射高斯腰斑半徑 [mm]")
    p.add_argument("--axicon-index", type=float, default=d.axicon_index, help="Axicon 折射率")
    p.add_argument("--base-angle", type=float, default=d.axicon_base_angle_deg, help="Axicon 底角 γ [deg]")
    p.add_argument("--f1", type=float, default=d.f1_mm, help="4f 第一透鏡焦距 [mm]")
    p.add_argument("--f2", type=float, default=d.f2_mm, help="4f 第二透鏡（物鏡）焦距 [mm]")
    p.add_argument("--no-telescope", action="store_true", help="不使用 4f 縮小系統（直接 Axicon 後方）")
    p.add_argument("--medium-index", type=float, default=d.medium_index, help="傳播介質折射率（玻璃內約 1.5）")
    p.add_argument("--threshold", type=float, default=d.threshold_ratio, help="改質閥值（相對最大強度，0–1）")
    p.add_argument("--n", type=int, default=g.n, help="橫向取樣點數")
    p.add_argument("--dx", type=float, default=g.dx_um, help="橫向取樣間距 [µm]")
    p.add_argument("--z-end", type=float, default=g.z_end_factor, help="模擬終點（Z_max 倍數）")
    p.add_argument("--nz", type=int, default=g.n_z, help="X–Z 縱截面的 z 取樣數")
    p.add_argument("--n-stats", type=int, default=90, help="2D 截面統計的 z 平面數")
    p.add_argument("--rayoptics", action="store_true",
                   help="另以 rayoptics 真實光線追跡產生 fig4（需 `uv sync --extra rayoptics`）")
    p.add_argument("--deeplens", action="store_true",
                   help="另以 DeepLens 光線追跡＋波動傳播交叉驗證產生 fig5（需 `uv sync --extra deeplens`）")
    p.add_argument("--optiland", action="store_true",
                   help="另以 Optiland 光線追跡＋純量物理光學交叉驗證產生 fig6（需 `uv sync --extra optiland`）")
    p.add_argument("--out", type=Path, default=Path("outputs"), help="輸出資料夾")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    system = BesselSystem(wavelength_um=a.wavelength, w0_mm=a.w0, axicon_index=a.axicon_index,
                          axicon_base_angle_deg=a.base_angle, use_telescope=not a.no_telescope,
                          f1_mm=a.f1, f2_mm=a.f2, medium_index=a.medium_index, threshold_ratio=a.threshold)
    grid = GridConfig(n=a.n, dx_um=a.dx, z_end_factor=a.z_end, n_z=a.nz)

    print("=== 系統參數 ===")
    for k, v in system.summary()["derived"].items():
        print(f"  {k:<22s} {v:.5g}")
    print("=== 開始模擬 ===")
    result = run(system, grid, n_stats=a.n_stats)

    print("=== 量化結果 ===")
    for k, v in result.metrics.items():
        print(f"  {k:<26s} {v:.6g}")
    paths = plot_all(result, a.out)
    if a.rayoptics:
        if system.use_telescope:
            from .rayoptics_demo import plot_rayoptics_demo

            paths.append(plot_rayoptics_demo(system, a.out / "fig4_rayoptics_demo.png"))
        else:
            print("[警告] --rayoptics 需要 4f 系統，已略過")
    if a.deeplens:
        if system.use_telescope:
            from .deeplens_demo import plot_deeplens_demo

            paths.append(plot_deeplens_demo(system, a.out / "fig5_deeplens_demo.png"))
        else:
            print("[警告] --deeplens 需要 4f 系統，已略過")
    if a.optiland:
        if system.use_telescope:
            from .optiland_demo import plot_optiland_demo

            paths.append(plot_optiland_demo(system, a.out / "fig6_optiland_demo.png"))
        else:
            print("[警告] --optiland 需要 4f 系統，已略過")
    report = {**system.summary(), "grid": grid.__dict__ | {"slice_factors": list(grid.slice_factors)},
              "metrics": result.metrics, "elapsed_s": result.elapsed_s}
    (a.out / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float))
    np.savez_compressed(a.out / "fields.npz", x=result.x, z_xz=result.z_xz, i_xz=result.i_xz.astype(np.float32),
                        z_axis=result.z_axis, i_axis=result.i_axis, z_mid=result.z_mid,
                        i_mid=result.i_mid.astype(np.float32))
    print("=== 輸出 ===")
    for pth in [*paths, a.out / "metrics.json", a.out / "fields.npz"]:
        print(f"  {pth}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
