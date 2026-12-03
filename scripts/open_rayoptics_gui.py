"""把 Bessel TGV 光路存成 rayoptics 模型檔（.roa），並開啟 rayoptics 的 Qt 圖形介面載入它。

用法：
    uv run --extra rayoptics python scripts/open_rayoptics_gui.py            # 預設參數
    uv run --extra rayoptics python scripts/open_rayoptics_gui.py --f2 10    # 修改 4f 參數

GUI 內可在 Lens Table 修改厚度、曲率、介質，Live Layout 會即時更新。
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

from bessel_tgv.params import BesselSystem
from bessel_tgv.rayoptics_demo import build_model

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    d = BesselSystem()
    p = argparse.ArgumentParser(description="開啟 rayoptics GUI 並載入 Bessel 光路")
    p.add_argument("--wavelength", type=float, default=d.wavelength_um, help="波長 [µm]")
    p.add_argument("--w0", type=float, default=d.w0_mm, help="入射高斯腰斑半徑 [mm]")
    p.add_argument("--base-angle", type=float, default=d.axicon_base_angle_deg, help="Axicon 底角 [deg]")
    p.add_argument("--f1", type=float, default=d.f1_mm, help="L1 焦距 [mm]")
    p.add_argument("--f2", type=float, default=d.f2_mm, help="L2 焦距 [mm]")
    p.add_argument("--model", type=Path, default=ROOT / "models" / "bessel_tgv.roa", help="輸出 .roa 路徑")
    p.add_argument("--no-gui", action="store_true", help="只存模型檔，不開 GUI")
    a = p.parse_args()

    system = BesselSystem(wavelength_um=a.wavelength, w0_mm=a.w0, axicon_base_angle_deg=a.base_angle,
                          f1_mm=a.f1, f2_mm=a.f2)
    opm = build_model(system)
    a.model.parent.mkdir(parents=True, exist_ok=True)
    opm.save_model(a.model)
    print(f"已儲存 rayoptics 模型：{a.model}")
    if a.no_gui:
        return 0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from PySide6.QtWidgets import QApplication
        from rayoptics.qtgui.rayopticsapp import MainWindow

    # rayoptics 會在工作目錄寫 rayoptics.log，改到模型資料夾
    os.chdir(a.model.parent)
    qtapp = QApplication(sys.argv)
    wnd = MainWindow(qtapp=qtapp)
    wnd.open_file(a.model)
    wnd.show()
    return qtapp.exec()


if __name__ == "__main__":
    raise SystemExit(main())
