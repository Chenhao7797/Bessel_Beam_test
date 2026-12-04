# Bessel_Beam_test — 準貝塞爾光束 TGV 玻璃加工數值模擬

以 **帶限角譜繞射法（Band-Limited Angular Spectrum Method, BL-ASM）** 模擬超快雷射高斯光束經
**錐狀透鏡（Axicon）＋ 4f 縮小投影系統** 後形成的準貝塞爾光束（Quasi-Bessel Beam），
並量化驗證其在 TGV（Through Glass Via）玻璃鑽孔／改質應用中的關鍵光學特性。

![光路架構圖](outputs/fig0_optical_layout.png)

![主圖](outputs/fig1_main_4panel.png)

## 目錄

- [功能特色](#功能特色)
- [物理模型](#物理模型)
- [安裝](#安裝)
- [使用方式](#使用方式)
- [輸出說明](#輸出說明)
- [預設參數的模擬結果](#預設參數的模擬結果)
- [測試](#測試)
- [專案結構](#專案結構)
- [限制與延伸](#限制與延伸)
- [參考文獻](#參考文獻)
- [授權](#授權)

## 功能特色

| 研究目標 | 驗證方式 |
| --- | --- |
| 1. 橫截面遵循 J₀²(k_r·r) | 對 X–Y 剖面做 A·J₀²(k_r x) 非線性擬合，比對 k_r = k₀ sin β、FWHM、環週期 π/k_r |
| 2. 軸向超長景深（DOF） | 高解析度軸上強度 I(0, z)，與駐相近似解析式比對，量化 DOF(FWHM) |
| 3. 同心環沿 Z 的動態變化 | 逐 z 平面量測中心斑 FWHM、環週期、86.5% 功率包絡半徑、最亮處半徑；驗證遠場退化為線性擴大的中空環 |
| 4. 非線性閥值改質 | 設定改質閥值（相對最大強度），計算改質絲長度、改質直徑，並檢查外圍環是否超過閥值（HAZ） |

## 物理模型

### 1. 光學系統

```
高斯光束 (w₀ = 2 mm) → Axicon (n = 1.45, 底角 γ) → 4f 縮小系統 (f1 → f2, M = f2/f1) → 玻璃基板
```

預設光路尺寸（以 Axicon 錐面頂點為 z = 0，完整圖見 `fig0_optical_layout.png`）：

| 元件 | z [mm] | 尺寸參數 |
| --- | --- | --- |
| 雷射光源 | — | λ = 1030 nm，TEM₀₀，w₀ = 2 mm（Ø4 mm） |
| Axicon | 0 | n = 1.45，底角 0.8°，頂角 178.4°，β = 0.360°（6.28 mrad）；自身干涉長 318 mm |
| L1 | 200 | f1 = 200 mm，通光 ≥ Ø4 mm |
| 傅立葉面 | 400 | 環半徑 f1·tanβ = 1.257 mm，環寬 ≈ 66 µm（可放空間濾波器） |
| L2 物鏡 | 412.5 | f2 = 12.5 mm，NA ≥ 0.100，通光 ≥ Ø2.9 mm |
| 像面（Bessel 起點） | 425 | M = 1/16，w' = 125 µm，β' = 5.74° |
| Bessel 區 | 425 + 0.20–1.19 | DOF(FWHM) ≈ 1.0 mm，Z_max = 1.24 mm，建議玻璃基板置於此區 |

* Axicon 偏折角由 Snell 定律精確求得：`n·sin γ = sin(γ + β)`
* 4f 系統在近軸下把 Axicon 出射場 `E(r)` 映射為 `E(r/M)`，因此在**像空間**中等效為：
  * 高斯半徑 `w' = M·w₀`
  * 圓錐半角 `tan β' = tan β / M`
* 模擬直接在像空間進行（等效虛擬 Axicon），避免對兩片大口徑透鏡做數值繞射所需的巨大網格，
  但保留完全相同的近軸物理。

### 2. 理論關係式

| 量 | 公式 | 預設值 |
| --- | --- | --- |
| 徑向波數 | k_r = k₀ sin β' | 0.6103 µm⁻¹ |
| 中心斑直徑（第一暗環） | 2 × 2.405 / k_r | 7.88 µm |
| 中心斑 FWHM | 2 × 1.1264 / k_r | 3.69 µm |
| 環徑向週期 | π / k_r | 5.15 µm |
| 幾何最大干涉距離 | Z_max = w' / tan β_m | 1.24 mm |
| 軸上強度（駐相近似） | I(0,z) ≈ 2πk sin²β · z · \|E_in(z tan β)\|² | 峰值 ≈ Z_max/2 |

### 3. 數值方法：帶限角譜法

```
U(x, y; z) = IFFT2{ FFT2{U₀} · exp(i·k_z·z) · W(f_x, f_y; z) },   k_z = 2π·sqrt((n/λ)² − f_x² − f_y²)
```

* 對 Helmholtz 方程是**精確解**（非近軸），近場干涉與遠場轉換精度一致。
* 每個 z 平面都由 z = 0 的角譜「一次」傳過去，數值誤差不隨步數累積。
* `W` 為 Matsushima (2009) 帶限濾波器，抑制長距離傳播時轉移函數的相位混疊。
* 軸上強度與 y = 0 縱截面只需角譜的部分和，並利用頻譜緊緻支撐加速（O(支撐點數)），
  使 2001 點軸向曲線與 441 個縱截面平面在數十秒內完成。
* 能量守恆驗證：傳播 3.7 mm 後總功率誤差 < 5×10⁻⁵。

## 安裝

需求：macOS / Linux、[uv](https://docs.astral.sh/uv/)（Python 3.12 由 uv 自動管理）。

```bash
git clone https://github.com/Chenhao7797/Bessel_Beam_test.git
cd Bessel_Beam_test
uv sync
```

若要使用 [rayoptics](https://github.com/mjhoptics/ray-optics) 真實光線追跡示範（選用）：

```bash
uv sync --extra rayoptics
```

若要使用 [DeepLens](https://github.com/vccimaging/deeplens) 可微分光學模擬器做交叉驗證（選用，會安裝 PyTorch，僅支援 Python 3.12）：

```bash
uv sync --extra deeplens
```

若要使用 [Optiland](https://github.com/optiland/optiland) 開源光學設計平台做交叉驗證（選用）：

```bash
uv sync --extra optiland
```

## 使用方式

### 互動式探索（Jupyter Notebook，推薦）

```bash
uv sync --extra notebook
uv run --extra notebook jupyter lab notebooks/bessel_interactive.ipynb
```

開啟後選 **Run → Run All Cells**，即可用拉桿調整波長、w₀、Axicon 底角、f1、f2、傳播介質與改質閥值：

1. **即時探索**（< 0.1 s）：像空間光線與 Bessel 區、J₀² 橫截面、駐相軸上強度、重點數值表
2. **光路架構圖**：依目前參數重繪完整光路與尺寸
3. **完整波動模擬**：按鈕觸發本專案 BL-ASM（快速約 10–20 s／精細約 1–3 分鐘），網格依參數自動選定並通過取樣檢查

### Optiland 互動式探索（Jupyter Notebook）

全部計算交給 Optiland 的版本：

```bash
uv sync --all-extras
uv run --all-extras jupyter lab notebooks/optiland_interactive.ipynb
```

1. **光路與處方**（< 0.5 s）：Optiland `Optic.draw` 光路圖、`trace_generic` 環帶線焦點與解析解比對、像空間光線、`Optic.info` 處方表
2. **幾何光線 vs 波動光學**：`trace_generic` 追跡 20 萬條光線，與 `physical_optics.angular_spectrum` 的 X–Y 截面、X–Z 縱截面、軸上強度並排比較；計算一次（快速約 10 s）後拖動 z / Z_max 拉桿即時觀察 Bessel 區與 Z_max 之後的環形光束

### 命令列

以預設參數（λ = 1030 nm、w₀ = 2 mm、Axicon n = 1.45、底角 0.8°、4f 縮小 1/16）執行：

```bash
uv run bessel-tgv
```

常用參數：

```bash
# 515 nm 綠光
uv run bessel-tgv --wavelength 0.515 --out outputs_515nm

# 在玻璃基板內傳播（n ≈ 1.5）：中心斑不變、焦深約增加 1.5 倍
uv run bessel-tgv --medium-index 1.5 --z-end 3.0 --n 3072 --out outputs_glass

# 不使用 4f 系統（直接 Axicon 後方，焦深數百 mm、中心斑數十 µm）
uv run bessel-tgv --no-telescope --dx 4 --n 2048 --out outputs_direct

# 調整改質閥值（相對最大強度）
uv run bessel-tgv --threshold 0.4
```

```bash
# 另以 rayoptics 建立實體光路並做真實光線追跡（輸出 fig4）
uv run bessel-tgv --rayoptics

# 另以 DeepLens 做光線追跡＋獨立波動傳播交叉驗證（輸出 fig5）
uv run --extra deeplens bessel-tgv --deeplens

# 另以 Optiland 做序列光線追跡＋純量物理光學交叉驗證（輸出 fig6）
uv run --extra optiland bessel-tgv --optiland
```

完整參數請見 `uv run bessel-tgv --help`。在 Python 中呼叫：

```python
from bessel_tgv import BesselSystem, GridConfig, run
from bessel_tgv.plotting import plot_all
from pathlib import Path

result = run(BesselSystem(wavelength_um=0.515), GridConfig(n=2560, dx_um=0.25))
plot_all(result, Path("my_outputs"))
print(result.metrics)
```

## 輸出說明

| 檔案 | 內容 |
| --- | --- |
| `fig0_optical_layout.png` | 光路架構圖：近軸光線追跡、元件位置與間距、各元件尺寸參數、像空間 Bessel 區放大圖、參數總表（使用 4f 系統時產生） |
| `fig1_main_4panel.png` | ① X–Y 光強熱圖 ② 徑向剖面＋FWHM＋閥值 ③ X–Z 縱截面（標記幾何交會區、無繞射光柱、遠場中空環）④ 軸上強度與 DOF |
| `fig2_z_evolution.png` | 6 個 z 位置的 X–Y 快照與方位角平均徑向剖面（貝塞爾區 → 過渡區 → 遠場中空環） |
| `fig3_metrics_vs_z.png` | (a) 中心斑 FWHM、環週期 vs z (b) 包絡半徑、中空環半徑 vs z (c) 峰值強度、核心功率占比 (d) 改質絲閥值等值線 |
| `fig4_rayoptics_demo.png` | （`--rayoptics`）rayoptics 原生光路圖＋光線扇、像空間 Bessel 區真實光線、與解析解交叉驗證、處方表 |
| `fig5_deeplens_demo.png` | （`--deeplens`）DeepLens 原生光路圖、光線線焦點驗證、DeepLens BandLimitedASM 與本專案 ASM 的橫截面／軸上強度比對 |
| `fig6_optiland_demo.png` | （`--optiland`）Optiland 原生 Optic.draw、光線線焦點驗證、Optiland angular_spectrum 與本專案 ASM 的橫截面／軸上強度比對 |
| `metrics.json` | 所有輸入參數、推導值與量化結果 |
| `fields.npz` | X–Z 強度、軸上強度、中央截面強度（原始數值，未納入版控） |

![Z 演化](outputs/fig2_z_evolution.png)
![量化指標](outputs/fig3_metrics_vs_z.png)

### rayoptics 真實光線追跡示範

以 [rayoptics](https://github.com/mjhoptics/ray-optics) 0.9.10 建立序列模型：

* **Axicon**：平面入射（厚 5 mm、n = 1.45）＋ 錐面出射，錐面以 `RadialPolynomial(coefs=[-tan γ])`
  的一次項 a₁·r 精確描述（sag z = −tan γ · r），光線以完整 Snell 定律折射。
* **L1、L2**：理想薄透鏡 `ThinLens`（`opm.add_thinlens(power=1/f, ...)`），代表無像差的 4f 系統。
* **交叉驗證**：像高 −M·h（最大偏差約 3 µm，來自錐面矢高）、像空間 tan β' 誤差 < 0.3%、
  各環帶交軸位置 z_c = M·h / tan β'（線焦點，長景深的幾何來源）。

![rayoptics 示範](outputs/fig4_rayoptics_demo.png)

### DeepLens 交叉驗證

以 [DeepLens](https://github.com/vccimaging/deeplens)（`deeplens-core` 2.5.6，PyTorch 可微分光學模擬器）做兩種獨立驗證：

* **幾何光學**：DeepLens 沒有內建 Axicon，故繼承其 `Surface` 自訂 `AxiconSurface`（sag z = −tan γ · r，解析法向量），
  搭配 `Plane`（Axicon 玻璃，材料 `"1.45/1e6"` 等效無色散）與理想薄透鏡 `ThinLens` 組成 `GeoLens`，
  以向量 Snell 定律追跡。像高誤差 0.016 µm、像空間 tan β' 誤差 0.0001%。
* **波動光學**：以 DeepLens 的 `BandLimitedASM`（含零填充）傳播同一個入射場，與本專案的 BL-ASM 比較：
  橫截面最大差異 1.1×10⁻⁶、軸上強度最大差異 7.6×10⁻⁶（相對峰值），兩套獨立實作結果一致。

![DeepLens 示範](outputs/fig5_deeplens_demo.png)

### Optiland 交叉驗證

以 [Optiland](https://github.com/optiland/optiland)（0.6.3）建立序列模型，不需自訂曲面：

* **Axicon 錐面**：內建 `odd_asphere` 幾何，係數 `coefficients=[-tan γ]` 即 C₁·r¹ 錐面；玻璃為 `IdealMaterial(n=1.45)`。
* **L1、L2**：`surface_type="paraxial"` 理想薄透鏡（`f=200`、`f=12.5`）。
* **光線追跡**：`Optic.trace_generic` 結果與解析解一致（像高誤差 0.016 µm、tan β' 誤差 ~10⁻¹³ %）。
* **純量物理光學**：`optiland.physical_optics.angular_spectrum`（標準 ASM，無帶限、無零填充）與本專案 BL-ASM 比較，
  橫截面差 1.7×10⁻⁵、軸上強度差 5.1×10⁻⁵（相對峰值）。

至此本專案 ASM 已與 DeepLens、Optiland 兩套獨立實作完成三方交叉驗證。

![Optiland 示範](outputs/fig6_optiland_demo.png)

#### 在 Optiland 圖形介面中操作

```bash
uv run --extra optiland python scripts/open_optiland_gui.py
```

腳本會把目前參數的光路存成 [`models/bessel_tgv_optiland.json`](models/bessel_tgv_optiland.json)，再開啟 Optiland 的 Qt GUI 載入它。
可在 **Lens Editor** 修改厚度、paraxial 焦距、odd_asphere 係數（C₁ = −tan γ 即錐角），Layout／Analysis 面板會即時更新；
`--no-gui` 只輸出模型檔。

#### 在 rayoptics 圖形介面中操作

```bash
uv run --extra rayoptics python scripts/open_rayoptics_gui.py
```

腳本會把目前參數的光路存成 [`models/bessel_tgv.roa`](models/bessel_tgv.roa)，再開啟 rayoptics 的 Qt GUI（PySide6）載入它。
可在 **Lens Table** 修改厚度、介質，在 **Live Layout** 即時看光線變化；也可用 `--f1`、`--f2`、`--base-angle` 等參數產生不同設計，或用 `--no-gui` 只輸出模型檔。

## 預設參數的模擬結果

| 項目 | 理論 | 模擬 |
| --- | --- | --- |
| 徑向波數 k_r | 0.61026 µm⁻¹ | 0.61033 µm⁻¹（R² = 0.99995） |
| 中心斑 FWHM | 3.691 µm | 3.690 µm |
| 環徑向週期 | 5.148 µm | 5.148 µm |
| 第一亮環 / 中心峰值 | 0.162 | 0.158 |
| 軸上峰值位置 | 0.622 mm | 0.597 mm |
| 有效焦深 DOF(FWHM) | — | **0.997 mm**（0.199–1.196 mm） |
| 焦深內 FWHM 變化 | 恆定 | 3.691 ± 0.005 µm |
| 改質絲長度（閥值 30% I_max） | — | 1.283 mm，直徑 ≈ 4.5 µm |
| 外圍環超過閥值 | — | 否（零 HAZ） |
| 中空環成為最亮結構 | — | z ≳ 2.57 mm（≈ 2.1 Z_max） |

**物理解讀**

1. **橫截面**：數值剖面與 J₀²(k_r r) 幾乎重合，中心斑僅攜帶截面總功率的 ~7%，其餘能量分布於外環作為「能量儲存庫」持續向軸心補充。
2. **長景深**：軸上強度呈 `z·exp(−2z²tan²β/w'²)` 形狀，峰值增益約 145 倍；中心斑 FWHM 在整個焦深內變化 < 0.2%，即無繞射特性。
3. **環的演化**：干涉區內環週期固定為 π/k_r，但干涉區半徑 `min(z tanβ, w' − z tanβ)` 先增後減、外圍包絡先收縮；超過 Z_max 後兩側圓錐波不再交疊，光場退化成半徑 ≈ z·tanβ 線性擴大的中空環。
4. **閥值改質**：J₀² 第一亮環僅 16% 峰值，只要閥值設在 16%–100% 之間，便只有中心光柱被改質，形成高深寬比（~285:1）的改質絲。實際上多光子吸收（∝ Iᴺ）會讓這個對比更加明顯。

## 測試

```bash
uv run --all-extras pytest --cov=bessel_tgv --cov-report=term-missing
```

共 57 項測試，覆蓋率 99%（選用套件的測試在未安裝時自動略過）：

* **單元測試**：參數推導（Snell、4f 縮放、介質效應）、FWHM/擬合/環週期/方位角平均等分析函式、ASM 傳播器（高斯光束自由傳播與解析解比對、Parseval 能量守恆、全場／中心列／軸上值一致性、帶限濾波）。
* **光路幾何測試**：近軸光線追跡驗證 4f 成像（像高 = −M·h、像空間斜率 = tan β'）、傅立葉面環半徑 = f1·tanβ、系統總長與 NA。
* **rayoptics 交叉驗證**：真實光線的像高、像空間斜率、傅立葉面環半徑、交軸位置與解析解一致。
* **DeepLens 交叉驗證**：自訂錐面的 sag／法向量、GeoLens 光線追跡與解析解一致、兩套獨立 ASM 差異 < 10⁻⁴。
* **Optiland 交叉驗證**：odd_asphere 錐面＋paraxial 透鏡的光線追跡與解析解一致、兩套 ASM 差異 < 10⁻³。
* **Notebook 端到端**：以 nbclient 實際執行兩本 notebook，模擬調整拉桿、按下「執行完整模擬」／「計算 Optiland 波動場」、拖動 z 拉桿。
* **Optiland 互動模組**：光線束像高與斜率、玻璃中的 Snell 折射、Z_max 後的幾何陰影半徑、Optiland ASM 的 FWHM 與軸上峰值位置都與理論一致。
* **功能測試**：以縮小系統跑完整模擬，逐項驗證四項研究特性。
* **端到端測試**：執行 CLI，檢查所有圖檔、JSON、NPZ 輸出。

## 專案結構

```
.
├── src/bessel_tgv/
│   ├── params.py       # 系統參數、理論推導值、取樣檢查
│   ├── optics.py       # 入射場、Axicon 相位、帶限角譜傳播器
│   ├── analysis.py     # FWHM、J0² 擬合、環週期、包絡、焦深、改質區
│   ├── simulation.py   # 模擬流程與量化結果
│   ├── plotting.py     # 模擬結果圖的繪製
│   ├── layout.py       # 光路架構圖（近軸光線追跡＋尺寸標註）
│   ├── rayoptics_demo.py # rayoptics 實體光路與真實光線追跡（選用）
│   ├── deeplens_demo.py  # DeepLens 光線追跡＋波動傳播交叉驗證（選用）
│   ├── optiland_demo.py  # Optiland 光線追跡＋純量物理光學交叉驗證（選用）
│   ├── interactive.py    # notebook 用即時計算、繪圖與自動網格
│   ├── optiland_interactive.py # Optiland 互動 notebook 用光路、光線束、波動場與比較圖
│   └── cli.py          # 命令列介面 bessel-tgv
├── notebooks/          # bessel_interactive.ipynb、optiland_interactive.ipynb：拉桿互動探索
├── scripts/            # open_rayoptics_gui.py／open_optiland_gui.py：開啟 GUI
├── models/             # bessel_tgv.roa（rayoptics）、bessel_tgv_optiland.json（Optiland）
├── tests/              # pytest 測試
├── outputs/            # 預設參數的輸出圖表與 metrics.json
└── pyproject.toml
```

## 限制與延伸

* 4f 系統以理想近軸成像處理（無像差、無孔徑截斷）；若要評估物鏡球差或 NA 截斷，可在像空間場上乘上瞳函數。
* Axicon 視為理想薄元件，未模擬實際錐尖圓角（會在軸上產生強度振盪）。
* 介質模式假設 Bessel 區完全位於玻璃內（未處理空氣/玻璃界面造成的球差與 Fresnel 反射）。
* 改質閥值採強度閥值模型；未納入非線性傳播（Kerr 自聚焦、電漿散焦）與材料響應。
* 未使用 LightPipes：自行實作的 BL-ASM 更容易控制取樣、帶限與加速，且結果已與解析解交叉驗證。

## 參考文獻

1. J. Durnin, J. J. Miceli Jr., J. H. Eberly, "Diffraction-free beams," *Phys. Rev. Lett.* 58, 1499 (1987).
2. K. Matsushima, T. Shimobaba, "Band-limited angular spectrum method for numerical simulation of free-space propagation in far and near fields," *Opt. Express* 17, 19662 (2009).
3. M. K. Bhuyan et al., "High aspect ratio nanochannel machining using single shot femtosecond Bessel beams," *Appl. Phys. Lett.* 97, 081102 (2010).
4. M. Duocastella, C. B. Arnold, "Bessel and annular beams for materials processing," *Laser Photonics Rev.* 6, 607 (2012).

## 授權

MIT License
