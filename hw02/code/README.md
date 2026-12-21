# HW02：MLP vs. CNN 手勢影像辨識效果比較

- **課程**：深度學習導論（IDL115）
- **競賽**：Kaggle `IDL115 Hand Gesture Recognition 2026`
- **學號／姓名**：411321260 劉鎧綸
- **Kaggle 隊伍名稱**：`411321260`
- **Git 提交標籤**：`hw02-submit`

---

## 專案簡介

本專案在 24 類 `28×28` 灰階手勢影像資料集（原始類別編號 `0–24`，**不含 `9`**）上，使用相同的資料分割、前處理與訓練預算，比較三種神經網路架構：

- **MLP (`784–512–128–24`)**：470,680 參數
- **MLP-Matched (`784–460–128–24`)**：423,204 參數（與 CNN 差距 **-0.06%**）
- **CNN (`2× Conv–ReLU–Pool + FC`)**：423,448 參數

實驗涵蓋模型架構與參數計算驗證、70/15/15 分層抽樣分割、3 個隨機種子（`0, 1, 2`）重複訓練、0–4 像素補零平移穩健性測試、Kaggle 測試集推論與誤分類分析。

---

## 目錄結構

```text
hw02/
├── code/
│   ├── README.md            # 本說明文件
│   ├── models.py            # 第 1 題：MLP、CNN 架構定義與參數驗證
│   ├── data.py              # 第 2 題：資料讀取、標籤重映射、70/15/15 分層分割與 samples.png
│   ├── train.py             # 第 3 題：多種子訓練、early stopping、曲線圖與混淆矩陣
│   ├── robustness.py        # 第 4 題：參數對照 MLP 與 0–4 px 補零平移穩健性測試
│   └── predict.py           # 第 5 題：產生 Kaggle submission.csv 與誤分類分析圖
├── data/                    # （已由 .gitignore 排除）放 Kaggle 下載的 CSV 檔
│   ├── train_data.csv
│   ├── test_data.csv
│   └── SampleSubmission.csv
├── figures/                 # 實驗輸出圖表
│   ├── samples.png
│   ├── loss_curves.png
│   ├── confusion_matrices.png
│   ├── shift_robustness.png
│   └── misclassified.png
├── results/                 # （權重 .pt 由 .gitignore 排除）訓練紀錄 JSON 與權重檔
├── report.md                # 完整實驗報告（§1–§4 與 AI 使用聲明）
├── requirements.txt         # 套件版本清單
├── submission.csv           # Kaggle 提交檔（7,172 筆，欄位 samp_id, label）
└── .gitignore
```

---

## 環境建置

建議在 `hw02/` 目錄下建立獨立虛擬環境（`venv`），並確認 `venv/` 已列入 `.gitignore`：

```powershell
# 1. 建立並啟用虛擬環境（Windows PowerShell）
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. 安裝相依套件（本機使用 CPU 版 PyTorch 即可順利執行）
pip install -r requirements.txt
```

> 若僅需手動安裝必要套件：
> ```powershell
> pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
> pip install numpy matplotlib scikit-learn
> ```

---

## 資料準備

1. 加入 Kaggle 競賽並同意規則，將以下三個檔案解壓縮後放入 `hw02/data/`：
   - `train_data.csv`（27,455 筆有標籤影像）
   - `test_data.csv`（7,172 筆無標籤測試影像）
   - `SampleSubmission.csv`
2. 前處理說明：
   - 所有灰階像素值統一除以 `255.0` 正規化至 `[0, 1]`，並還原為 `(1, 28, 28)` 張量，**未使用資料增強**。
   - 原始標籤 `0–24`（不含 `9`）在訓練時重映射為連續的 `0–23`；輸出 `submission.csv` 時再反查映射回原始編號。
   - 以固定隨機種子 `seed=42` 進行分層抽樣（`stratified sampling`），切分為 **Train 70%（19,218 筆）／Val 15%（4,118 筆）／Test 15%（4,119 筆）**。

---

## 執行與重現步驟

以下所有指令皆在 `hw02/` 目錄下（啟用 `venv` 後）執行：

### 1. 模型架構與參數驗證（第 1 題）

```powershell
python code/models.py
```

驗證逐層輸出形狀與參數總數（`MLP`: `470,680`、`CNN`: `423,448`）。

### 2. 資料分割與樣本視覺化（第 2 題）

```powershell
python code/data.py
```

印出 24 個類別在 Train / Val / Test 的筆數表，並產生 `figures/samples.png`。

### 3. 多種子訓練與評估（第 3 題）

共同設定：`Adam`（`lr=1e-3`）、`batch_size=64`、`max_epochs=20`、Early Stopping `patience=5`（依 `val_loss` 挑選最佳權重）。

```powershell
# 訓練 MLP（3 個種子）
python code/train.py --model mlp --seed 0
python code/train.py --model mlp --seed 1
python code/train.py --model mlp --seed 2

# 訓練 CNN（3 個種子）
python code/train.py --model cnn --seed 0
python code/train.py --model cnn --seed 1
python code/train.py --model cnn --seed 2

# 彙整 mean ± std 表格並繪製曲線圖與混淆矩陣
python code/train.py --plot
```

輸出：`figures/loss_curves.png`、`figures/confusion_matrices.png`（共享色階）。

### 4. 參數對照 MLP 與平移穩健性測試（第 4 題）

```powershell
python code/robustness.py
```

訓練 `MLP-Matched (784–460–128–24)`（3 個種子），並將自留測試集分別向右與向下平移 `0, 1, 2, 3, 4` 像素（補 `0` 不環繞），評估三組模型的準確率變化。

輸出：`figures/shift_robustness.png` 與 `results/shift_robustness.json`。

### 5. Kaggle 提交檔與誤分類分析（第 5 題）

```powershell
python code/predict.py
```

預設自動挑選驗證集 `val_loss` 最低的 **CNN（`seed=0`）** 產生 `submission.csv`（並驗證筆數與不含類別 `9`）；同時使用 **MLP（`seed=0`）** 產生自留測試集誤分類樣本圖 `figures/misclassified.png`。

---

## 主要實驗結果摘要

| 模型 | 參數量 | 與 CNN 差距 | 訓練時間 (s) | Test Accuracy | Test Macro-F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| MLP (`784-512-128-24`) | 470,680 | +11.15% | 51.83 ± 0.75 | 0.9968 ± 0.0024 | 0.9967 ± 0.0024 |
| MLP-Matched (`784-460-128-24`) | 423,204 | -0.06% | 59.85 ± 19.73 | 0.9977 ± 0.0012 | 0.9977 ± 0.0012 |
| CNN (`2x Conv-ReLU-Pool`) | 423,448 | +0.00% | 151.87 ± 27.20 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

- **平移測試（1 px 補零）**：水平向右平移時，CNN 維持 `0.9334`（MLP `0.6123` / MLP-Matched `0.6286`）；垂直向下平移時，CNN 維持 `0.9085`（MLP `0.3969` / MLP-Matched `0.4308`）。
- **Kaggle Public Score**：**`0.90547`**（使用 `CNN seed=0` 提交之 `submission.csv`，共 7,172 筆、24 類不含 `9`）。
- **完整分析與圖表**：請見 [`report.md`](./report.md)。

---

## 備註

- 大型檔案（`data/*.csv`、`results/*.pt`、`venv/`）皆已透過 `.gitignore` 排除，不會提交至 Git repository。
- AI 工具使用聲明與驗證方式詳見 `report.md` 末尾及各次 Git commit message。