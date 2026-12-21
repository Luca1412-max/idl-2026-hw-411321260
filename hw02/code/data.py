import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# 原始標籤 0-24 但沒有 9（共 24 類）
ORIGINAL_LABELS = [i for i in range(25) if i != 9]
LABEL_TO_IDX = {orig: idx for idx, orig in enumerate(ORIGINAL_LABELS)}
IDX_TO_LABEL = {idx: orig for idx, orig in enumerate(ORIGINAL_LABELS)}

# 預設路徑（以 hw02/ 為工作目錄執行）
DATA_DIR = os.path.join("data")
FIGURES_DIR = os.path.join("figures")


def load_train_csv(csv_path: str):
    """讀取 train_data.csv：第 1 欄為類別標籤，後 784 欄為 0-255 像素值。"""
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    y_orig = data[:, 0].astype(np.int64)
    X = data[:, 1:].astype(np.float32) / 255.0  # 統一正規化到 [0, 1]
    X = X.reshape(-1, 1, 28, 28)

    # 將原始標籤 (0-24 缺 9) 重映射為 0-23
    y = np.array([LABEL_TO_IDX[int(c)] for c in y_orig], dtype=np.int64)
    return X, y, y_orig


def load_test_csv(csv_path: str):
    """讀取 test_data.csv（無標籤欄；若有多出 id 欄會自動取最後 784 欄）。"""
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    if data.shape[1] == 785:
        X = data[:, 1:].astype(np.float32) / 255.0
    elif data.shape[1] == 784:
        X = data.astype(np.float32) / 255.0
    else:
        raise ValueError(f"非預期的 test_data.csv 欄位數: {data.shape[1]}")
    return X.reshape(-1, 1, 28, 28)


def get_splits(data_dir: str = DATA_DIR, seed: int = 42):
    """以分層抽樣切分 train / val / held-out test = 70% / 15% / 15%。"""
    train_path = os.path.join(data_dir, "train_data.csv")
    X, y, y_orig = load_train_csv(train_path)

    # 先切 70% 訓練集，剩下 30%
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=seed, stratify=y
    )
    # 再將 30% 對半切成 15% 驗證集、15% 自留測試集
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=seed, stratify=y_temp
    )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


class GestureDataset(Dataset):
    """PyTorch Dataset，回傳 (1x28x28 tensor, label)。"""

    def __init__(self, X: np.ndarray, y: np.ndarray = None):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y) if y is not None else None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]


def get_dataloaders(data_dir: str = DATA_DIR, batch_size: int = 64, seed: int = 42):
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = get_splits(data_dir, seed=seed)

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        GestureDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=g,
    )
    val_loader = DataLoader(
        GestureDataset(X_val, y_val),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        GestureDataset(X_test, y_test),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, val_loader, test_loader


def print_split_table(y_train: np.ndarray, y_val: np.ndarray, y_test: np.ndarray):
    """印出 Markdown 格式的各類別筆數表，方便貼入 report.md §3。"""
    print("\n### 各類別資料分割筆數表（70% / 15% / 15%，seed=42）\n")
    print("| 原始編號 | 映射編號 | Train (70%) | Val (15%) | Test (15%) | 合計 |")
    print("| :---: | :---: | ---: | ---: | ---: | ---: |")
    for idx in range(24):
        orig = IDX_TO_LABEL[idx]
        tr = int(np.sum(y_train == idx))
        va = int(np.sum(y_val == idx))
        te = int(np.sum(y_test == idx))
        print(f"| {orig} | {idx} | {tr} | {va} | {te} | {tr + va + te} |")
    print(f"| **總計** | — | **{len(y_train)}** | **{len(y_val)}** | **{len(y_test)}** | **{len(y_train) + len(y_val) + len(y_test)}** |\n")


def plot_samples(X: np.ndarray, y: np.ndarray, save_path: str, samples_per_class: int = 4):
    """每個類別畫 4 張 28x28 灰階樣本，存成 figures/samples.png。"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    num_classes = 24
    # 排成 6 行 × 16 欄（每格放 1 個類別的 4 張圖，版面緊湊清晰）
    rows = 6
    cols = 4 * samples_per_class  # 4 classes per row * 4 samples = 16 columns
    fig, axes = plt.subplots(rows, cols, figsize=(16, 7.5))
    fig.subplots_adjust(wspace=0.08, hspace=0.45)

    for idx in range(num_classes):
        orig = IDX_TO_LABEL[idx]
        cls_indices = np.where(y == idx)[0][:samples_per_class]
        r = idx // 4
        c_start = (idx % 4) * samples_per_class
        for j, img_idx in enumerate(cls_indices):
            ax = axes[r, c_start + j]
            ax.imshow(X[img_idx, 0], cmap="gray", vmin=0.0, vmax=1.0)
            ax.axis("off")
            if j == 1:
                ax.set_title(f"Class {orig}", fontsize=9, loc="center", pad=3)

    fig.suptitle("Hand Gesture Samples (4 per Class, Original Labels 0–24 without 9)", fontsize=12)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"已儲存樣本圖至: {save_path}")


if __name__ == "__main__":
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = get_splits(DATA_DIR, seed=42)
    print_split_table(y_train, y_val, y_test)
    plot_samples(X_train, y_train, os.path.join(FIGURES_DIR, "samples.png"), samples_per_class=4)