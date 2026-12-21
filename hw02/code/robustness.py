import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import DATA_DIR, FIGURES_DIR, GestureDataset, get_dataloaders, get_splits
from models import CNN, MLP, count_parameters
from train import DEFAULT_SEEDS, RESULTS_DIR, evaluate, set_seed

MATCHED_HIDDEN_DIMS = (460, 128)  # 423,204 params (vs CNN 423,448, diff ~0.06%)
SHIFTS = [0, 1, 2, 3, 4]


def train_matched_mlp(
    seed: int,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    patience: int = 5,
    data_split_seed: int = 42,
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=DATA_DIR, batch_size=batch_size, seed=data_split_seed
    )

    model = MLP(input_dim=784, hidden_dims=MATCHED_HIDDEN_DIMS, num_classes=24).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    ckpt_path = os.path.join(RESULTS_DIR, f"mlp_matched_seed{seed}.pt")

    print(f"\n=== 訓練 Param-Matched MLP {MATCHED_HIDDEN_DIMS} (seed={seed}, device={device}) ===")
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()

        val_loss, val_acc, _, _, _ = evaluate(model, val_loader, criterion, device)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (best epoch: {best_epoch})")
                break

    train_time = time.time() - start_time

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    test_loss, test_acc, test_f1, _, _ = evaluate(model, test_loader, criterion, device)

    result = {
        "model": "mlp_matched",
        "hidden_dims": list(MATCHED_HIDDEN_DIMS),
        "seed": seed,
        "device": str(device),
        "params": count_parameters(model),
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "train_time_sec": float(train_time),
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "test_macro_f1": float(test_f1),
    }

    out_json = os.path.join(RESULTS_DIR, f"mlp_matched_seed{seed}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(
        f"[DONE] MLP-Matched seed={seed} | params={result['params']:,} | "
        f"best_epoch={best_epoch} | time={train_time:.2f}s | "
        f"test_acc={test_acc:.4f} | macro_f1={test_f1:.4f}"
    )
    return result


def shift_images_zero_pad(X: np.ndarray, dx: int = 0, dy: int = 0) -> np.ndarray:
    """水平向右平移 dx 像素、垂直向下平移 dy 像素，空出區域補 0（絕不環繞）。"""
    N, C, H, W = X.shape
    out = np.zeros_like(X)
    x_src_start = max(0, -dx)
    x_src_end = min(W, W - dx)
    x_dst_start = max(0, dx)
    x_dst_end = min(W, W + dx)

    y_src_start = max(0, -dy)
    y_src_end = min(H, H - dy)
    y_dst_start = max(0, dy)
    y_dst_end = min(H, H + dy)

    out[:, :, y_dst_start:y_dst_end, x_dst_start:x_dst_end] = X[
        :, :, y_src_start:y_src_end, x_src_start:x_src_end
    ]
    return out


@torch.no_grad()
def eval_model_on_array(model: nn.Module, X: np.ndarray, y: np.ndarray, device) -> float:
    model.eval()
    loader = DataLoader(GestureDataset(X, y), batch_size=256, shuffle=False)
    correct = 0
    total = 0
    for bx, by in loader:
        bx, by = bx.to(device), by.to(device)
        preds = model(bx).argmax(dim=1)
        correct += (preds == by).sum().item()
        total += by.size(0)
    return correct / total


def load_model_instance(model_key: str, seed: int, device) -> nn.Module:
    if model_key == "mlp":
        model = MLP(input_dim=784, hidden_dims=(512, 128), num_classes=24)
    elif model_key == "mlp_matched":
        model = MLP(input_dim=784, hidden_dims=MATCHED_HIDDEN_DIMS, num_classes=24)
    elif model_key == "cnn":
        model = CNN(num_classes=24)
    else:
        raise ValueError(f"未知模型: {model_key}")
    ckpt_path = os.path.join(RESULTS_DIR, f"{model_key}_seed{seed}.pt")
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    return model.to(device)


def run_all():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # 1. 訓練參數對照 MLP（若已存在結果檔則跳過以節省時間）
    for s in DEFAULT_SEEDS:
        json_path = os.path.join(RESULTS_DIR, f"mlp_matched_seed{s}.json")
        ckpt_path = os.path.join(RESULTS_DIR, f"mlp_matched_seed{s}.pt")
        if not (os.path.exists(json_path) and os.path.exists(ckpt_path)):
            train_matched_mlp(seed=s)
        else:
            print(f"略過已完成的 mlp_matched seed={s}")

    # 2. 印出三模型彙整表（Task A）
    model_keys = ["mlp", "mlp_matched", "cnn"]
    display_names = {
        "mlp": "MLP (784-512-128-24)",
        "mlp_matched": "MLP-Matched (784-460-128-24)",
        "cnn": "CNN (2x Conv-ReLU-Pool)",
    }

    loaded = {}
    for key in model_keys:
        runs = []
        for s in DEFAULT_SEEDS:
            with open(os.path.join(RESULTS_DIR, f"{key}_seed{s}.json"), "r", encoding="utf-8") as f:
                runs.append(json.load(f))
        loaded[key] = runs

    cnn_params = loaded["cnn"][0]["params"]
    print("\n### 三模型公平比較彙整表（3 個種子平均 ± 標準差）\n")
    print("| 模型 | 參數量 | 與 CNN 差距 | 訓練時間 (s) | Test Accuracy | Test Macro-F1 |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for key in model_keys:
        runs = loaded[key]
        params = runs[0]["params"]
        diff_pct = (params - cnn_params) / cnn_params * 100.0
        times = np.array([r["train_time_sec"] for r in runs])
        accs = np.array([r["test_acc"] for r in runs])
        f1s = np.array([r["test_macro_f1"] for r in runs])
        print(
            f"| {display_names[key]} | {params:,} | {diff_pct:+.2f}% | "
            f"{times.mean():.2f} ± {times.std():.2f} | "
            f"{accs.mean():.4f} ± {accs.std():.4f} | "
            f"{f1s.mean():.4f} ± {f1s.std():.4f} |"
        )

    # 3. 平移測試（Task B：水平與垂直 0–4 像素，補 0）
    _, _, (X_test, y_test) = get_splits(DATA_DIR, seed=42)

    shift_results = {"horizontal": {}, "vertical": {}}
    for direction in ["horizontal", "vertical"]:
        for key in model_keys:
            matrix = np.zeros((len(DEFAULT_SEEDS), len(SHIFTS)), dtype=np.float64)
            for si, s in enumerate(DEFAULT_SEEDS):
                model = load_model_instance(key, s, device)
                for pi, p in enumerate(SHIFTS):
                    dx, dy = (p, 0) if direction == "horizontal" else (0, p)
                    X_shifted = shift_images_zero_pad(X_test, dx=dx, dy=dy)
                    matrix[si, pi] = eval_model_on_array(model, X_shifted, y_test, device)
            shift_results[direction][key] = {
                "mean": matrix.mean(axis=0).tolist(),
                "std": matrix.std(axis=0).tolist(),
            }

    # 印出平移測試數據表
    for direction, title in [("horizontal", "水平向右平移"), ("vertical", "垂直向下平移")]:
        print(f"\n### 平移測試 Accuracy — {title}（補 0，3 個種子平均 ± 標準差）\n")
        header = "| 模型 | " + " | ".join(f"{p} px" for p in SHIFTS) + " |"
        sep = "| :--- | " + " | ".join("---:" for _ in SHIFTS) + " |"
        print(header)
        print(sep)
        for key in model_keys:
            means = shift_results[direction][key]["mean"]
            stds = shift_results[direction][key]["std"]
            cells = " | ".join(f"{m:.4f} ± {sd:.4f}" for m, sd in zip(means, stds))
            print(f"| {display_names[key]} | {cells} |")

    # 儲存 JSON 備查
    out_json = os.path.join(RESULTS_DIR, "shift_robustness.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(shift_results, f, indent=2)

    # 4. 繪製 figures/shift_robustness.png
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    styles = {
        "mlp": ("MLP (470,680)", "#1f77b4", "o", "-"),
        "mlp_matched": ("MLP-Matched (423,204)", "#2ca02c", "s", "--"),
        "cnn": ("CNN (423,448)", "#d62728", "^", "-"),
    }

    for ax, direction, title in zip(
        axes,
        ["horizontal", "vertical"],
        ["Horizontal Shift (Right, Zero-Pad)", "Vertical Shift (Down, Zero-Pad)"],
    ):
        for key in model_keys:
            label, color, marker, ls = styles[key]
            means = np.array(shift_results[direction][key]["mean"])
            stds = np.array(shift_results[direction][key]["std"])
            ax.plot(SHIFTS, means, label=label, color=color, marker=marker, linestyle=ls, linewidth=2)
            ax.fill_between(SHIFTS, means - stds, means + stds, color=color, alpha=0.12)
        ax.set_title(title)
        ax.set_xlabel("Shift Distance (pixels)")
        ax.set_xticks(SHIFTS)
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[0].set_ylabel("Test Accuracy")
    plt.tight_layout()
    fig_path = os.path.join(FIGURES_DIR, "shift_robustness.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n已儲存平移穩健性圖至: {fig_path}")


if __name__ == "__main__":
    run_all()