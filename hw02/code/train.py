import argparse
import json
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from data import DATA_DIR, FIGURES_DIR, ORIGINAL_LABELS, get_dataloaders
from models import CNN, MLP, count_parameters

RESULTS_DIR = os.path.join("results")
DEFAULT_SEEDS = [0, 1, 2]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(model_name: str) -> nn.Module:
    if model_name == "mlp":
        return MLP(input_dim=784, hidden_dims=(512, 128), num_classes=24)
    elif model_name == "cnn":
        return CNN(num_classes=24)
    else:
        raise ValueError(f"不支援的模型名稱: {model_name}")


@torch.no_grad()
def evaluate(model: nn.Module, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        loss = criterion(logits, y)
        total_loss += loss.item() * X.size(0)
        preds = logits.argmax(dim=1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(y.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    return avg_loss, acc, macro_f1, y_true, y_pred


def train_one(
    model_name: str,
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

    model = build_model(model_name).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    ckpt_path = os.path.join(RESULTS_DIR, f"{model_name}_seed{seed}.pt")

    print(f"\n=== 訓練 {model_name.upper()} (seed={seed}, device={device}) ===")
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * X.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += X.size(0)

        train_loss = running_loss / total
        train_acc = correct / total
        val_loss, val_acc, _, _, _ = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} acc={val_acc:.4f}"
        )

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

    # 載入驗證集最佳權重，在自留測試集評估一次
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    test_loss, test_acc, test_f1, y_true, y_pred = evaluate(
        model, test_loader, criterion, device
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(24)))

    result = {
        "model": model_name,
        "seed": seed,
        "device": str(device),
        "params": count_parameters(model),
        "epochs_run": len(history["train_loss"]),
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "train_time_sec": float(train_time),
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "test_macro_f1": float(test_f1),
        "hyperparams": {
            "optimizer": "Adam",
            "lr": lr,
            "batch_size": batch_size,
            "max_epochs": epochs,
            "patience": patience,
            "data_split_seed": data_split_seed,
        },
        "history": history,
        "confusion_matrix": cm.tolist(),
    }

    out_json = os.path.join(RESULTS_DIR, f"{model_name}_seed{seed}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(
        f"[DONE] {model_name.upper()} seed={seed} | "
        f"best_epoch={best_epoch} | time={train_time:.2f}s | "
        f"test_acc={test_acc:.4f} | macro_f1={test_f1:.4f}"
    )
    return result


def summarize_and_plot(seeds):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    loaded = {"mlp": [], "cnn": []}

    for name in ["mlp", "cnn"]:
        for s in seeds:
            path = os.path.join(RESULTS_DIR, f"{name}_seed{s}.json")
            if not os.path.exists(path):
                raise FileNotFoundError(f"找不到 {path}，請先執行該 seed 的訓練。")
            with open(path, "r", encoding="utf-8") as f:
                loaded[name].append(json.load(f))

    # 1. 印出 mean ± std 彙整表（Markdown 格式）
    print("\n### MLP vs. CNN 測試集表現彙整（3 個種子平均 ± 標準差）\n")
    print("| 模型 | 參數量 | 訓練時間 (s) | Test Accuracy | Test Macro-F1 | Device |")
    print("| :--- | ---: | ---: | ---: | ---: | :---: |")
    for name in ["mlp", "cnn"]:
        runs = loaded[name]
        params = runs[0]["params"]
        device = runs[0]["device"]
        times = np.array([r["train_time_sec"] for r in runs])
        accs = np.array([r["test_acc"] for r in runs])
        f1s = np.array([r["test_macro_f1"] for r in runs])
        print(
            f"| {name.upper()} | {params:,} | "
            f"{times.mean():.2f} ± {times.std():.2f} | "
            f"{accs.mean():.4f} ± {accs.std():.4f} | "
            f"{f1s.mean():.4f} ± {f1s.std():.4f} | {device} |"
        )

    # 印出各 seed 最佳表現，方便後續挑最佳模型
    print("\n各 seed 明細：")
    for name in ["mlp", "cnn"]:
        for r in loaded[name]:
            print(
                f"  - {name.upper()} seed={r['seed']}: "
                f"best_epoch={r['best_epoch']}, val_loss={r['best_val_loss']:.4f}, "
                f"test_acc={r['test_acc']:.4f}, macro_f1={r['test_macro_f1']:.4f}, "
                f"time={r['train_time_sec']:.2f}s"
            )

    # 2. 繪製 figures/loss_curves.png（取 seed=0 為代表曲線，標示清楚圖例與座標軸）
    mlp_run = loaded["mlp"][0]
    cnn_run = loaded["cnn"][0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    e_mlp = range(1, len(mlp_run["history"]["train_loss"]) + 1)
    e_cnn = range(1, len(cnn_run["history"]["train_loss"]) + 1)

    axes[0].plot(e_mlp, mlp_run["history"]["train_loss"], label="MLP Train", color="#1f77b4", linestyle="-")
    axes[0].plot(e_mlp, mlp_run["history"]["val_loss"], label="MLP Val", color="#1f77b4", linestyle="--")
    axes[0].plot(e_cnn, cnn_run["history"]["train_loss"], label="CNN Train", color="#d62728", linestyle="-")
    axes[0].plot(e_cnn, cnn_run["history"]["val_loss"], label="CNN Val", color="#d62728", linestyle="--")
    axes[0].set_title(f"Loss Curves (seed={seeds[0]})")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(e_mlp, mlp_run["history"]["train_acc"], label="MLP Train", color="#1f77b4", linestyle="-")
    axes[1].plot(e_mlp, mlp_run["history"]["val_acc"], label="MLP Val", color="#1f77b4", linestyle="--")
    axes[1].plot(e_cnn, cnn_run["history"]["train_acc"], label="CNN Train", color="#d62728", linestyle="-")
    axes[1].plot(e_cnn, cnn_run["history"]["val_acc"], label="CNN Val", color="#d62728", linestyle="--")
    axes[1].set_title(f"Accuracy Curves (seed={seeds[0]})")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    loss_path = os.path.join(FIGURES_DIR, "loss_curves.png")
    plt.savefig(loss_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n已儲存曲線圖至: {loss_path}")

    # 3. 繪製 figures/confusion_matrices.png（兩張必須使用相同色階）
    cm_mlp = np.array(mlp_run["confusion_matrix"])
    cm_cnn = np.array(cnn_run["confusion_matrix"])
    vmax = int(max(cm_mlp.max(), cm_cnn.max()))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    tick_labels = [str(c) for c in ORIGINAL_LABELS]

    im0 = axes[0].imshow(cm_mlp, cmap="Blues", vmin=0, vmax=vmax)
    axes[0].set_title(f"MLP Confusion Matrix (seed={seeds[0]}, acc={mlp_run['test_acc']:.4f})")
    axes[0].set_xlabel("Predicted Class (Original Label)")
    axes[0].set_ylabel("True Class (Original Label)")
    axes[0].set_xticks(range(24))
    axes[0].set_yticks(range(24))
    axes[0].set_xticklabels(tick_labels, fontsize=7)
    axes[0].set_yticklabels(tick_labels, fontsize=7)

    im1 = axes[1].imshow(cm_cnn, cmap="Blues", vmin=0, vmax=vmax)
    axes[1].set_title(f"CNN Confusion Matrix (seed={seeds[0]}, acc={cnn_run['test_acc']:.4f})")
    axes[1].set_xlabel("Predicted Class (Original Label)")
    axes[1].set_ylabel("True Class (Original Label)")
    axes[1].set_xticks(range(24))
    axes[1].set_yticks(range(24))
    axes[1].set_xticklabels(tick_labels, fontsize=7)
    axes[1].set_yticklabels(tick_labels, fontsize=7)

    cbar = fig.colorbar(im1, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02)
    cbar.set_label("Sample Count")

    cm_path = os.path.join(FIGURES_DIR, "confusion_matrices.png")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"已儲存混淆矩陣至: {cm_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HW02 MLP vs. CNN 訓練與評估程式")
    parser.add_argument("--model", choices=["mlp", "cnn"], help="要訓練的模型")
    parser.add_argument("--seed", type=int, default=0, help="初始化隨機種子")
    parser.add_argument("--epochs", type=int, default=20, help="最大 epoch 數")
    parser.add_argument("--batch_size", type=int, default=64, help="batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument("--patience", type=int, default=5, help="early stopping patience")
    parser.add_argument("--plot", action="store_true", help="彙整 3 個種子結果並產生圖表")
    args = parser.parse_args()

    if args.plot:
        summarize_and_plot(DEFAULT_SEEDS)
    elif args.model:
        train_one(
            model_name=args.model,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
        )
    else:
        parser.error("請指定 --model mlp|cnn 或 --plot")