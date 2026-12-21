import argparse
import csv
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from data import (
    DATA_DIR,
    FIGURES_DIR,
    IDX_TO_LABEL,
    GestureDataset,
    get_splits,
    load_test_csv,
)
from models import CNN, MLP
from train import DEFAULT_SEEDS, RESULTS_DIR


def load_best_model(model_name: str, device, seed: int = None):
    if seed is None:
        best_seed = None
        best_val_loss = float("inf")
        for s in DEFAULT_SEEDS:
            json_path = os.path.join(RESULTS_DIR, f"{model_name}_seed{s}.json")
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if meta["best_val_loss"] < best_val_loss:
                best_val_loss = meta["best_val_loss"]
                best_seed = s
        seed = best_seed

    if model_name == "mlp":
        model = MLP(input_dim=784, hidden_dims=(512, 128), num_classes=24)
    elif model_name == "cnn":
        model = CNN(num_classes=24)
    else:
        raise ValueError(f"不支援的模型: {model_name}")

    ckpt_path = os.path.join(RESULTS_DIR, f"{model_name}_seed{seed}.pt")
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.to(device).eval()
    return model, seed


@torch.no_grad()
def predict_array(model, X: np.ndarray, device):
    loader = DataLoader(GestureDataset(X), batch_size=256, shuffle=False)
    preds = []
    probs = []
    for bx in loader:
        bx = bx.to(device)
        logits = model(bx)
        p = torch.softmax(logits, dim=1)
        conf, idx = p.max(dim=1)
        preds.append(idx.cpu().numpy())
        probs.append(conf.cpu().numpy())
    return np.concatenate(preds), np.concatenate(probs)


def generate_submission(model_name: str, device, out_path: str, seed: int = None):
    sample_path = os.path.join(DATA_DIR, "SampleSubmission.csv")
    test_path = os.path.join(DATA_DIR, "test_data.csv")

    # 讀取 SampleSubmission.csv 的欄位名與 ID 欄
    with open(sample_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    id_col, label_col = header[0], header[1]
    ids = [r[0] for r in rows]

    X_test = load_test_csv(test_path)
    assert len(X_test) == len(ids), (
        f"test_data.csv ({len(X_test)}) 與 SampleSubmission.csv ({len(ids)}) 筆數不一致！"
    )

    model, used_seed = load_best_model(model_name, device, seed=seed)
    pred_indices, _ = predict_array(model, X_test, device)

    # 反查映射回原始標籤 (0–24，不含 9)
    pred_orig = [IDX_TO_LABEL[int(i)] for i in pred_indices]
    assert 9 not in pred_orig, "錯誤：預測結果中不應出現標籤 9！"

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([id_col, label_col])
        for row_id, label in zip(ids, pred_orig):
            writer.writerow([row_id, label])

    unique_labels = sorted(set(pred_orig))
    print(f"\n=== Kaggle 提交檔產生完成 ===")
    print(f"使用模型   : {model_name.upper()} (seed={used_seed})")
    print(f"輸出檔案   : {out_path}")
    print(f"欄位名稱   : {id_col}, {label_col}")
    print(f"預測總筆數 : {len(pred_orig)}")
    print(f"出現類別數 : {len(unique_labels)} (範圍 {unique_labels[0]}–{unique_labels[-1]}，不含 9: {9 not in unique_labels})")
    print(f"前 5 筆預覽: {list(zip(ids[:5], pred_orig[:5]))}")


def plot_misclassified(device, model_name: str = "mlp", seed: int = 0, max_show: int = 16):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    _, _, (X_test, y_test) = get_splits(DATA_DIR, seed=42)
    model, used_seed = load_best_model(model_name, device, seed=seed)

    pred_indices, confs = predict_array(model, X_test, device)
    wrong_idx = np.where(pred_indices != y_test)[0]

    print(f"\n=== 自留測試集誤分類分析 ({model_name.upper()} seed={used_seed}) ===")
    print(f"誤分類筆數 : {len(wrong_idx)} / {len(y_test)} (Accuracy = {1 - len(wrong_idx)/len(y_test):.4f})")

    if len(wrong_idx) == 0:
        print("該模型在自留測試集上無誤分類樣本，略過繪圖。")
        return

    # 統計常見混淆對 (True -> Pred)
    pair_counts = {}
    for i in wrong_idx:
        pair = (IDX_TO_LABEL[int(y_test[i])], IDX_TO_LABEL[int(pred_indices[i])])
        pair_counts[pair] = pair_counts.get(pair, 0) + 1
    print("混淆類別對明細 (True -> Pred : 次數):")
    for (t, p), c in sorted(pair_counts.items(), key=lambda x: -x[1]):
        print(f"  - Class {t} -> Class {p} : {c} 筆")

    show_idx = wrong_idx[:max_show]
    n = len(show_idx)
    cols = min(4, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.8))
    axes = np.array(axes).reshape(-1)

    for ax in axes:
        ax.axis("off")

    for k, i in enumerate(show_idx):
        t_orig = IDX_TO_LABEL[int(y_test[i])]
        p_orig = IDX_TO_LABEL[int(pred_indices[i])]
        conf = confs[i]
        axes[k].imshow(X_test[i, 0], cmap="gray", vmin=0.0, vmax=1.0)
        axes[k].set_title(f"True: {t_orig} | Pred: {p_orig}\n(conf={conf:.2f})", fontsize=9, color="#b22222")
        axes[k].axis("off")

    fig.suptitle(
        f"Misclassified Held-Out Test Samples ({model_name.upper()}, seed={used_seed}, {n}/{len(wrong_idx)} shown)",
        fontsize=11,
    )
    plt.tight_layout()
    save_path = os.path.join(FIGURES_DIR, "misclassified.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"已儲存誤分類樣本圖至: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HW02 預測輸出與誤分類分析")
    parser.add_argument("--model", choices=["mlp", "cnn"], default="cnn", help="用於產生 submission.csv 的模型")
    parser.add_argument("--seed", type=int, default=None, help="指定種子（預設自動挑 val_loss 最低者）")
    parser.add_argument("--out", default="submission.csv", help="輸出 CSV 路徑")
    parser.add_argument("--error_model", choices=["mlp", "cnn"], default="mlp", help="用於畫誤分類圖的模型")
    parser.add_argument("--error_seed", type=int, default=0, help="用於畫誤分類圖的種子")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generate_submission(args.model, device, args.out, seed=args.seed)
    plot_misclassified(device, model_name=args.error_model, seed=args.error_seed)