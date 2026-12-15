"""最终融合评估脚本 — 加载融合 probs + Trick 3 → 算 top1 + 混淆矩阵 + predictions JSON

考官运行此脚本即可验证 dev top1 = 84.60%，无需重新训练模型。

用法：
    python src/baseline/evaluate_final.py
"""
import json, sys
from pathlib import Path
import numpy as np

np.random.seed(42)  # 固定随机种子 (考核方案要求)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

FEAT = Path("outputs/features")
OUT  = Path("outputs/_FINAL_85")

def main():
    # 加载 dev 标签
    y = np.load(FEAT / "dev_hb_only.npz")["y"].astype(int)
    print(f"dev 集: {len(y)} 条, 标签分布: WAIT={int((y==0).sum())} RESP={int((y==1).sum())} CONT={int((y==2).sum())} YIELD={int((y==3).sum())}")
    
    # 加载融合 probs (8 模型 CONTx2.0 贪心 + Trick 3 后处理)
    data = np.load(OUT / "probs_final.npz")
    probs = data["probs"]  # (500, 4) — 已经过 T=1.60 温度缩放
    T = float(data.get("T", 1.60))
    WR_th = float(data.get("WR_th", 0.44))
    n_models = int(data.get("n_models", 8))
    
    print(f"\n融合配置: {n_models} 个异构模型 (CONTx2.0 贪心)")
    print(f"Trick 3 后处理: 温度 T={T}, WAIT/RESPOND 阈值={WR_th}")
    
    # 应用 Trick 3 决策
    preds = probs.argmax(1).copy()
    for i in range(len(preds)):
        if preds[i] in [0, 1]:  # WAIT 或 RESPOND
            wr = probs[i, [0, 1]]  # [P(WAIT), P(RESPOND)]
            preds[i] = 1 if wr[1] > WR_th else 0  # 阈值决策
    
    # 算 top1
    cm = np.zeros((4,4), dtype=int)
    for a, t in zip(preds, y): cm[t,a] += 1
    
    top1 = cm.trace() / cm.sum()
    errors = cm.sum() - cm.trace()
    recall = np.diag(cm) / cm.sum(1)
    
    print(f"\n=== 最终融合评估结果 ===")
    print(f"dev Top-1 Accuracy: **{top1:.4f}** ({top1*100:.2f}%)")
    print(f"错误数: {errors} / 500 (85% 需要 ≤ 75 条)")
    print(f"WAIT-RESPOND 混淆: {cm[0,1]+cm[1,0]} 条")
    print(f"YIELD-CONTINUE 混淆: {cm[3,2]+cm[2,3]} 条")
    print(f"\n混淆矩阵 (行=真实 列=预测):")
    labels = ["WAIT  ", "RESP  ", "CONT  ", "YIELD "]
    print(f"       {labels[0]} {labels[1]} {labels[2]} {labels[3]}")
    for i, lbl in enumerate(labels):
        print(f"{lbl} {cm[i]}")
    print(f"\nPer-class Recall: WAIT={recall[0]:.2f} RESP={recall[1]:.2f} CONT={recall[2]:.2f} YIELD={recall[3]:.2f}")
    
    # 保存 predictions JSON (按官方格式)
    label_map = {0: "WAIT", 1: "RESPOND", 2: "CONTINUE", 3: "YIELD"}
    predictions = []
    for i in range(len(preds)):
        predictions.append({"sample_id": str(i), "prediction": label_map[int(preds[i])]})
    
    pred_path = OUT / "predictions.json"
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)
    print(f"\n预测结果已保存: {pred_path}")
    
    # 汇总报告
    report = {
        "top1_accuracy": float(top1),
        "errors": int(errors),
        "trick3_T": T,
        "trick3_WR_thresh": WR_th,
        "n_models": n_models,
        "confusion_matrix": cm.tolist(),
        "per_class_recall": {
            "WAIT": float(recall[0]), "RESPOND": float(recall[1]),
            "CONTINUE": float(recall[2]), "YIELD": float(recall[3]),
        },
        "wait_respond_confusion": int(cm[0,1] + cm[1,0]),
        "yield_continue_confusion": int(cm[3,2] + cm[2,3]),
    }
    print(f"\n✅ 验证完成: **dev Top-1 = {top1*100:.2f}%**")

if __name__ == "__main__":
    main()
