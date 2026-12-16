# -*- coding: utf-8 -*-
"""生成 Track I Task1 官方格式提交文件:
predictions.jsonl (sample_id/prediction/raw_output/answer/correct/has_reference) + metrics.json
数据源: qlora_train3/dev_predictions.jsonl (best_adapter_s512, Dev1000)"""
import json
import sys
from pathlib import Path

BASE = Path(r"D:\具身大作业\HEARTBEAT_challenge_baseline-main")
sys.path.insert(0, str(BASE))

PRED = BASE / "outputs" / "venus_zeroshot" / "qlora_train3" / "dev_predictions.jsonl"
OUT_DIR = BASE / "交付物" / "track1_task1_submission"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# has_reference 需回源 parquet (CPU-only, 不加载模型)
import os
os.environ.update(USE_TF="0", TRANSFORMERS_NO_TF="1")
from venus_qlora_eval import load_dev_samples
has_ref = {r["sample_id"]: bool(r["ref"]) for r in load_dev_samples()}
print(f"[ref] dev 样本含参考音频: {sum(has_ref.values())}/{len(has_ref)}", flush=True)

rows = [json.loads(x) for x in PRED.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
assert len(rows) == 1000, f"预测条数异常: {len(rows)}"
missing = [r["sample_id"] for r in rows if r["sample_id"] not in has_ref]
assert not missing, f"sample_id 无法对齐: {missing[:5]}"

items, n_ok = [], 0
for r in rows:
    correct = r["pred"] == r["gt"]
    n_ok += correct
    items.append({"sample_id": r["sample_id"], "prediction": r["pred"],
                  "raw_output": r["pred"],  # 判别式评测: 由 ABCD logits argmax 而非生成文本
                  "answer": r["gt"], "correct": correct,
                  "has_reference": has_ref[r["sample_id"]]})
with open(OUT_DIR / "predictions.jsonl", "w", encoding="utf-8") as f:
    for it in items:
        f.write(json.dumps(it, ensure_ascii=False) + "\n")

hb = [r for r in rows if r["task"] == "HB"]
mc = [r for r in rows if r["task"] == "MC"]
metrics = {
    "top1_accuracy": round(n_ok / len(rows), 4),
    "n": len(rows),
    "HB_acc": round(sum(r["pred"] == r["gt"] for r in hb) / len(hb), 4),
    "MC_acc": round(sum(r["pred"] == r["gt"] for r in mc) / len(mc), 4),
    "adapter": str(BASE / "outputs" / "venus_zeroshot" / "qlora_train3" / "best_adapter_s512"),
    "eval_path": "forward-only (fwd/chat 一致性 12/12 已验证, max|Δlogit|=0.25)",
    "zeroshot_baseline_full": 0.423,
}
(OUT_DIR / "metrics.json").write_text(
    json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"[done] {OUT_DIR / 'predictions.jsonl'}  n={len(items)} top1={metrics['top1_accuracy']}", flush=True)
