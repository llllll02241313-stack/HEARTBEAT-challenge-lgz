# -*- coding: utf-8 -*-
"""QLoRA adapter 评测 (与 zero-shot 诊断完全相同的官方 chat+max_new_tokens=1 流程)。

输入源:
  --src npz:PATH   本地 npz (trainval256 等, 字段: sample_id/gt/prompt/options/audio/ref)
  --src dev        全部 Dev (GT 来自 dev_ground_truth.jsonl, 仅评测使用)
输出: jsonl 逐条 (断点续跑), 末尾打印 HB/MC/Full 准确率、D 预测比例、显存峰值、耗时。
"""
import os
os.environ.update(USE_TF="0", TRANSFORMERS_NO_TF="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(r"D:\具身大作业\HEARTBEAT_challenge_baseline-main")
sys.path.insert(0, str(BASE))
import venus_zeroshot as vz
from venus_diag_hb import RawLogitCapture


def load_npz_samples(path):
    d = np.load(path, allow_pickle=True)
    out = []
    for i, raw in enumerate(d["records"]):
        r = json.loads(str(raw))
        ref = d["ref"][i]
        out.append({"sample_id": r["sample_id"], "gt": r.get("gt") or r.get("answer"),
                    "task": r.get("task") or ("HB" if all(
                        k in " ".join(str(v).upper() for v in (r.get("options") or {}).values())
                        for k in ["WAIT", "RESPOND"]) else "MC"),
                    "prompt": r["prompt"], "options": r["options"],
                    "audio": bytes(d["audio"][i]),
                    "ref": bytes(ref) if ref is not None else None})
    return out


def load_dev_samples():
    reader = vz.DevReader()
    idx_map = {}
    for i in range(reader.num_rows):
        raw = reader.read_row_json(i)
        raw = raw if isinstance(raw, dict) else json.loads(raw)
        idx_map[raw["sample_id"]] = i
    gt = {}
    for l in open(BASE / "outputs" / "metadata" / "dev_ground_truth.jsonl", encoding="utf-8"):
        r = json.loads(l)
        gt[r["sample_id"]] = r
    out = []
    for sid, g in gt.items():
        raw = reader.read_row_json(idx_map[sid])
        row = vz.DevReader.resolve_media(raw, reader)
        ref = row.get("assistant_reference_audio")
        out.append({"sample_id": sid, "gt": g["answer"], "task": g["task_type"],
                    "prompt": row["prompt"], "options": row["options"],
                    "audio": row["audio"]["bytes"],
                    "ref": (ref or {}).get("bytes") if isinstance(ref, dict) else None})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dev | npz:PATH")
    ap.add_argument("--adapter", default=None, help="LoRA adapter 目录; 缺省=zero-shot 对照")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    samples = (load_dev_samples() if args.src == "dev"
               else load_npz_samples(args.src[4:]))
    if args.limit:
        samples = samples[:args.limit]
    print(f"[eval] src={args.src} n={len(samples)} adapter={args.adapter}")

    class _Q:
        quant = True
        device = "auto"
    model, tokenizer, processor = vz.load_model(_Q())
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
        print("[eval] adapter loaded")
    model.eval()

    tok_ids = {}
    for k in "ABCD":
        ids = tokenizer(k, add_special_tokens=False).input_ids
        assert len(ids) == 1, f"token {k} -> {ids}"
        tok_ids[k] = ids[0]

    import torch
    out_f = Path(args.out)
    out_f.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_f.exists():
        for l in open(out_f, encoding="utf-8"):
            try:
                done.add(json.loads(l)["sample_id"])
            except Exception:
                pass
    todo = [s for s in samples if s["sample_id"] not in done]
    print(f"[eval] 待评 {len(todo)}/{len(samples)} → {out_f}")

    lm_head = model.get_output_embeddings()
    t0_all = time.time()
    for i, s in enumerate(todo):
        content = []
        if s["ref"]:
            content.extend(["以下是助手声音参考：", vz.decode_audio(s["ref"]), "以下是待判断对话："])
        pcm = vz.decode_audio(s["audio"])
        mcq = vz.mcq_prompt({"prompt": s["prompt"], "options": s["options"]})
        content.extend([pcm, mcq])
        raw = RawLogitCapture()
        h = lm_head.register_forward_hook(raw)
        t0 = time.time()
        try:
            with torch.inference_mode():
                text = model.chat(
                    msgs=[{"role": "user", "content": content}],
                    tokenizer=tokenizer, processor=processor,
                    do_sample=False, num_beams=1, max_new_tokens=1,
                    generate_audio=False, enable_thinking=False,
                    merge_audio_from_same_content=False, max_inp_length=16000)
        except Exception as e:
            h.remove()
            rec = {"sample_id": s["sample_id"], "task": s["task"], "gt": s["gt"],
                   "error": f"{type(e).__name__}: {e}"}
            with open(out_f, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue
        h.remove()
        lg = raw.logits
        logits = {k: round(float(lg[tok_ids[k]]), 3) for k in "ABCD"}
        pred = max("ABCD", key=lambda k: logits[k])
        rec = {"sample_id": s["sample_id"], "task": s["task"], "gt": s["gt"],
               "pred": pred, "logits": logits, "raw_output": str(text).strip(),
               "audio_sec": round(len(pcm) / 16000, 1),
               "elapsed": round(time.time() - t0, 1)}
        with open(out_f, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if (i + 1) % 32 == 0:
            print(f"[eval] {i+1}/{len(todo)} ({time.time()-t0_all:.0f}s)", flush=True)

    rows = [json.loads(l) for l in open(out_f, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if "pred" in r]
    def acc(rs):
        return (sum(r["pred"] == r["gt"] for r in rs), len(rs))
    hb = [r for r in rows if r["task"] == "HB"]
    mc = [r for r in rows if r["task"] == "MC"]
    dcnt = sum(r["pred"] == "D" for r in rows)
    a1, n1 = acc(hb); a2, n2 = acc(mc); a3, n3 = acc(rows)
    peak = torch.cuda.max_memory_allocated() / 2**30
    summary = {"src": args.src, "adapter": args.adapter,
               "HB": f"{a1}/{n1}={a1/max(n1,1):.1%}",
               "MC": f"{a2}/{n2}={a2/max(n2,1):.1%}",
               "Full": f"{a3}/{n3}={a3/max(n3,1):.1%}",
               "D_pred_ratio": f"{dcnt/max(n3,1):.1%}",
               "errors": len(samples) - len(rows),
               "peak_gb": round(peak, 2), "total_s": round(time.time() - t0_all, 1)}
    print("=" * 30)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    sf = out_f.with_name(out_f.stem + "_summary.json")
    sf.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
