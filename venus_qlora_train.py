# -*- coding: utf-8 -*-
"""第一轮正式 QLoRA 训练 (合规: 仅官方 Train 256 条, Dev 绝不参与)。

配置 (用户指定):
  Train HB 128 (ABCD 各32) + Train MC 128 = 256 条, 1 epoch
  LoRA rank4 / alpha8 / 末8层 q_proj,v_proj / dropout 0.05
  lr=5e-5, batch_size=1, grad_accum=8 (32 个 optimizer step)
  gradient_checkpointing=True (非重入), NF4 double quant 基座,
  冻结 apm/resampler/audio_projection, 监督位置 logits (logits_to_keep)
  从干净初始 adapter 开始 (不加载任何冒烟产物); 每 8 个 optimizer step 存 checkpoint。
断点续跑: state.json 记录 micro_done; 恢复时加载最新 checkpoint adapter。
"""
import os
os.environ.update(USE_TF="0", TRANSFORMERS_NO_TF="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(r"D:\具身大作业\HEARTBEAT_challenge_baseline-main")
sys.path.insert(0, str(BASE))
import venus_zeroshot as vz
from venus_qlora_smoke import (flatten_msgs, build_batch, setup_lora, fwd_loss,
                               install_prefix_detach, grad_stats, mem)

RANK, ALPHA, N_LAYERS = 4, 8, 8
LR, ACC = 5e-5, 8
CKPT_EVERY = 8


def load_npz(path):
    d = np.load(path, allow_pickle=True)
    recs = []
    for i, raw in enumerate(d["records"]):
        r = json.loads(str(raw))
        r["audio"] = bytes(d["audio"][i])
        ref = d["ref"][i]
        r["ref"] = bytes(ref) if ref is not None else None
        recs.append(r)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(BASE / "outputs" / "venus_zeroshot" / "train256.npz"))
    ap.add_argument("--out", default=str(BASE / "outputs" / "venus_zeroshot" / "qlora_train1"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rank", type=int, default=RANK)
    ap.add_argument("--alpha", type=int, default=ALPHA)
    ap.add_argument("--layers", type=int, default=N_LAYERS)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--accum", type=int, default=ACC)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--ckpt-every", type=int, default=CKPT_EVERY)
    args = ap.parse_args()
    RANK_, ALPHA_, NL_, LR_, ACC_, CKPT_EVERY_ = (
        args.rank, args.alpha, args.layers, args.lr, args.accum, args.ckpt_every)
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    state_f, log_f = OUT / "state.json", OUT / "train_log.jsonl"

    import torch
    free, total = torch.cuda.mem_get_info()
    print(f"[gpu] free={free/2**30:.2f}/{total/2**30:.2f}GB")
    if free < 6.5 * 2**30:
        print("❌ GPU 空闲显存不足"); return

    records = load_npz(args.data)
    random.seed(args.seed)
    order = list(range(len(records)))
    random.shuffle(order)
    seq = order * args.epochs
    n_opt_total = len(seq) // ACC_
    print(f"[data] {len(records)} 条 ×{args.epochs} epoch = {len(seq)} micro, "
          f"grad_accum={ACC_} → {n_opt_total} optimizer steps")

    class _Q:
        quant = True
        device = "auto"
    model, tokenizer, processor = vz.load_model(_Q())
    model.get_vision_embedding = lambda data: [[] for _ in data["input_ids"]]
    model.train()

    # 断点恢复: 加载最新 checkpoint 的 adapter 权重; 否则干净初始化
    micro_done, opt_step = 0, 0
    ckpts = sorted(OUT.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if state_f.exists():
        st = json.loads(state_f.read_text(encoding="utf-8"))
        micro_done, opt_step = st["micro_done"], st["opt_step"]
        print(f"[resume] micro_done={micro_done} opt_step={opt_step} ckpt={ckpts[-1] if ckpts else None}")

    if ckpts:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(ckpts[-1]), is_trainable=True)
        peft = model
        peft.base_model.model.llm.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        peft.base_model.model.llm.config.use_cache = False
        peft.base_model.model.llm.model.config.use_cache = False
        first = peft.base_model.model.llm.config.num_hidden_layers - NL_
        peft.print_trainable_parameters()
    else:
        peft, first = setup_lora(model, RANK_, ALPHA_, NL_)
    handles = install_prefix_detach(peft.base_model.model.llm.model, first)

    trainable = [p for p in peft.parameters() if p.requires_grad]
    print(f"[params] 可训练: {sum(p.numel() for p in trainable)/1e6:.2f}M")
    from bitsandbytes.optim import PagedAdamW8bit
    opt = PagedAdamW8bit(trainable, lr=LR_)
    print(f"[opt] PagedAdamW8bit lr={LR_}")
    tok_ids = {kv: tokenizer(kv, add_special_tokens=False).input_ids[0] for kv in "ABCD"}

    device = next(model.llm.parameters()).device
    torch.cuda.reset_peak_memory_stats()
    t_run, acc_losses = time.time(), []
    acc_abcd = []
    skipped = []
    print(f"[train] 开始, 从第 {micro_done} 个 micro-step 续跑", flush=True)

    for mi in range(micro_done, len(seq)):
        rec = records[seq[mi]]
        t0 = time.time()
        data = loss = None
        try:
            data, sup, s, L, m, k = build_batch(model, processor, tokenizer, device, rec)
            loss, res = fwd_loss(peft, data, s, L, sup, m, False, torch)
            lv = float(loss.detach())
            # ABCD 监测: 行0 = 位置 s-1 (tts_bos), 预测 tail[0]=答案字母, 与推理条件一致
            lg0 = res.logits[0, 0].float()
            abcd = torch.stack([lg0[tok_ids[kv]] for kv in "ABCD"])
            gi = "ABCD".index(str(rec.get("gt") or rec["answer"]).strip()[:1])
            abcd_ce = float(torch.nn.functional.cross_entropy(
                abcd.unsqueeze(0), torch.tensor([gi], device=lg0.device)))
            p_gt = float(torch.softmax(abcd, dim=-1)[gi])
            del res
            (loss / ACC_).backward()
        except torch.cuda.OutOfMemoryError as e:
            print(f"[OOM] sid={rec['sample_id']}: {e}", flush=True)
            data = loss = None
            torch.cuda.empty_cache()
            skipped.append(rec["sample_id"])
            state_f.write_text(json.dumps({"micro_done": mi + 1, "opt_step": opt_step,
                                           "skipped": skipped}), encoding="utf-8")
            continue  # 跳过该条, 不截断音频; 其余样本继续
        if not np.isfinite(lv):
            print(f"[WARN] sid={rec['sample_id']} loss 非有限, 跳过", flush=True)
            data = loss = None
            continue
        acc_losses.append(lv)
        acc_abcd.append((abcd_ce, p_gt))
        del data, loss
        if (mi + 1) % ACC_ == 0:
            n_g, gn, _ = grad_stats(peft, torch)
            opt.step()
            snap_ok = gn == gn  # nan 检查
            opt.zero_grad(set_to_none=True)
            opt_step += 1
            mean_loss = sum(acc_losses) / len(acc_losses)
            mean_abcd = sum(a for a, _ in acc_abcd) / len(acc_abcd)
            mean_pgt = sum(p for _, p in acc_abcd) / len(acc_abcd)
            item = {"opt_step": opt_step, "micro": mi + 1,
                    "loss_mean": round(mean_loss, 5),
                    "abcd_ce": round(mean_abcd, 5), "p_gt": round(mean_pgt, 5),
                    "losses": [round(x, 4) for x in acc_losses],
                    "grad_norm": round(gn, 4), "grad_finite": bool(snap_ok),
                    "elapsed_s": round(time.time() - t_run, 1)}
            with open(log_f, "a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(f"[opt {opt_step}/{n_opt_total}] loss={mean_loss:.4f} "
                  f"abcdCE={mean_abcd:.3f} P(GT)={mean_pgt:.4f} gnorm={gn:.3f} "
                  f"({item['elapsed_s']}s)", flush=True)
            acc_losses, acc_abcd = [], []
            if opt_step % CKPT_EVERY_ == 0:
                ck = OUT / f"checkpoint-{opt_step}"
                peft.save_pretrained(ck)
            state_f.write_text(json.dumps({"micro_done": mi + 1, "opt_step": opt_step,
                                           "skipped": skipped}), encoding="utf-8")

    # 收尾: 不足一个累积组的残余梯度也执行最后一步 (256%8==0 时不会触发)
    if acc_losses:
        _, gn, _ = grad_stats(peft, torch)
        opt.step(); opt.zero_grad(set_to_none=True)
        opt_step += 1
        item = {"opt_step": opt_step, "micro": len(seq),
                "loss_mean": round(sum(acc_losses)/len(acc_losses), 5),
                "abcd_ce": round(sum(a for a, _ in acc_abcd)/len(acc_abcd), 5),
                "p_gt": round(sum(p for _, p in acc_abcd)/len(acc_abcd), 5),
                "grad_norm": round(gn, 4), "tail_group": True}
        with open(log_f, "a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    final = OUT / "final_adapter"
    peft.save_pretrained(final)
    state_f.write_text(json.dumps({"micro_done": len(seq), "opt_step": opt_step,
                                   "done": True}), encoding="utf-8")
    mem("final", torch)
    print(f"[done] opt_steps={opt_step} 总耗时 {(time.time()-t_run)/60:.1f}min → {final}",
          flush=True)


if __name__ == "__main__":
    main()
