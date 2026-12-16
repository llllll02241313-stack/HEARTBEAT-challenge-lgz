# -*- coding: utf-8 -*-
"""第二轮正式 QLoRA 联合训练 (合规: 仅官方 Train 1024, 内部验证选点, Dev 绝不参与训练)。

配置 (用户指定): cfg B (rank8/alpha16/末16层 q_proj,v_proj), NF4 double quant,
HB512+MC512, 4分类CE (仅答案位 ABCD 四值), lr=5e-5, grad_clip=1.0 (累积完成后、
optimizer.step 前; 无 GradScaler), bs=1, accum=4, 最多 3 epochs, 干净 adapter 初始化,
冻结 apm/resampler/audio_projection。

调度: step0 全量内部验证基线; 每 50 步存可恢复 checkpoint (adapter+optimizer+state);
每 128 步固定256条快速验证; 每 epoch 结束全量1024验证并汇报 (HB/MC/Full acc、D比例、
CE4、有效/跳过样本、峰值显存 alloc/res、耗时); 32 步后按真实均速重估剩余时间。
OOM: 记录样本, empty_cache 后重试一次完整音频低显存路径 (禁截断); 再失败计跳过。
跳过比例 >5% → 暂停并落盘 PAUSE 状态。epoch1 后无学习趋势 → 提前停止保留 checkpoint。
历史产物零覆盖: 全部写入 qlora_train2/。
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
from venus_qlora_smoke import (build_batch, setup_lora, install_prefix_detach, mem)
from venus_diag_hb import RawLogitCapture


def load_npz(path):
    d = np.load(path, allow_pickle=True)
    recs = []
    for i, raw in enumerate(d["records"]):
        r = json.loads(str(raw))
        ref = d["ref"][i]
        r["audio"] = bytes(d["audio"][i])
        r["ref"] = bytes(ref) if ref is not None else None
        recs.append(r)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(BASE / "outputs" / "venus_zeroshot" / "train1024.npz"))
    ap.add_argument("--val", default=str(BASE / "outputs" / "venus_zeroshot" / "train1024val.npz"))
    ap.add_argument("--out", default=str(BASE / "outputs" / "venus_zeroshot" / "qlora_train2"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--quick-val-every", type=int, default=128)
    ap.add_argument("--quick-val-n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    state_f = OUT / "state.json"

    import torch
    import torch.nn.functional as F
    free, total = torch.cuda.mem_get_info()
    print(f"[gpu] free={free/2**30:.2f}/{total/2**30:.2f}GiB")
    if free < 6.5 * 2**30:
        print("GPU 忙, 退出"); return

    train_recs = load_npz(args.data)
    val_recs = load_npz(args.val)
    n_hb = sum(r["task"] == "HB" for r in train_recs)
    print(f"[data] train={len(train_recs)} (HB{n_hb}/MC{len(train_recs)-n_hb}) "
          f"val={len(val_recs)}")
    random.seed(args.seed)
    order = list(range(len(train_recs)))
    random.shuffle(order)
    seq = order * args.epochs
    n_opt_total = len(seq) // args.accum

    class _Q:
        quant = True
        device = "auto"
    model, tokenizer, processor = vz.load_model(_Q())
    model.get_vision_embedding = lambda data: [[] for _ in data["input_ids"]]
    # 核验: 单一模型实例 + 设备分布
    print(f"[verify] MiniCPMO 实例: model id={id(model)}, llm 参数设备分布="
          f"{dict((str(d), sum(1 for p in model.llm.parameters() if p.device == d)) for d in {p.device for p in model.llm.parameters()})}")
    print(f"[verify] tts/vision 模块存在: {hasattr(model,'tts')}/{hasattr(model,'vpm')} (init_tts/vision=False 应为无或空)")

    peft, first = setup_lora(model, args.rank, args.alpha, args.layers)
    handles = install_prefix_detach(peft.base_model.model.llm.model, first)
    gc_on = getattr(peft.base_model.model.llm.model, "gradient_checkpointing", False)
    frozen_audio = all(not p.requires_grad for n, p in peft.named_parameters()
                       if n.startswith(("base_model.model.apm", "base_model.model.resampler",
                                        "base_model.model.audio_projection")))
    print(f"[verify] gradient_checkpointing={gc_on} use_cache="
          f"{peft.base_model.model.llm.config.use_cache} 音频模块全冻结={frozen_audio}")
    trainable = [p for p in peft.parameters() if p.requires_grad]
    print(f"[params] 可训练: {sum(p.numel() for p in trainable)/1e6:.2f}M")
    from bitsandbytes.optim import PagedAdamW8bit
    opt = PagedAdamW8bit(trainable, lr=args.lr)
    device = next(model.llm.parameters()).device
    tok_ids = {kv: tokenizer(kv, add_special_tokens=False).input_ids[0] for kv in "ABCD"}
    abcd_ids = torch.tensor([tok_ids[c] for c in "ABCD"], device=device)
    inner = peft.get_base_model()

    # ---- 断点恢复 ----
    micro_done, opt_step = 0, 0
    skipped, oom_retry_ok = [], []
    if state_f.exists():
        st = json.loads(state_f.read_text(encoding="utf-8"))
        micro_done, opt_step = st["micro_done"], st["opt_step"]
        skipped = st.get("skipped", [])
        ck = OUT / f"checkpoint-{st.get('ckpt_step', opt_step)}"
        if ck.exists():
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(ck), is_trainable=True)
            peft = model
            peft.base_model.model.llm.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            peft.base_model.model.llm.config.use_cache = False
            peft.base_model.model.llm.model.config.use_cache = False
            trainable = [p for p in peft.parameters() if p.requires_grad]
            opt = PagedAdamW8bit(trainable, lr=args.lr)
            osf = ck / "optim.pt"
            if osf.exists():
                opt.load_state_dict(torch.load(osf))
            inner = peft.get_base_model()
            for h in handles:
                h.remove()
            first = peft.base_model.model.llm.config.num_hidden_layers - args.layers
            handles = install_prefix_detach(peft.base_model.model.llm.model, first)
        print(f"[resume] micro_done={micro_done} opt_step={opt_step} skipped={len(skipped)}")

    # ---- 评测 ----
    def eval_set(recs, tag, full_log):
        model.eval()
        lm_head = model.get_output_embeddings()
        res = {"tag": tag, "n": len(recs)}
        accs = {"HB": [0, 0], "MC": [0, 0]}
        ce4, d_cnt, nonletter = [], 0, 0
        for rec in recs:
            content = []
            if rec["ref"]:
                content.extend(["以下是助手声音参考：", vz.decode_audio(rec["ref"]), "以下是待判断对话："])
            content.extend([vz.decode_audio(rec["audio"]),
                            vz.mcq_prompt({"prompt": rec["prompt"], "options": rec["options"]})])
            raw = RawLogitCapture()
            h = lm_head.register_forward_hook(raw)
            with torch.inference_mode():
                model.chat(msgs=[{"role": "user", "content": content}], tokenizer=tokenizer,
                           processor=processor, do_sample=False, num_beams=1, max_new_tokens=1,
                           generate_audio=False, enable_thinking=False,
                           merge_audio_from_same_content=False, max_inp_length=16000)
            h.remove()
            lgf = raw.logits
            lg = torch.stack([lgf[tok_ids[c]] for c in "ABCD"])
            gi = "ABCD".index(rec["gt"])
            pred = "ABCD"[int(lg.argmax())]
            accs[rec["task"]][0] += pred == rec["gt"]
            accs[rec["task"]][1] += 1
            d_cnt += pred == "D"
            ce4.append(-float(np.log(max(float(torch.softmax(lg, dim=-1)[gi]), 1e-12))))
            if int(lgf.argmax()) not in tok_ids.values():
                nonletter += 1
        tot_ok = sum(v[0] for v in accs.values())
        res.update({"full_acc": tot_ok / len(recs),
                    "hb_acc": accs["HB"][0] / max(accs["HB"][1], 1),
                    "mc_acc": accs["MC"][0] / max(accs["MC"][1], 1),
                    "d_ratio": d_cnt / len(recs), "ce4_mean": float(np.mean(ce4)),
                    "nonletter": nonletter})
        print(f"[val {tag}] Full={res['full_acc']:.1%} HB={res['hb_acc']:.1%} "
              f"MC={res['mc_acc']:.1%} D比例={res['d_ratio']:.1%} CE4={res['ce4_mean']:.3f} "
              f"(n={len(recs)})", flush=True)
        if full_log:
            with open(OUT / "val_curve.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(res) + "\n")
        model.train()
        return res

    quick_val = val_recs[:args.quick_val_n]  # 固定前256条 (确定性, 与训练零重叠)
    base0 = eval_set(val_recs, "step0_full", True) if opt_step == 0 else None
    best = (base0["full_acc"] if base0 else -1, 0)

    torch.cuda.reset_peak_memory_stats()
    t_run, losses = time.time(), []
    clip_hits = 0
    print(f"[train] 开始: {len(seq)} micro → {n_opt_total} opt steps (≤{args.epochs} epochs)",
          flush=True)
    paused = False
    for mi in range(micro_done, len(seq)):
        rec = train_recs[seq[mi]]
        data = loss = None
        ok = False
        for attempt in (1, 2):  # OOM 后 empty_cache 重试一次完整音频 (禁截断)
            try:
                data, sup, s, L, m, k = build_batch(model, processor, tokenizer, device, rec)
                res = inner(data, logits_to_keep=m + 1)
                cand = res.logits[0, 0].float()[abcd_ids]
                gi = "ABCD".index(rec["gt"])
                loss = F.cross_entropy(cand.unsqueeze(0),
                                       torch.tensor([gi], device=device))
                lv = float(loss.detach())
                del res
                (loss / args.accum).backward()
                del loss
                ok = True
                if attempt == 2:
                    oom_retry_ok.append(rec["sample_id"])
                break
            except torch.cuda.OutOfMemoryError as e:
                print(f"[OOM] sid={rec['sample_id']} attempt{attempt}: {e}", flush=True)
                data = loss = None
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        if not ok:
            skipped.append(rec["sample_id"])
            state_f.write_text(json.dumps({"micro_done": mi + 1, "opt_step": opt_step,
                                           "skipped": skipped,
                                           "ckpt_step": opt_step // args.ckpt_every * args.ckpt_every}),
                               encoding="utf-8")
            if len(skipped) > 0.05 * len(train_recs) * ((mi // len(train_recs)) + 1):
                (OUT / "PAUSE.txt").write_text(
                    f"跳过比例超5%: {len(skipped)}/{mi+1} micro", encoding="utf-8")
                print("[PAUSE] 跳过比例超过5%, 暂停训练", flush=True)
                paused = True
                break
            continue
        if not np.isfinite(lv):
            print(f"[WARN] sid={rec['sample_id']} loss 非有限, 跳过", flush=True)
            data = loss = None
            continue
        losses.append(lv)
        del data
        if (mi + 1) % args.accum == 0:
            gn_pre = float(torch.nn.utils.clip_grad_norm_(trainable, args.clip))
            clip_hits += int(gn_pre > args.clip)
            opt.step(); opt.zero_grad(set_to_none=True)
            opt_step += 1
            ce4_mean = sum(losses) / len(losses)
            with open(OUT / "train_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"opt_step": opt_step, "ce4_mean": round(
                    ce4_mean, 5), "gnorm_preclip": round(gn_pre, 4),
                    "clip_hit_ratio": round(clip_hits / opt_step, 4),
                    "actual_lr": opt.param_groups[0]["lr"],
                    "elapsed_s": round(time.time() - t_run, 1)}) + "\n")
            losses = []
            if opt_step % 10 == 0:
                print(f"[opt {opt_step}/{n_opt_total}] CE4={ce4_mean:.4f} "
                      f"|g|pre={gn_pre:.2f} clip率={clip_hits/opt_step:.1%} "
                      f"({time.time()-t_run:.0f}s)", flush=True)
            if opt_step == 32:  # 用户要求: 32 步后按真实均速重估
                avg = (time.time() - t_run) / opt_step
                eta_h = avg * (n_opt_total - opt_step) / 3600
                f2, t2 = torch.cuda.mem_get_info()
                print(f"[eta] 实测均速 {avg:.1f}s/step → 剩余 {n_opt_total-opt_step} 步 "
                      f"≈{eta_h:.1f}h; 专用显存剩 {f2/2**30:.2f}GiB, "
                      f"alloc={torch.cuda.memory_allocated()/2**30:.2f} "
                      f"res={torch.cuda.memory_reserved()/2**30:.2f}GiB", flush=True)
                (OUT / "eta_32.json").write_text(json.dumps(
                    {"avg_s": round(avg, 1), "eta_h": round(eta_h, 2),
                     "gpu_free_gib": round(f2 / 2**30, 2)}), encoding="utf-8")
            if opt_step % args.ckpt_every == 0:
                ck = OUT / f"checkpoint-{opt_step}"
                peft.save_pretrained(ck)
                torch.save(opt.state_dict(), ck / "optim.pt")
            if opt_step % args.quick_val_every == 0:
                rv = eval_set(quick_val, f"step{opt_step}_q256", True)
                if rv["full_acc"] > best[0]:
                    best = (rv["full_acc"], opt_step)
            state_f.write_text(json.dumps({"micro_done": mi + 1, "opt_step": opt_step,
                                           "skipped": skipped, "oom_retry_ok": oom_retry_ok,
                                           "ckpt_step": opt_step // args.ckpt_every * args.ckpt_every,
                                           "best": best}), encoding="utf-8")
        # ---- epoch 边界汇报 ----
        if (mi + 1) % len(train_recs) == 0:
            ep = (mi + 1) // len(train_recs)
            rv = eval_set(val_recs, f"epoch{ep}_full", True)
            if rv["full_acc"] > best[0]:
                best = (rv["full_acc"], opt_step)
                peft.save_pretrained(OUT / f"best_adapter_e{ep}")
            peak_a = torch.cuda.max_memory_allocated() / 2**30
            peak_r = torch.cuda.max_memory_reserved() / 2**30
            done_frac = (mi + 1) / len(seq)
            report = {"epoch": ep, **rv, "opt_step": opt_step,
                      "valid_n": mi + 1 - len(skipped), "skipped_n": len(skipped),
                      "oom_retry_ok_n": len(oom_retry_ok),
                      "peak_alloc_gib": round(peak_a, 2), "peak_res_gib": round(peak_r, 2),
                      "elapsed_min": round((time.time() - t_run) / 60, 1),
                      "est_remaining_min": round((time.time() - t_run) / 60 * (1 - done_frac) / done_frac, 1)}
            with open(OUT / "epoch_reports.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(report, ensure_ascii=False) + "\n")
            print(f"[epoch {ep}] {json.dumps(report, ensure_ascii=False)}", flush=True)
            if ep == 1:  # 学习趋势判定: epoch1 全量验证须优于 step0 基线
                if base0 and rv["full_acc"] <= base0["full_acc"]:
                    (OUT / "STOP_EARLY.txt").write_text(
                        f"epoch1 验证 {rv['full_acc']:.1%} ≤ 基线 {base0['full_acc']:.1%}, 提前停止",
                        encoding="utf-8")
                    print("[stop] 无学习趋势, 提前停止 (checkpoint 保留)", flush=True)
                    paused = True
                    break
    if not paused:
        peft.save_pretrained(OUT / "final_adapter")
        state_f.write_text(json.dumps({"micro_done": len(seq), "opt_step": opt_step,
                                       "skipped": skipped, "done": True, "best": best}),
                           encoding="utf-8")
    mem("final", torch)
    print(f"[done] opt_steps={opt_step} best={best} 总耗时 {(time.time()-t_run)/60:.1f}min",
          flush=True)


def gc_refcount_check():
    return []


if __name__ == "__main__":
    main()
