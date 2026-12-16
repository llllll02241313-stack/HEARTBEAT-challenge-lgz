# -*- coding: utf-8 -*-
"""第三轮限时训练 (18:30 截止): 从 qlora_train2/checkpoint-50 安全恢复续训,
训练配置完全不变 (cfgB/rank8/末16层/lr5e-5/clip1.0/CE4/train1024/完整音频/单端到端模型)。

限时方案 (用户授权):
  - 仅 2 epochs (512 opt steps), 不执行第 3 epoch
  - 取消全部中间快验; 仅每个 epoch 末对同一固定 256 条 (HB128+MC128 平衡) 验证选 best
  - 取消训练后 1024 条完整内部验证
  - 复用已加载模型实例直接载入最佳 adapter, 在同进程内完成 Dev1000 正式评测 (避免重新量化加载)
  - forward-only 与 chat 双路径一致性检查 (ABCD logits+决策), 一致才用 forward-only 加速 Dev,
    否则保持官方 chat 路径
  - 动态 deadline 守卫: 按实测均速为 Dev 评测+20min 缓冲预留时间, 不足则提前收尾用已完成 epoch 的 best
  - 自动产出: HB/MC/Full 准确率、混淆矩阵、loss/验证曲线图、显存、耗时、最佳 checkpoint 路径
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
from venus_qlora_smoke import (build_batch, setup_lora, install_prefix_detach,
                               flatten_msgs, mem)


def load_npz(path):
    # 关键: NpzFile 每次 d[key] 都会整段重新解压成员, 循环内逐次访问是 O(n^2)
    # (实测单文件 ~17min)。必须先各取一次缓存为局部变量再索引
    d = np.load(path, allow_pickle=True)
    records = d["records"]
    audios = d["audio"]
    refs = d["ref"]
    recs = []
    for i, raw in enumerate(records):
        r = json.loads(str(raw))
        ref = refs[i]
        r["audio"] = bytes(audios[i])
        r["ref"] = bytes(ref) if ref is not None else None
        recs.append(r)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(BASE / "outputs" / "venus_zeroshot" / "train1024.npz"))
    ap.add_argument("--val", default=str(BASE / "outputs" / "venus_zeroshot" / "train1024val.npz"))
    ap.add_argument("--out", default=str(BASE / "outputs" / "venus_zeroshot" / "qlora_train3"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--epoch-n", type=int, default=256)
    ap.add_argument("--deadline", default="18:30", help="当日 HH:MM, 训练+Dev+缓冲的硬边界")
    ap.add_argument("--dev-budget-min", type=float, default=0.0,
                    help=">0 固定Dev预算分钟; 0=按实测推理路径速度动态计算(×1.15余量)")
    ap.add_argument("--buffer-min", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    state_f = OUT / "state.json"
    _hh, _mm = map(int, args.deadline.split(":"))
    _n = time.localtime()
    DEADLINE_TS = time.mktime((_n.tm_year, _n.tm_mon, _n.tm_mday, _hh, _mm, 0, 0, 0, -1))

    import torch
    import torch.nn.functional as F
    free, total = torch.cuda.mem_get_info()
    print(f"[gpu] free={free/2**30:.2f}/{total/2**30:.2f}GiB")
    if free < 6.5 * 2**30:
        print("GPU 忙, 退出"); return

    train_recs = load_npz(args.data)
    val_recs = load_npz(args.val)
    print(f"[data] train={len(train_recs)} val={len(val_recs)}", flush=True)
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

    # ---- 恢复 or 全新 ----
    # 注意: 新脚本验证为 forward-only 口径, 与 qlora_train2 的 chat 口径 best 不可比, 从零跟踪
    micro_done, opt_step, skipped, oom_retry_ok, best = 0, 0, [], [], (-1, 0)
    best_dir = None
    if state_f.exists():
        st = json.loads(state_f.read_text(encoding="utf-8-sig"))
        micro_done, opt_step = st["micro_done"], st["opt_step"]
        skipped = st.get("skipped", [])
        oom_retry_ok = st.get("oom_retry_ok", [])
        best = tuple(st.get("best_new", [-1, 0]))
        bd = st.get("best_dir")
        if bd and (OUT / bd).exists():
            best_dir = OUT / bd
        ck = OUT / f"checkpoint-{st.get('ckpt_step', opt_step)}"
        from peft import PeftModel
        # 关键: 量化基座上直接挂 adapter, 不经过 setup_lora (避免双包装)
        peft = PeftModel.from_pretrained(model, str(ck), is_trainable=True)
        peft.base_model.model.llm.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        peft.base_model.model.llm.config.use_cache = False
        peft.base_model.model.llm.model.config.use_cache = False
        for name, p in peft.named_parameters():
            if name.startswith(("base_model.model.apm", "base_model.model.resampler",
                                "base_model.model.audio_projection")):
                p.requires_grad_(False)
        # 合规修复: train2 的 layers_to_transform 按层号误匹配到 apm layers.20-23 的 q/v_proj
        # (checkpoint 80 张量 = llm 64 + apm 16)。将 apm lora_B 置零: B=0 ⇒ Δh=BAx=0,
        # 音频链路输出严格等于纯基座, llm 侧 50 步训练成果保留
        nz = [n for n, p in peft.named_parameters() if ".apm." in n and "lora_B" in n]
        for n, p in peft.named_parameters():
            if n in nz:
                p.data.zero_()
        print(f"[resume] 合规修复: apm lora_B 置零 {len(nz)} 张量 → 音频链路=纯基座等价",
              flush=True)
        print(f"[resume] ckpt={ck.name} micro_done={micro_done} opt_step={opt_step} "
              f"skipped={len(skipped)}", flush=True)
        print("[resume] 状态等价性说明: adapter权重✓ 优化器动量✓ 数据排列✓(seed=42确定性重建,"
              "从micro_done续跑,无重复无遗漏) scheduler不适用(恒定lr=5e-5) "
              "torch RNG未保存→LoRA dropout(0.05)采样序列不逐位复现,统计等价而非逐位等价",
              flush=True)
    else:
        peft, _ = setup_lora(model, args.rank, args.alpha, args.layers)
    first = peft.base_model.model.llm.config.num_hidden_layers - args.layers
    handles = install_prefix_detach(peft.base_model.model.llm.model, first)
    trainable = [p for p in peft.parameters() if p.requires_grad]
    print(f"[params] 可训练: {sum(p.numel() for p in trainable)/1e6:.2f}M  "
          f"GC={getattr(peft.base_model.model.llm.model,'gradient_checkpointing',False) is not False}",
          flush=True)
    from bitsandbytes.optim import PagedAdamW8bit
    opt = PagedAdamW8bit(trainable, lr=args.lr)
    if micro_done > 0:
        osf = OUT / f"checkpoint-{opt_step // args.ckpt_every * args.ckpt_every}" / "optim.pt"
        if osf.exists():
            # train2 优化器: 80 参数入列(llm 树序在前 + apm 16 在后), 但 prefix_detach 切断
            # 音频链路梯度 → apm 16 项从未收到梯度, state 仅含键 0..63 (llm, 树序)。
            # 当前 trainable 同为 llm 64 项同树序 → 恒等对应即可恢复。
            try:
                raw = torch.load(osf)
                old_state = raw["state"]
                n_tr = len(trainable)
                assert set(old_state.keys()) == set(range(len(old_state))), \
                    f"state keys 非连续: {sorted(old_state.keys())[:5]}..."
                if len(old_state) == n_tr:
                    rem = dict(old_state)
                    how = f"{n_tr}↔{n_tr} 恒等(llm 树序一致)"
                elif len(old_state) > n_tr:
                    shift = len(old_state) - n_tr
                    rem = {i: old_state[i + shift] for i in range(n_tr)}
                    how = f"{n_tr}/{len(old_state)} 尾对齐重映射"
                else:
                    raise ValueError(f"old_state={len(old_state)} < trainable={n_tr}")
                groups = [dict(g, params=list(range(n_tr))) for g in raw["param_groups"]]
                opt.load_state_dict({"state": rem, "param_groups": groups})
                print(f"[resume] optimizer 状态已恢复 ({how})", flush=True)
            except Exception as e:
                print(f"[resume] optimizer 状态恢复失败({type(e).__name__}: {e}) → 回退全新 "
                      f"AdamW, 仅动量缺失, 权重/数据位置不受影响", flush=True)
    device = next(model.llm.parameters()).device
    tok_ids = {kv: tokenizer(kv, add_special_tokens=False).input_ids[0] for kv in "ABCD"}
    abcd_ids = torch.tensor([tok_ids[c] for c in "ABCD"], device=device)
    inner = peft.get_base_model()

    # ---- 单次 forward 验证 (前缀与 chat 输入逐 token 一致, 已核验) ----
    def eval_fwd(recs, tag, log=True, rows_f=None):
        model.eval()
        t_e = time.time()
        accs = {"HB": [0, 0], "MC": [0, 0]}
        ce4, d_cnt, rows = [], 0, []
        with torch.inference_mode():
            for rec in recs:
                content = []
                if rec["ref"]:
                    content.extend(["以下是助手声音参考：", vz.decode_audio(rec["ref"]),
                                    "以下是待判断对话："])
                content.extend([vz.decode_audio(rec["audio"]),
                                vz.mcq_prompt({"prompt": rec["prompt"],
                                               "options": rec["options"]})])
                tm, audios = flatten_msgs([{"role": "user", "content": content}])
                p_only = tokenizer.apply_chat_template(
                    tm, add_generation_prompt=True, tokenize=False,
                    use_tts_template=True, enable_thinking=False)
                out = processor([p_only], [[]], [audios], None, max_slice_nums=1,
                                use_image_id=False, return_tensors="pt")
                data = {k: (v.to(device) if torch.is_tensor(v) else v)
                        for k, v in out.items() if k != "image_sizes"}
                if "position_ids" not in data:
                    am = data["attention_mask"]
                    data["position_ids"] = (torch.as_tensor(am).long().to(device).cumsum(-1) - 1)
                res = inner(data, logits_to_keep=1)
                lg = res.logits[0, 0].float()[abcd_ids]
                del res, data
                gi = "ABCD".index(rec["gt"])
                pred = "ABCD"[int(lg.argmax())]
                accs[rec["task"]][0] += pred == rec["gt"]
                accs[rec["task"]][1] += 1
                d_cnt += pred == "D"
                ce4.append(-float(torch.log_softmax(lg, dim=-1)[gi]))
                rows.append({"sample_id": rec["sample_id"], "task": rec["task"],
                             "gt": rec["gt"], "pred": pred,
                             "logits": {c: round(float(lg[j]), 3) for j, c in enumerate("ABCD")}})
        res_d = {"tag": tag, "n": len(recs),
                 "full_acc": sum(v[0] for v in accs.values()) / len(recs),
                 "hb_acc": accs["HB"][0] / max(accs["HB"][1], 1),
                 "mc_acc": accs["MC"][0] / max(accs["MC"][1], 1),
                 "d_ratio": d_cnt / len(recs), "ce4_mean": float(np.mean(ce4)),
                 "sec_per_sample": round((time.time() - t_e) / len(recs), 2)}
        print(f"[val {tag}] Full={res_d['full_acc']:.1%} HB={res_d['hb_acc']:.1%} "
              f"MC={res_d['mc_acc']:.1%} D={res_d['d_ratio']:.1%} CE4={res_d['ce4_mean']:.3f} "
              f"(n={len(recs)})", flush=True)
        if log:
            with open(OUT / "val_curve.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(res_d) + "\n")
        if rows_f:
            with open(rows_f, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        model.train()
        return res_d, rows

    # 固定 256 条内部验证集: HB128+MC128 平衡 (npz 原顺序 HB 在前, 直接取前256会全是HB)
    _hb = [r for r in val_recs if r["task"] == "HB"]
    _mc = [r for r in val_recs if r["task"] == "MC"]
    q256 = _hb[:args.epoch_n // 2] + _mc[:args.epoch_n // 2]

    # step0 全量基线: 复用 qlora_train2 的 chat 口径结果 (仅作参考记录)
    base0 = None
    src_curve = OUT / "val_curve.jsonl"
    done_tags = set()
    if src_curve.exists():
        for x in src_curve.read_text(encoding="utf-8-sig").splitlines():
            if x.strip():
                l = json.loads(x)
                done_tags.add(l["tag"])
                if l["tag"] == "step0_full":
                    base0 = l
    # 无adapter q256 基线 (forward-only 同口径, 提前停止判定与 best 初值用)
    if "base_q256" in done_tags:
        base_q = next(json.loads(x) for x in src_curve.read_text(encoding="utf-8-sig").splitlines()
                      if x.strip() and json.loads(x)["tag"] == "base_q256")
    else:
        with peft.disable_adapter():
            base_q, _rows = eval_fwd(q256, "base_q256")
    # best 榜必须以同口径 base_q256 起步。state.json 继承的 best 是 train2 chat-1024 口径
    # (0.4365), 与 q256 口径不可比, 若沿用会系统性拒绝真实提升的 epoch → 无条件覆盖
    best = (base_q["full_acc"], 0)
    best_dir = None  # 基线即 adapter 关闭状态

    # ---- 指令7: forward-only 与官方 chat 路径一致性检查 (ABCD 原始 logits + 最终决策, 12条) ----
    from venus_diag_hb import RawLogitCapture

    def chat_abcd(rec):
        content = []
        if rec["ref"]:
            content.extend(["以下是助手声音参考：", vz.decode_audio(rec["ref"]), "以下是待判断对话："])
        content.extend([vz.decode_audio(rec["audio"]),
                        vz.mcq_prompt({"prompt": rec["prompt"], "options": rec["options"]})])
        lm_head = model.get_output_embeddings()
        raw = RawLogitCapture()
        h = lm_head.register_forward_hook(raw)
        model.eval()
        try:
            with torch.inference_mode():
                model.chat(msgs=[{"role": "user", "content": content}], tokenizer=tokenizer,
                           processor=processor, do_sample=False, num_beams=1, max_new_tokens=1,
                           generate_audio=False, enable_thinking=False,
                           merge_audio_from_same_content=False, max_inp_length=16000)
        finally:
            h.remove()
        lg = raw.logits
        return torch.stack([lg[tok_ids[c]].float() for c in "ABCD"])

    def fwd_abcd(rec):
        content = []
        if rec["ref"]:
            content.extend(["以下是助手声音参考：", vz.decode_audio(rec["ref"]), "以下是待判断对话："])
        content.extend([vz.decode_audio(rec["audio"]),
                        vz.mcq_prompt({"prompt": rec["prompt"], "options": rec["options"]})])
        tm, audios = flatten_msgs([{"role": "user", "content": content}])
        p_only = tokenizer.apply_chat_template(
            tm, add_generation_prompt=True, tokenize=False,
            use_tts_template=True, enable_thinking=False)
        out = processor([p_only], [[]], [audios], None, max_slice_nums=1,
                        use_image_id=False, return_tensors="pt")
        data = {k: (v.to(device) if torch.is_tensor(v) else v)
                for k, v in out.items() if k != "image_sizes"}
        if "position_ids" not in data:
            data["position_ids"] = (torch.as_tensor(data["attention_mask"]).long().to(device).cumsum(-1) - 1)
        with torch.inference_mode():
            res = inner(data, logits_to_keep=1)
            lg = res.logits[0, 0].float()[abcd_ids]
        return lg

    spot = q256[::max(1, len(q256) // 12)][:12]  # 确定性12条, HB/MC 各半覆盖
    detail, n_mis, max_lg_diff = [], 0, 0.0
    t_fwd, t_chat = 0.0, 0.0
    for rec in spot:
        _t = time.time(); lf = fwd_abcd(rec); t_fwd += time.time() - _t
        _t = time.time(); lc = chat_abcd(rec); t_chat += time.time() - _t
        d_f, d_c = "ABCD"[int(lf.argmax())], "ABCD"[int(lc.argmax())]
        md = float((lf - lc.to(lf.device)).abs().max())
        max_lg_diff = max(max_lg_diff, md)
        n_mis += d_f != d_c
        detail.append({"sid": rec["sample_id"], "task": rec["task"], "fwd": d_f,
                       "chat": d_c, "lg_maxdiff": round(md, 3),
                       "fwd_logits": [round(float(x), 3) for x in lf],
                       "chat_logits": [round(float(x), 3) for x in lc]})
        print(f"[spot] sid={rec['sample_id']} {rec['task']} fwd={d_f} chat={d_c} "
              f"lgdiff={md:.3f} {'OK' if d_f == d_c else 'MISMATCH'}", flush=True)
    use_fwd = (n_mis == 0 and max_lg_diff < 1.0)  # 决策全一致且logits噪声界内
    fwd_sec = t_fwd / len(spot)
    chat_sec = t_chat / len(spot)

    def eval_chat(recs, tag, log=True, rows_f=None):
        # 官方 chat 路径验证 (与 step0 基线同口径), fwd 不一致时的兜底
        model.eval()
        t_e = time.time()
        accs = {"HB": [0, 0], "MC": [0, 0]}
        ce4, d_cnt, rows = [], 0, []
        with torch.inference_mode():
            for rec in recs:
                lg = chat_abcd(rec)
                gi = "ABCD".index(rec["gt"])
                pred = "ABCD"[int(lg.argmax())]
                accs[rec["task"]][0] += pred == rec["gt"]
                accs[rec["task"]][1] += 1
                d_cnt += pred == "D"
                ce4.append(-float(torch.log_softmax(lg, dim=-1)[gi]))
                rows.append({"sample_id": rec["sample_id"], "task": rec["task"],
                             "gt": rec["gt"], "pred": pred,
                             "logits": {c: round(float(lg[j]), 3) for j, c in enumerate("ABCD")}})
        res_d = {"tag": tag, "n": len(recs),
                 "full_acc": sum(v[0] for v in accs.values()) / len(recs),
                 "hb_acc": accs["HB"][0] / max(accs["HB"][1], 1),
                 "mc_acc": accs["MC"][0] / max(accs["MC"][1], 1),
                 "d_ratio": d_cnt / len(recs), "ce4_mean": float(np.mean(ce4)),
                 "sec_per_sample": round((time.time() - t_e) / len(recs), 2)}
        print(f"[val {tag}] Full={res_d['full_acc']:.1%} HB={res_d['hb_acc']:.1%} "
              f"MC={res_d['mc_acc']:.1%} D={res_d['d_ratio']:.1%} CE4={res_d['ce4_mean']:.3f} "
              f"(n={len(recs)})", flush=True)
        if log:
            with open(OUT / "val_curve.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(res_d) + "\n")
        if rows_f:
            with open(rows_f, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        model.train()
        return res_d, rows

    epoch_eval = eval_fwd if use_fwd else eval_chat
    if not use_fwd:
        # fwd 与 chat 不一致 → fwd 口径的 base_q256 作废, 用 chat 重算同口径基线
        vc = OUT / "val_curve.jsonl"
        if vc.exists():
            keep = [x for x in vc.read_text(encoding="utf-8-sig").splitlines()
                    if x.strip() and json.loads(x)["tag"] != "base_q256"]
            vc.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")
        with peft.disable_adapter():
            base_q, _ = eval_chat(q256, "base_q256")
        if base_q["full_acc"] > best[0]:
            best = (base_q["full_acc"], 0)
            best_dir = None
        print(f"[spot] fwd 路径不可信 → epoch 验证与 Dev 均改用官方 chat 口径", flush=True)
    # Dev1000 预算: 按实际启用路径实测速度动态计算 (×1.15 余量), 不固定 45min
    from venus_qlora_eval import load_dev_samples
    dev = load_dev_samples()
    dev_path_sec = fwd_sec if use_fwd else chat_sec
    dev_budget_s = (args.dev_budget_min * 60 if args.dev_budget_min > 0
                    else len(dev) * dev_path_sec * 1.15)
    epoch_val_s = len(q256) * (fwd_sec if use_fwd else chat_sec)  # 每个 epoch 末 q256 验证预计耗时
    (OUT / "spot_check.json").write_text(json.dumps(
        {"n": len(spot), "decision_mismatch": n_mis, "max_logit_diff": round(max_lg_diff, 3),
         "use_forward_only_for_dev": use_fwd, "fwd_sec_per_sample": round(fwd_sec, 2),
         "chat_sec_per_sample": round(chat_sec, 2),
         "dev_budget_min": round(dev_budget_s / 60, 1),
         "epoch_val_min": round(epoch_val_s / 60, 1), "detail": detail},
        ensure_ascii=False), encoding="utf-8")
    print(f"[spot] 决策一致 {len(spot)-n_mis}/{len(spot)}, max|Δlogit|={max_lg_diff:.3f}; "
          f"fwd={fwd_sec:.2f}s/条 chat={chat_sec:.2f}s/条 → Dev路径: "
          f"{'forward-only' if use_fwd else '官方chat'}, Dev预算={dev_budget_s/60:.1f}min, "
          f"epoch验证={epoch_val_s/60:.1f}min/次", flush=True)
    model.train()

    torch.cuda.reset_peak_memory_stats()
    t_run, pend = time.time(), []
    clip_hits = 0
    gnorms, epoch_losses = [], []
    print(f"[train] 续训起点 opt_step={opt_step}/{n_opt_total} micro={micro_done}/{len(seq)}",
          flush=True)
    paused = False
    for mi in range(micro_done, len(seq)):
        rec = train_recs[seq[mi]]
        data = loss = None
        ok = False
        for attempt in (1, 2):
            try:
                data, sup, s, L, m, k = build_batch(model, processor, tokenizer, device, rec)
                res = inner(data, logits_to_keep=m + 1)
                cand = res.logits[0, 0].float()[abcd_ids]
                gi = "ABCD".index(rec["gt"])
                loss = F.cross_entropy(cand.unsqueeze(0), torch.tensor([gi], device=device))
                del res
                (loss / args.accum).backward()
                pend.append(loss.detach())  # 不做 per-micro float() 同步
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
            if len(skipped) > 0.05 * len(train_recs) * ((mi // len(train_recs)) + 1):
                (OUT / "PAUSE.txt").write_text(
                    f"跳过比例超5%: {len(skipped)}/{mi+1} micro", encoding="utf-8")
                print("[PAUSE] 跳过比例超过5%, 暂停训练", flush=True)
                paused = True
                break
            continue
        del data
        if (mi + 1) % args.accum == 0:
            gn_pre = float(torch.nn.utils.clip_grad_norm_(trainable, args.clip))
            clip_hits += int(gn_pre > args.clip)
            gnorms.append(gn_pre)
            opt.step(); opt.zero_grad(set_to_none=True)
            opt_step += 1
            ce4_mean = float(torch.stack(pend).mean()) if pend else 0.0
            pend = []
            epoch_losses.append(ce4_mean)
            if not np.isfinite(ce4_mean):
                print(f"[WARN] opt {opt_step} CE4 非有限: {ce4_mean}", flush=True)
            with open(OUT / "train_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"opt_step": opt_step, "ce4_mean": round(ce4_mean, 5),
                                    "gnorm_preclip": round(gn_pre, 4),
                                    "clip_hit_ratio": round(clip_hits / opt_step, 4),
                                    "elapsed_s": round(time.time() - t_run, 1)}) + "\n")
            if opt_step % 10 == 0:
                print(f"[opt {opt_step}/{n_opt_total}] CE4={ce4_mean:.4f} "
                      f"|g|pre={gn_pre:.2f} clip率={clip_hits/opt_step:.1%} "
                      f"({time.time()-t_run:.0f}s)", flush=True)
            if opt_step % 32 == 0:
                avg = (time.time() - t_run) / max(opt_step - micro_done // args.accum, 1)
                eta_h = avg * (n_opt_total - opt_step) / 3600
                f2, _ = torch.cuda.mem_get_info()
                print(f"[eta] {avg:.2f}s/opt-step → 剩余{n_opt_total-opt_step}步≈{eta_h:.1f}h; "
                      f"cuda_free={f2/2**30:.2f}GiB alloc={torch.cuda.memory_allocated()/2**30:.2f} "
                      f"res={torch.cuda.memory_reserved()/2**30:.2f}GiB", flush=True)
            if opt_step % args.ckpt_every == 0:
                ck = OUT / f"checkpoint-{opt_step}"
                peft.save_pretrained(ck)
                torch.save(opt.state_dict(), ck / "optim.pt")
            # 限时方案: 已取消 step128/384/640 中间快验, 仅 epoch 末 q256 参与 best 选择
            # deadline 守卫 (指令8, 动态预算): 剩余训练 + 未执行的 epoch 末验证 + 实测Dev预算 + 缓冲
            avg = (time.time() - t_run) / max(opt_step - micro_done // args.accum, 1)
            upcoming_val_s = (args.epochs - (mi + 1) // len(train_recs)) * epoch_val_s
            if (time.time() + avg * (n_opt_total - opt_step) + upcoming_val_s
                    + dev_budget_s + args.buffer_min * 60 > DEADLINE_TS):
                (OUT / "DEADLINE_STOP.txt").write_text(
                    f"opt_step={opt_step} 预计无法在 {args.deadline} 前完成剩余 "
                    f"{n_opt_total - opt_step} 步, 提前收尾进入评测", encoding="utf-8")
                print(f"[deadline] 剩余{n_opt_total-opt_step}步≈{avg*(n_opt_total-opt_step)/60:.0f}min "
                      f"超出预算, 提前收尾 (用已完成 epoch 的 best)", flush=True)
                paused = True
                break
            if opt_step % 10 == 0 or opt_step % args.ckpt_every == 0:
                state_f.write_text(json.dumps(
                    {"micro_done": mi + 1, "opt_step": opt_step, "skipped": skipped,
                     "oom_retry_ok": oom_retry_ok,
                     "ckpt_step": opt_step // args.ckpt_every * args.ckpt_every,
                     "best_new": list(best),
                     "best_dir": best_dir.name if best_dir else None},
                    ensure_ascii=False), encoding="utf-8")
        # ---- epoch 边界: 仅同一固定 256 条 (HB128+MC128) 验证, 立即汇报 ----
        if (mi + 1) % len(train_recs) == 0:
            ep = (mi + 1) // len(train_recs)
            rv, _rows = epoch_eval(q256, f"epoch{ep}_q256")
            improved = rv["full_acc"] > best[0]
            if improved:
                best = (rv["full_acc"], opt_step)
                best_dir = OUT / f"best_adapter_s{opt_step}"
                peft.save_pretrained(best_dir)
            peak_a = torch.cuda.max_memory_allocated() / 2**30
            peak_r = torch.cuda.max_memory_reserved() / 2**30
            done_frac = (mi + 1) / len(seq)
            report = {"epoch": ep, **rv, "opt_step": opt_step, "improved_best": improved,
                      "train_loss_avg": round(float(np.mean(epoch_losses)), 4) if epoch_losses else None,
                      "gnorm_avg": round(float(np.mean(gnorms)), 3) if gnorms else None,
                      "gnorm_max": round(float(np.max(gnorms)), 3) if gnorms else None,
                      "clip_hit_ratio": round(clip_hits / max(opt_step, 1), 4),
                      "valid_n": mi + 1 - len(skipped), "skipped_n": len(skipped),
                      "peak_alloc_gib": round(peak_a, 2), "peak_res_gib": round(peak_r, 2),
                      "elapsed_min": round((time.time() - t_run) / 60, 1),
                      "est_remaining_min": round((time.time() - t_run) / 60 * (1 - done_frac) / done_frac, 1)}
            with open(OUT / "epoch_reports.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(report, ensure_ascii=False) + "\n")
            print(f"[epoch {ep}] {json.dumps(report, ensure_ascii=False)}", flush=True)
            gnorms, epoch_losses = [], []
            if ep == 1:  # 无学习趋势提前停止 (与同口径基线比)
                ref = base_q["full_acc"] if base_q else (base0 or {}).get("full_acc", -1)
                if ref >= 0 and rv["full_acc"] <= ref:
                    (OUT / "STOP_EARLY.txt").write_text(
                        f"epoch1 q256 {rv['full_acc']:.1%} ≤ 基线 {ref:.1%}", encoding="utf-8")
                    print("[stop] 无学习趋势, 提前停止 (checkpoint 保留)", flush=True)
                    paused = True
                    break
                if (time.time() + avg * (len(train_recs) // args.accum) + epoch_val_s
                        + dev_budget_s + args.buffer_min * 60 > DEADLINE_TS):
                    # 指令9: epoch2 来不及则直接用已完成 epoch 的 best 进入评测
                    (OUT / "DEADLINE_STOP.txt").write_text(
                        f"epoch1 后按均速{avg:.1f}s/step epoch2 需 "
                        f"{avg*256/60:.0f}min, 超预算, 跳过 epoch2", encoding="utf-8")
                    print("[deadline] epoch2 无法按时完成, 跳过并使用 epoch1 best", flush=True)
                    paused = True
                    break
    if not paused:
        state_f.write_text(json.dumps({"micro_done": len(seq), "opt_step": opt_step,
                                       "skipped": skipped, "oom_retry_ok": oom_retry_ok,
                                       "done": True, "best_new": list(best),
                                       "best_dir": best_dir.name if best_dir else None}),
                           encoding="utf-8")

    # ---- 收尾 (限时方案): 复用当前已加载实例载入最佳 adapter → Dev1000 正式评测 ----
    print(f"[final] best(同口径q256)={best} dir={best_dir.name if best_dir else 'BASE(无adapter)'}",
          flush=True)
    if best_dir is not None:
        from peft import set_peft_model_state_dict
        import safetensors.torch as stf
        sd = stf.load_file(str(best_dir / "adapter_model.safetensors"))
        set_peft_model_state_dict(peft, sd)
        print(f"[final] 已载入 {best_dir.name} (零重新量化, 同实例切换)", flush=True)

    print(f"[dev] n={len(dev)} 路径={'forward-only' if use_fwd else '官方chat'} "
          f"预算={dev_budget_s/60:.1f}min", flush=True)
    dev_rows = []
    t_dev = time.time()
    if use_fwd:
        _summary, dev_rows = eval_fwd(dev, "dev1000", log=True,
                                      rows_f=OUT / "dev_predictions.jsonl")
    else:
        model.eval()
        with open(OUT / "dev_predictions.jsonl", "w", encoding="utf-8") as f:
            for i, rec in enumerate(dev):
                try:
                    lg = chat_abcd(rec) if best_dir is not None else None
                    if lg is None:
                        with peft.disable_adapter():
                            lg = chat_abcd(rec)
                except Exception as e:
                    print(f"[dev-err] sid={rec['sample_id']}: {e}", flush=True)
                    continue
                pred = "ABCD"[int(lg.argmax())]
                r = {"sample_id": rec["sample_id"], "task": rec["task"], "gt": rec["gt"],
                     "pred": pred,
                     "logits": {c: round(float(lg[j]), 3) for j, c in enumerate("ABCD")}}
                dev_rows.append(r)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                if (i + 1) % 64 == 0:
                    print(f"[dev] {i+1}/{len(dev)} ({time.time()-t_dev:.0f}s)", flush=True)
        model.train()
    dev_s = [r for r in dev_rows if "pred" in r]
    hb_r = [r for r in dev_s if r["task"] == "HB"]
    mc_r = [r for r in dev_s if r["task"] == "MC"]

    def _acc(rs):
        return sum(r["pred"] == r["gt"] for r in rs) / max(len(rs), 1)
    conf = {t: {g: {p: 0 for p in "ABCD"} for g in "ABCD"} for t in ("HB", "MC", "ALL")}
    for r in dev_s:
        for t in (r["task"], "ALL"):
            conf[t][r["gt"]][r["pred"]] += 1
    dev_summary = {"path": "forward-only" if use_fwd else "chat",
                   "n": len(dev_s),
                   "HB_acc": round(_acc(hb_r), 4), "MC_acc": round(_acc(mc_r), 4),
                   "Full_acc": round(_acc(dev_s), 4),
                   "D_pred_ratio": round(sum(r["pred"] == "D" for r in dev_s) / max(len(dev_s), 1), 4),
                   "confusion": conf,
                   "zeroshot_baseline": {"HB": 0.180, "MC": 0.666, "Full": 0.423},
                   "delta_full_vs_zeroshot": round(_acc(dev_s) - 0.423, 4),
                   "dev_eval_min": round((time.time() - t_dev) / 60, 1)}
    (OUT / "dev_summary.json").write_text(
        json.dumps(dev_summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[dev1000] {json.dumps({k: v for k, v in dev_summary.items() if k != 'confusion'}, ensure_ascii=False)}",
          flush=True)

    # ---- 指令12: 自动最终报告 (曲线图 + 指标) ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        tl2 = OUT.parent / "qlora_train2" / "train_log.jsonl"
        pts = []
        for fp in (tl2, OUT / "train_log.jsonl"):
            if fp.exists():
                pts += [json.loads(x) for x in fp.read_text(encoding="utf-8").splitlines() if x.strip()]
        if pts:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot([p["opt_step"] for p in pts], [p["ce4_mean"] for p in pts], ".-", ms=3)
            ax.set_xlabel("optimizer step"); ax.set_ylabel("CE4 (train, 4-class)")
            ax.set_title("Training loss (CE4)"); ax.grid(alpha=.3)
            fig.tight_layout(); fig.savefig(OUT / "curve_loss.png", dpi=110); plt.close(fig)
        vps = [json.loads(x) for x in (OUT / "val_curve.jsonl").read_text(encoding="utf-8").splitlines()
               if x.strip()] if (OUT / "val_curve.jsonl").exists() else []
        if vps:
            fig, ax = plt.subplots(figsize=(8, 4))
            xs = range(len(vps))
            ax.plot(xs, [v["full_acc"] for v in vps], "o-", label="Full")
            ax.plot(xs, [v["hb_acc"] for v in vps], "s--", label="HB")
            ax.plot(xs, [v["mc_acc"] for v in vps], "^--", label="MC")
            ax.set_xticks(list(xs)); ax.set_xticklabels([v["tag"] for v in vps], rotation=20)
            ax.set_ylabel("acc"); ax.set_ylim(0, 1); ax.legend(); ax.grid(alpha=.3)
            ax.set_title("Internal val acc (q256 balanced) + step0 full")
            fig.tight_layout(); fig.savefig(OUT / "curve_val.png", dpi=110); plt.close(fig)
    except Exception as e:
        print(f"[plot] 跳过: {e}", flush=True)
    peak_a = torch.cuda.max_memory_allocated() / 2**30
    peak_r = torch.cuda.max_memory_reserved() / 2**30
    (OUT / "final_report.json").write_text(json.dumps(
        {"best": list(best), "best_dir": str(best_dir) if best_dir else "BASE",
         "dev": dev_summary,
         "train_opt_steps": opt_step, "skipped": len(skipped),
         "oom_retry_ok": len(oom_retry_ok),
         "peak_alloc_gib": round(peak_a, 2), "peak_res_gib": round(peak_r, 2),
         "train_min": round((time.time() - t_run) / 60, 1),
         "finished_at": time.strftime("%H:%M:%S")}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    mem("final", torch)
    print(f"[done] opt_steps={opt_step} best={best} 总耗时 {(time.time()-t_run)/60:.1f}min",
          flush=True)


if __name__ == "__main__":
    main()
