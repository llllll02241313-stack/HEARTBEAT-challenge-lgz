"""Venus Task1 QLoRA 最小训练验证脚本 (仅准备; 不启动长时间训练)
合规: 仅官方 Train 音频 (train_diag_samples.npz, 100条HB); Dev 绝不参与训练。
最终形态仍为 单端到端模型 + 单 LoRA; 禁止独立模型融合/级联ASR。

研究点:
  任务二  logits_to_keep: 只对尾部监督位置过 lm_head, 不生成 [1, L, 151k] 全量 logits
          (MiniCPMO.forward 把 **kwargs 透传给 Qwen3ForCausalLM, 原生支持;
           本 transformers 版 ForCausalLMLoss 做全长 shift, 与截断 logits 不兼容,
           因此截断路径手动对齐 labels, 见 loss_trunc)
  任务三  冻结前缀: 默认不调用 enable_input_require_grads;
          在首个 LoRA 层前向钩子 detach hidden_states → 前缀层不建反向图、不存激活。
          --no-prefix-opt 复现 PEFT 默认 (input_require_grads) 行为作对照。
  任务四  三级配置 A/B/C (统一 NF4 double quant / 冻结 apm,resampler,audio_projection /
          batch_size=1 / gradient_checkpointing(use_reentrant=False) / use_cache=False)
  任务五  测量: 加载后/加LoRA后/forward峰值/backward峰值/step峰值显存,
          loss, 梯度范数, 可训练参数量, 单步耗时; 支持 --steps 1、--overfit 32、断点续跑。

用法:
  python venus_qlora_smoke.py --cfg B --steps 1 --verify
  python venus_qlora_smoke.py --cfg B --overfit 32 --epochs 2
  python venus_qlora_smoke.py --cfg A --steps 1 --full-logits --no-prefix-opt
"""
import os
os.environ.update(USE_TF="0", TRANSFORMERS_NO_TF="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, r"D:\具身大作业\HEARTBEAT_challenge_baseline-main")
import venus_zeroshot as vz

BASE = Path(r"D:\具身大作业\HEARTBEAT_challenge_baseline-main")
NPZ = BASE / "outputs" / "venus_zeroshot" / "train_diag_samples.npz"
SMOKE = BASE / "outputs" / "venus_zeroshot" / "qlora_smoke"
SMOKE.mkdir(parents=True, exist_ok=True)
# rank, alpha, 首层号 (末N层起点; 0=全部层, 官方 task1.yaml = C)
CFG = {"A": (4, 8, None, 8), "B": (8, 16, None, 16), "C": (16, 32, None, 36)}
IGNORE = -100


def mem(tag, torch):
    a = torch.cuda.memory_allocated() / 2**30
    r = torch.cuda.memory_reserved() / 2**30
    pk = torch.cuda.max_memory_allocated() / 2**30
    free, _ = torch.cuda.mem_get_info()
    print(f"[mem] {tag}: alloc={a:.2f} res={r:.2f} peak={pk:.2f} cuda_free={free/2**30:.2f}GB", flush=True)
    return {"tag": tag, "alloc": round(a, 3), "res": round(r, 3),
            "peak": round(pk, 3), "cuda_free": round(free / 2**30, 3)}


def load_records(limit=None):
    d = np.load(NPZ, allow_pickle=True)
    recs = []
    for i, raw in enumerate(d["records"]):
        r = json.loads(str(raw))
        ref = bytes(d["ref"][i])
        r["audio"] = bytes(d["audio"][i])
        r["ref"] = ref if ref else None
        recs.append(r)
        if limit and len(recs) >= limit:
            break
    return recs


def flatten_msgs(msgs):
    """复刻官方 chat(): ndarray→<audio>./</audio> 占位, 段间 \\n 连接"""
    text_msgs, audios = [], []
    for m in msgs:
        c = m["content"]
        if isinstance(c, list):
            parts = []
            for x in c:
                if isinstance(x, np.ndarray):
                    audios.append(x)
                    parts.append("<audio>./</audio>")
                else:
                    parts.append(str(x))
            c = "\n".join(parts)
        text_msgs.append({"role": m["role"], "content": c})
    return text_msgs, audios


def build_batch(model, processor, tokenizer, device, rec):
    """构造与 zero-shot 推理完全对齐的训练序列 (对齐官方 minicpmo.py 的
    assistant 轮渲染: think 块后先 prefill tts_bos 再接答案, 且该 prefill 不参与监督)。

    D1 实测: chat() 推理输入以 tts_bos 结尾; 旧训练序列在 think 块后直接接答案,
    条件上下文差一个 token (旧TF vs 生成 logits maxdiff 均值 0.66)。
    本实现: 训练输入文本 = 推理 prompt 文本 + 答案 + im_end + 换行,
    前缀与推理输入逐 token 相同 (32/32 验证), tts_bos 位置标签为 IGNORE。
    返回 (data, sup, s, L, m, k); s = 前缀长度(含 tts_bos), sup[0] 对应答案 token。"""
    import torch
    content = []
    if rec["ref"]:
        content.extend(["以下是助手声音参考：", vz.decode_audio(rec["ref"]), "以下是待判断对话："])
    content.extend([vz.decode_audio(rec["audio"]),
                    vz.mcq_prompt({"prompt": rec["prompt"], "options": rec["options"]})])
    user_msgs = [{"role": "user", "content": content}]
    tm_u, audios = flatten_msgs(user_msgs)
    kw = dict(tokenize=False, use_tts_template=True, enable_thinking=False)
    p_only = tokenizer.apply_chat_template(tm_u, add_generation_prompt=True, **kw)
    im_end_tok = "<" + "|" + "im_end" + "|" + ">"
    p_full = p_only + str(rec["answer"]) + im_end_tok + "\n"
    pr = dict(max_slice_nums=1, use_image_id=False, return_tensors="pt")
    out_p = processor([p_only], [[]], [audios], None, **pr)
    out_f = processor([p_full], [[]], [audios], None, **pr)
    ids_p = out_p["input_ids"][0].long()
    ids_f = out_f["input_ids"][0].long()
    tts_bos = tokenizer.convert_tokens_to_ids("<" + "|" + "tts_bos" + "|" + ">")
    tts_eos = tokenizer.convert_tokens_to_ids("<" + "|" + "tts_eos" + "|" + ">")
    s = len(ids_p)
    L = len(ids_f)
    # 边界校验: 训练前缀必须与推理输入逐 token 相同 (含 tts_bos, 不删除任何 token)
    assert ids_p[-1] == tts_bos, f"推理 prompt 未以 tts_bos 结尾: {ids_p[-5:]}"
    assert L > s and torch.equal(ids_f[:s], ids_p[:s]), \
        f"prompt 边界不一致: prefix mismatch (s={s}, L={L})"
    tail = ids_f[s:]
    im_end = tokenizer.convert_tokens_to_ids(im_end_tok)
    # 监督 = 尾部全部 token (答案字母 + im_end + 换行); tts 包装符若出现则屏蔽
    tts_mask = {tts_bos, tts_eos}
    sup = torch.tensor([IGNORE if int(t) in tts_mask else int(t) for t in tail],
                       dtype=torch.long)  # 长度 m = L-s, 与 tail 逐位对齐
    im_end_tok = "<" + "|" + "im_end" + "|" + ">"
    im_end = tokenizer.convert_tokens_to_ids(im_end_tok)
    tts_bos = tokenizer.convert_tokens_to_ids("<" + "|" + "tts_bos" + "|" + ">")
    tts_eos = tokenizer.convert_tokens_to_ids("<" + "|" + "tts_eos" + "|" + ">")
    tts_mask = {tts_bos, tts_eos}
    # 监督 = 尾部全部 token, 仅屏蔽 tts 包装符; 答案字母与 im_end 结束符参与 loss
    sup = torch.tensor([IGNORE if int(t) in tts_mask else int(t) for t in tail],
                       dtype=torch.long)  # 长度 m = L-s, 与 tail 逐位对齐
    m = len(sup)
    k = int((sup != IGNORE).sum())
    assert k >= 2, f"监督 token 过少: tail={tail.tolist()}"
    data = {}
    for key, val in out_f.items():
        if key == "image_sizes":
            continue
        data[key] = val.to(device) if torch.is_tensor(val) else val
    # MiniCPMO.forward 要求 data 自带 position_ids (官方 chat: cumsum-1)
    if "position_ids" not in data:
        am = data["attention_mask"]
        if not torch.is_tensor(am):
            am = torch.tensor(am)
        data["position_ids"] = (am.long().to(device).cumsum(-1) - 1)
    return data, sup.to(device), s, L, m, k


def install_prefix_detach(llm_model, first_trainable):
    """任务三: 首个 LoRA 层入口 detach → 前缀不建反向图 (返回 handles 供撤销)"""
    import torch

    def pre_hook(module, args):
        hs = args[0]
        if torch.is_tensor(hs) and hs.requires_grad:
            return (hs.detach(),) + tuple(args[1:])
        return None

    h = llm_model.layers[first_trainable].register_forward_pre_hook(pre_hook)
    return [h]


def setup_lora(model, rank, alpha, n_layers, dropout=0.05):
    """统一: NF4 基座上仅给末 n_layers 层 q_proj/v_proj 加 LoRA;
    不调用 prepare_model_for_kbit_training / enable_input_require_grads
    (避免 PEFT 强制前缀建图); GC 用非重入模式。"""
    import torch
    from peft import LoraConfig, TaskType, get_peft_model

    total = model.llm.config.num_hidden_layers
    first = total - n_layers
    # 显式冻结音频链路 (apm/resampler/audio_projection), 与官方 task1.yaml 一致
    for name, p in model.named_parameters():
        if name.startswith(("apm.", "resampler.", "audio_projection")):
            p.requires_grad_(False)
    cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=alpha,
        lora_dropout=dropout, target_modules=["q_proj", "v_proj"],
        layers_to_transform=list(range(first, total)),
    )
    peft = get_peft_model(model, cfg)
    peft.print_trainable_parameters()
    # gradient checkpointing: 非重入 (官方 use_reentrant_gc: false)
    peft.base_model.model.llm.model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    peft.base_model.model.llm.config.use_cache = False
    peft.base_model.model.llm.model.config.use_cache = False
    return peft, first


def fwd_loss(peft, data, s, L, sup, m, full_logits, torch):
    """full_logits=True: 生成 [1,L,V] 再截取 (对照);
    False: logits_to_keep=m+1, lm_head 只过尾部 m+1 个位置 (优化路径)。
    causal shift: 位置 p 的 logits 预测 token p+1 → tail 第 j 个 token (位置 s+j)
    需要位置 s-1+j 的 logits; 截断取最后 m+1 个位置 (s-1..L-1),
    行 j (0..m-1) ↔ tail[j], 用 sup!=IGNORE 选行。"""
    import torch.nn.functional as F
    # PEFT 包装后仍走 MiniCPMO.forward(data, **kwargs) → Qwen3ForCausalLM
    inner = peft.get_base_model()
    if full_logits:
        res = inner(data)
        logits = res.logits[0, s - 1:L - 1]        # [m, V]
    else:
        res = inner(data, logits_to_keep=m + 1)
        logits = res.logits[0, :m]                  # [m, V]
    mask = sup != IGNORE
    loss = F.cross_entropy(logits[mask].float().reshape(-1, logits.shape[-1]), sup[mask])
    return loss, res


def grad_stats(peft, torch):
    """返回 (有梯度的可训练参数数, 总梯度范数, 每层LoRA梯度范数)"""
    import re as _re
    names, sq = [], 0.0
    per_layer = {}
    for n, p in peft.named_parameters():
        if p.requires_grad and p.grad is not None:
            names.append(n)
            g2 = float(p.grad.detach().float().norm()) ** 2
            sq += g2
            m = _re.search(r"layers\.(\d+)\.", n)
            key = int(m.group(1)) if m else -1
            per_layer[key] = per_layer.get(key, 0.0) + g2
    per_layer = {k: round(v ** 0.5, 5) for k, v in sorted(per_layer.items())}
    return len(names), sq ** 0.5, per_layer


def collect_grads(peft, torch):
    return {n: p.grad.detach().float().clone()
            for n, p in peft.named_parameters() if p.requires_grad and p.grad is not None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", choices="ABC", default="B")
    ap.add_argument("--steps", type=int, default=1, help="optimizer step 数")
    ap.add_argument("--overfit", type=int, default=0, help=">0: 前K条循环过拟合")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--full-logits", action="store_true", help="对照: 全量 logits 再截取")
    ap.add_argument("--no-prefix-opt", action="store_true", help="对照: PEFT input_require_grads")
    ap.add_argument("--verify", action="store_true", help="验证截断/全量路径 loss+梯度一致性")
    ap.add_argument("--force", action="store_true", help="跳过 GPU 空闲检查")
    args = ap.parse_args()

    import torch
    free, total = torch.cuda.mem_get_info()
    print(f"[gpu] free={free/2**30:.2f}/{total/2**30:.2f}GB")
    # 8GB 卡: 需推理进程退出后 (free≥6.5GB) 才可冒烟; 训练显存可行性由本脚本实测
    if free < 6.5 * 2**30 and not args.force:
        print("❌ GPU 空闲显存不足 (推理任务可能仍在运行); 加 --force 强制执行")
        return
    torch.cuda.reset_peak_memory_stats()

    records = load_records()
    print(f"[data] Train HB 样本: {len(records)} (仅官方 Train, 无 Dev)")

    class _Q:
        quant = True
        device = "auto"
    model, tokenizer, processor = vz.load_model(_Q())
    # 训练模式会触发 get_vision_embedding 的 dummy-image 分支 (self.training),
    # 访问已被 init_vision=False 移除的 resampler/vpm。本训练无图像输入,
    # 该分支仅为全量微调时保持 vision 参数在图中, 对 LoRA 无意义 → 打桩返回空。
    model.get_vision_embedding = lambda data: [[] for _ in data["input_ids"]]
    model.train()
    results = {"cfg": args.cfg, "mem": [mem("after_load", torch)]}

    rank, alpha, _, n_layers = CFG[args.cfg]
    total_layers = model.llm.config.num_hidden_layers
    print(f"[lora] rank={rank} alpha={alpha} 末{n_layers}/{total_layers}层 q_proj,v_proj")
    peft, first_layer = setup_lora(model, rank, alpha, n_layers)
    results["mem"].append(mem("after_lora", torch))

    if args.no_prefix_opt:
        print("[prefix] 对照模式: enable_input_require_grads (前缀建图)")
        peft.enable_input_require_grads()
        handles = []
    else:
        handles = install_prefix_detach(peft.base_model.model.llm.model, first_layer)
        print(f"[prefix] 优化模式: layer{first_layer} 入口 detach, 前缀不建反向图")

    trainable = [p for p in peft.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(f"[params] 可训练: {n_train/1e6:.2f}M")
    results["trainable_params"] = n_train

    try:
        from bitsandbytes.optim import PagedAdamW8bit
        opt = PagedAdamW8bit(trainable, lr=args.lr)
        print("[opt] PagedAdamW8bit")
    except Exception as e:
        opt = torch.optim.AdamW(trainable, lr=args.lr)
        print(f"[opt] 回退 AdamW: {e}")

    if args.verify:
        rec = records[0]
        dev0 = next(model.llm.parameters()).device
        peft.zero_grad(set_to_none=True)
        try:
            data, sup, s, L, m, k = build_batch(model, processor, tokenizer, dev0, rec)
            lf, _ = fwd_loss(peft, data, s, L, sup, m, True, torch)
        except torch.cuda.OutOfMemoryError:
            # 全量 [1,L,V] 路径在 8GB 卡上放不下 → 回退最短 Train 样本做一致性测试
            rec = min(records, key=lambda r: len(r["audio"]))
            print(f"[verify] 长音频全量路径 OOM → 回退最短样本 {rec['sample_id']}")
            torch.cuda.empty_cache()
            data, sup, s, L, m, k = build_batch(model, processor, tokenizer, dev0, rec)
            lf, _ = fwd_loss(peft, data, s, L, sup, m, True, torch)
        print(f"[verify] sid={rec['sample_id']} L={L} s={s} m={m} k={k} "
              f"(lm_head 位置: {m+1} vs {L})")
        lf.backward(); gf = collect_grads(peft, torch); nf = grad_stats(peft, torch)[1]
        dl = float(lf.detach())
        peft.zero_grad(set_to_none=True)
        lt, _ = fwd_loss(peft, data, s, L, sup, m, False, torch)
        lt.backward(); gt = collect_grads(peft, torch); nt = grad_stats(peft, torch)[1]
        dl2 = float(lt.detach())
        gmax = max(float((gf[n] - gt[n]).abs().max()) for n in gf)
        print(f"[verify] loss full={dl:.6f} trunc={dl2:.6f} |Δ|={abs(dl-dl2):.2e}")
        print(f"[verify] gradnorm full={nf:.4f} trunc={nt:.4f} max|Δgrad|={gmax:.2e}")
        results["verify"] = {"loss_full": dl, "loss_trunc": dl2,
                             "gnorm_full": nf, "gnorm_trunc": nt, "max_dgrad": gmax}
        del data, gf, gt
        torch.cuda.empty_cache()

    # 断点续跑
    state_f = SMOKE / f"state_{args.cfg}.json"
    start = 0
    if state_f.exists():
        start = json.loads(state_f.read_text(encoding="utf-8")).get("steps_done", 0)
        print(f"[resume] 已完成 {start} 步, 继续")
    metrics_f = SMOKE / f"metrics_{args.cfg}.jsonl"

    if args.overfit:
        seq = [i % args.overfit for _ in range(args.epochs) for i in range(args.overfit)]
    else:
        seq = list(range(min(args.steps, len(records))))
    device = next(model.llm.parameters()).device
    n_done = start
    for si, idx in enumerate(seq):
        if si < start:
            continue
        rec = records[idx % len(records)]
        t0 = time.time()
        data, sup, s, L, m, k = build_batch(model, processor, tokenizer, device, rec)
        t_prep = time.time() - t0
        torch.cuda.reset_peak_memory_stats()
        peft.zero_grad(set_to_none=True)
        loss, _ = fwd_loss(peft, data, s, L, sup, m, args.full_logits, torch)
        m_fwd = mem(f"fwd sid={rec['sample_id']} L={L} k={k}", torch)
        loss_finite = bool(torch.isfinite(loss))
        assert loss_finite, f"loss 非有限: {loss}"
        t1 = time.time()
        loss.backward()
        n_g, gn, per_layer = grad_stats(peft, torch)
        m_bwd = mem("bwd", torch)
        snap = {n: p.detach().clone() for n, p in peft.named_parameters()
                if p.requires_grad and "lora_B" in n}
        opt.step()
        m_step = mem("step", torch)
        pchg = max(float((p.detach() - snap[n]).abs().max())
                   for n, p in peft.named_parameters() if n in snap)
        t_all = time.time() - t0
        n_done = si + 1
        item = {"step": n_done, "sample_id": rec["sample_id"], "L": L, "k": k,
                "loss": round(float(loss.detach()), 5), "loss_finite": loss_finite,
                "grad_norm": round(gn, 4), "grad_per_layer": per_layer,
                "param_max_change": round(pchg, 6),
                "grad_params": n_g, "prep_s": round(t_prep, 1), "total_s": round(t_all, 1),
                "mem_fwd": m_fwd, "mem_bwd": m_bwd, "mem_step": m_step}
        item["peak"] = max(m_fwd["peak"], m_bwd["peak"], m_step["peak"])
        print(f"[train] {json.dumps({k2: item[k2] for k2 in ('step','sample_id','L','k','loss','grad_norm','total_s','peak')}, ensure_ascii=False)}", flush=True)
        with open(metrics_f, "a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
        results["mem"] += [m_fwd, m_bwd, m_step]
        peft.save_pretrained(SMOKE / f"adapter_{args.cfg}")
        state_f.write_text(json.dumps({"steps_done": n_done}), encoding="utf-8")
        del data, loss
        torch.cuda.empty_cache()

    (SMOKE / f"summary_{args.cfg}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[done]", args.cfg, "steps_done=", n_done)


if __name__ == "__main__":
    main()