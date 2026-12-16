"""
HEARTBEAT Track1 Task1 — Realtime-Venus-Audio 端到端 Zero-shot 推理
Windows 兼容版 (无 fcntl, 无硬编码 .cuda(), 动态设备管理)

合规: 单个端到端模型, 无级联, 无融合, 无训练, dev 仅做验证。

用法:
  单条测试:   python venus_zeroshot.py --mode single --sample-id 00001
  20条混合:   python venus_zeroshot.py --mode batch --limit 20
  完整dev:    python venus_zeroshot.py --mode batch
  CPU调试:    python venus_zeroshot.py --mode single --sample-id 00001 --device cpu --no-quant
"""
import os
os.environ.update(USE_TF="0", TRANSFORMERS_NO_TF="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
import argparse
import io
import json
import math
import os
import re
import sys
import time
import base64
from pathlib import Path

import numpy as np

# ============ 路径 ============
BASE = Path(r"D:\具身大作业\HEARTBEAT_challenge_baseline-main")
MODEL_DIR = Path(r"E:\models\venus-bin-clean")  # .bin 格式 (硬链接副本), 避开 safetensors mmap 崩溃; 原始权重未动
CONFIG_DEV = BASE / "downloads" / "packed" / "config_dev_local.json"
OUT_DIR = BASE / "outputs" / "venus_zeroshot"
GT_PATH = OUT_DIR / "dev_ground_truth.jsonl"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# ============ 官方 mcq_prompt (data_io.py 原样) ============
def mcq_prompt(row):
    options = row["options"]
    return "\n".join(
        [
            row["prompt"],
            *(f"{key}. {options[key]}" for key in "ABCD"),
            "只输出正确选项字母 A、B、C 或 D。",
        ]
    )

# ============ 官方音频解码 (infer.py 原样, 不截断) ============
def decode_audio(media_bytes, target_rate=16000):
    import soundfile as sf
    audio, rate = sf.read(io.BytesIO(media_bytes), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != target_rate:
        from scipy.signal import resample_poly
        divisor = math.gcd(rate, target_rate)
        audio = resample_poly(audio, target_rate // divisor, rate // divisor)
    return np.asarray(audio, dtype=np.float32)

# ============ 纯 mmap 的 dev 数据读取器 (无 zarr/pyarrow/numcodecs 依赖) ============
# 数据来自 extract_dev_cache.py 生成的一次性解压缓存
import mmap

DEV_CACHE = BASE / "outputs" / "dev_cache"

class DevReader:
    def __init__(self, cache_dir=DEV_CACHE):
        cache_dir = Path(cache_dir)
        with open(cache_dir / "meta.json", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.num_rows = self.meta["num_rows"]
        self._rec_f = open(cache_dir / "records_data.bin", "rb")
        self._rec = mmap.mmap(self._rec_f.fileno(), 0, access=mmap.ACCESS_READ)
        self._med_f = open(cache_dir / "media_data.bin", "rb")
        self._med = mmap.mmap(self._med_f.fileno(), 0, access=mmap.ACCESS_READ)
        self._rec_offsets = np.fromfile(cache_dir / "records_offsets.bin", dtype="<i8")
        self._media_offsets = np.fromfile(cache_dir / "media_offsets.bin", dtype="<i8")

    def prepare(self):
        pass

    def read_row_json(self, idx):
        a, b = int(self._rec_offsets[idx]), int(self._rec_offsets[idx + 1])
        return json.loads(self._rec[a:b])

    def read_media(self, blob_index):
        a, b = int(self._media_offsets[blob_index]), int(self._media_offsets[blob_index + 1])
        return self._med[a:b]

    @staticmethod
    def resolve_media(obj, reader):
        """递归把 {'venus_blob_index': N} 替换为真实 bytes"""
        if isinstance(obj, dict):
            if set(obj.keys()) == {"venus_blob_index"}:
                return reader.read_media(int(obj["venus_blob_index"]))
            return {k: DevReader.resolve_media(v, reader) for k, v in obj.items()}
        if isinstance(obj, list):
            return [DevReader.resolve_media(v, reader) for v in obj]
        return obj

# ============ 元数据加载 (含路由, 无 answer 泄漏) ============
def load_samples(reader, split="all", limit=None):
    """从 metadata jsonl 读 sample 列表; 音频按需从 Zarr 解码。
    路由依据 options 内容 (含 WAIT/RESPOND/CONTINUE/YIELD → HB)。"""
    meta_path = BASE / "outputs" / "metadata" / "dev_metadata.jsonl"
    with open(meta_path, encoding="utf-8") as f:
        records = [json.loads(l) for l in f]

    behavior_keywords = ["WAIT", "RESPOND", "CONTINUE", "YIELD"]
    samples = []
    for r in records:
        all_text = " ".join(str(o).upper() for o in r["options"])
        task = "HB" if any(kw in all_text for kw in behavior_keywords) else "MC"
        if split != "all" and task != split:
            continue
        samples.append({
            "sample_id": r["sample_id"],
            "task_type": task,
            "prompt": r["prompt"],
            "options": {k: v for k, v in zip("ABCD", r["options"])},
        })
        if limit and len(samples) >= limit:
            break
    return samples

# ============ 模型加载 ============
def load_model(args):
    os.environ.update(USE_TF="0", TRANSFORMERS_NO_TF="1")
    import torch
    from transformers import AutoModel, AutoProcessor, AutoTokenizer
    from transformers.cache_utils import DynamicCache

    # 官方 runtime 兼容补丁
    if not hasattr(DynamicCache, "seen_tokens"):
        DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())
    if not hasattr(DynamicCache, "get_usable_length"):
        DynamicCache.get_usable_length = lambda self, n, layer_idx=0: self.get_seq_length(layer_idx)

    base = str(MODEL_DIR)
    # 量化副本需完整 (index + 全部 11 分片) 才启用; 否则用 .bin 目录现场量化
    quant_cache = Path(r"E:\models\venus-nf4")
    has_index = any(quant_cache.glob("*.index.json"))
    use_cache = (quant_cache / "config.json").is_file() and has_index and args.quant
    if use_cache:
        base = str(quant_cache)
        print(f"[load] 使用量化副本: {base}")

    torch.manual_seed(42)
    # GPU 预算可用环境变量下调 (桌面进程占用显存时避免 device_map=auto 超配 OOM)
    _gpu_mib = os.environ.get("VENUS_GPU_MAX_MIB", "7500")

    kwargs = dict(
        trust_remote_code=True,
        attn_implementation="sdpa",
        init_tts=False,       # 禁用 TTS
        init_vision=False,    # 禁用 vision
        low_cpu_mem_usage=True,
    )

    if use_cache:
        # 磁盘副本已是 NF4 量化, 直接 device_map 加载
        kwargs["device_map"] = "auto"
        kwargs["max_memory"] = {0: f"{_gpu_mib}MiB", "cpu": "4500MiB"}
        print("[load] 加载磁盘 NF4 量化副本 (无需再量化)")
    elif args.quant and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            # 音频链路保持 BF16 精度
            llm_int8_skip_modules=["apm", "resampler", "audio_projection_layer"],
        )
        kwargs["device_map"] = "auto"
        kwargs["max_memory"] = {0: f"{_gpu_mib}MiB", "cpu": "4500MiB"}
        print("[load] NF4 4bit + double quant, 音频编码器 BF16, device_map=auto")
    else:
        kwargs["torch_dtype"] = torch.bfloat16
        if torch.cuda.is_available():
            kwargs["device_map"] = "auto"
            print("[load] BF16 全精度, device_map=auto")
        else:
            kwargs["device_map"] = None
            print("[load] BF16 CPU (需要 >16GB 空闲内存, 仅调试)")

    t0 = time.time()
    model = AutoModel.from_pretrained(base, **kwargs)
    model = model.eval()
    print(f"[load] 模型加载完成: {time.time() - t0:.1f}s")

    # 官方 apm attention 输出兼容补丁
    if hasattr(model, "apm"):
        for layer in model.apm.modules():
            if hasattr(layer, "self_attn"):
                def attention(*a, original=layer.self_attn.forward, **kw):
                    result = original(*a, **kw)
                    return ((*result, None)
                            if isinstance(result, tuple) and len(result) == 2
                            else result)
                layer.self_attn.forward = attention

    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(base, trust_remote_code=True)
    return model, tokenizer, processor

# ============ 显存/内存统计 ============
def mem_stats():
    import torch
    stats = {}
    if torch.cuda.is_available():
        stats["gpu_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
        stats["gpu_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1024**3, 2)
    try:
        import psutil
        stats["ram_used_gb"] = round(psutil.virtual_memory().used / 1024**3, 2)
    except ImportError:
        pass
    return stats

# ============ 单样本推理 ============
def infer_one(model, tokenizer, processor, reader, sample, idx_map):
    import torch
    raw = reader.read_row_json(idx_map[sample["sample_id"]])
    row = DevReader.resolve_media(raw, reader)
    content = []
    ref = row.get("assistant_reference_audio")
    if ref:
        ref_bytes = ref.get("bytes", b"") if isinstance(ref, dict) else ref
        if ref_bytes:
            content.extend(["以下是助手声音参考：", decode_audio(ref_bytes), "以下是待判断对话："])

    audio_raw = row.get("audio", {})
    audio_bytes = audio_raw.get("bytes", b"") if isinstance(audio_raw, dict) else b""
    if not audio_bytes:
        raise ValueError("empty audio")

    # 完整音频, 不截断
    pcm = decode_audio(audio_bytes)
    content.extend([pcm, mcq_prompt(sample)])

    with torch.inference_mode():
        text = model.chat(
            msgs=[{"role": "user", "content": content}],
            tokenizer=tokenizer,
            processor=processor,
            do_sample=False,
            num_beams=1,
            max_new_tokens=16,
            generate_audio=False,
            enable_thinking=False,
            merge_audio_from_same_content=False,
            max_inp_length=16000,
        )
    text = str(text).strip()
    match = re.fullmatch(r"\s*([ABCD])[.。]?\s*", text)
    # 文本 token 数 (音频 token 另计: apm 约 25 token/s)
    text_tokens = len(tokenizer(mcq_prompt(sample)).input_ids)
    est_audio_tokens = int(len(pcm) / 16000 * 25)
    return text, (match.group(1) if match else None), len(pcm) / 16000, text_tokens, est_audio_tokens

# ============ 主流程 ============
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["single", "batch"], default="single")
    ap.add_argument("--sample-id", default="00001")
    ap.add_argument("--split", choices=["hb", "mc", "all"], default="all")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--quant", action="store_true", default=True)
    ap.add_argument("--no-quant", dest="quant", action="store_false")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ids-file", default=None,
                    help="JSONL with sample_id 字段, 只推这些样本 (分层验证用)")
    args = ap.parse_args()

    print("=" * 60)
    print("Realtime-Venus-Audio Zero-shot 端到端推理 (Windows)")
    print("=" * 60)

    print("[1] 加载模型 (必须最先, 避免与后续 C 扩展/mmap 冲突)...")
    model, tokenizer, processor = load_model(args)

    print("[2] 打开 dev 缓存 (纯 mmap 读取器)...")
    reader = DevReader()
    reader.prepare()
    print(f"    OK: {reader.num_rows} rows")

    idx_map = {f"{i+1:05d}": i for i in range(reader.num_rows)}

    if args.mode == "single":
        sample = next((s for s in load_samples(reader, "all", None)
                       if s["sample_id"] == args.sample_id), None)
        if not sample:
            print(f"❌ sample {args.sample_id} 不存在"); return
        t0 = time.time()
        raw, pred, dur, tt, at = infer_one(model, tokenizer, processor, reader, sample, idx_map)
        print(f"\n✅ sample={args.sample_id} task={sample['task_type']} 音频={dur:.1f}s")
        print(f"   原始输出: {raw!r}")
        print(f"   解析预测: {pred}")
        print(f"   tokens: 文本={tt} 音频≈{at} 合计≈{tt+at} (上限16000)")
        print(f"   耗时: {time.time()-t0:.1f}s")
        print(f"   显存: {mem_stats()}")
        return

    # ---- batch 模式 (断点续推) ----
    out_file = Path(args.out) if args.out else OUT_DIR / f"predictions_{args.split}.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_file.exists():
        with open(out_file, encoding="utf-8") as f:
            for l in f:
                try:
                    done.add(json.loads(l)["sample_id"])
                except Exception:
                    pass
    samples = [s for s in load_samples(reader, args.split, args.limit)
               if s["sample_id"] not in done]
    if args.ids_file:
        keep = set()
        with open(args.ids_file, encoding="utf-8") as f:
            for l in f:
                keep.add(json.loads(l)["sample_id"])
        samples = [s for s in samples if s["sample_id"] in keep]
    print(f"[3] 批量推理: 待推 {len(samples)} 条 (已完成 {len(done)}) → {out_file}")

    n_ok = n_fail = n_invalid = 0
    t_start = time.time()
    import torch
    with open(out_file, "a", encoding="utf-8") as f:
        for i, sample in enumerate(samples):
            sid = sample["sample_id"]
            t0 = time.time()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            try:
                raw, pred, dur, tt, at = infer_one(model, tokenizer, processor, reader, sample, idx_map)
                item = {"sample_id": sid, "task_type": sample["task_type"],
                        "prediction": pred, "raw_output": raw,
                        "audio_sec": round(dur, 1),
                        "text_tokens": tt, "est_audio_tokens": at,
                        "peak_gpu_gb": (round(torch.cuda.max_memory_allocated()/1024**3, 2)
                                        if torch.cuda.is_available() else None),
                        "elapsed_sec": round(time.time()-t0, 1)}
                n_ok += 1
                if pred is None:
                    n_invalid += 1
            except Exception as e:
                item = {"sample_id": sid, "task_type": sample["task_type"],
                        "prediction": None, "raw_output": "", "error": str(e)[:300],
                        "elapsed_sec": round(time.time()-t0, 1)}
                n_fail += 1
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 5 == 0 or i < 3:
                el = time.time() - t_start
                eta = el / (i + 1) * (len(samples) - i - 1)
                print(f"  [{i+1}/{len(samples)}] {sid} → {item.get('prediction')} "
                      f"({item['elapsed_sec']}s) ETA {eta/60:.0f}min {mem_stats()}")

    print(f"\n[done] ok={n_ok} fail={n_fail} 无法解析={n_invalid} 总耗时 {(time.time()-t_start)/60:.1f}min")
    print(f"  峰值显存: {mem_stats()}")

if __name__ == "__main__":
    main()
