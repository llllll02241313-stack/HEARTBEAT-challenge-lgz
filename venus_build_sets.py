"""构建第一轮正式训练数据集 (仅官方 Train, 严格不触碰 Dev):
  train256.npz : HB 128 (GT A/B/C/D 各32) + MC 128
  trainval256.npz : 独立验证 HB 128 (各32) + MC 128, 与训练集零重叠
输出 schema 与 train_diag_samples.npz 完全一致 (records/audio/ref object 数组)。
"""
import os, sys, json, random, time, argparse
import numpy as np
import fsspec, zarr

ap = argparse.ArgumentParser()
ap.add_argument("--hb-per", type=int, default=32, help="每类 HB 训练条数 (train/val 各)")
ap.add_argument("--mc-n", type=int, default=128, help="MC 训练条数 (train/val 各)")
ap.add_argument("--prefix", default="train", help="输出名: {prefix}{N}.npz / {prefix}{N}val.npz")
ap.add_argument("--seed", type=int, default=20261216)
args = ap.parse_args()

PACKED = r"D:\具身大作业\HEARTBEAT_challenge_baseline-main\downloads\packed"
OUTDIR = r"D:\具身大作业\HEARTBEAT_challenge_baseline-main\outputs\venus_zeroshot"
BW = ["WAIT", "RESPOND"]

def task_of(row):
    opts = row.get("options") or {}
    text = " ".join([str(row.get("prompt", ""))] + [str(v) for v in opts.values()]).upper()
    return "HB" if all(k in text for k in BW) else "MC"

def gt_of(row):
    a = str(row.get("answer", "")).strip()
    return a[0] if a and a[0] in "ABCD" else None

t0 = time.time()
fs = fsspec.filesystem('reference', fo=os.path.join(PACKED, "config.json"), skip_instance_cache=True)
store = zarr.LRUStoreCache(fs.get_mapper(''), max_size=192*1024*1024)
root = zarr.Group(store, path='data/HEARTBEAT_Challenge/track1/task1/train', read_only=True)

# 第一遍: 元数据分桶 (不加载 media, 省内存)
hb_by_gt, mc_rows = {g: [] for g in "ABCD"}, []
for k in sorted(root.group_keys()):
    g = root[k]
    n = int(g.attrs['num_rows'])
    ro = np.asarray(g['records_offsets'][:], dtype=np.int64)
    rd = np.asarray(g['records_data'][:])
    for i in range(n):
        row = json.loads(bytes(rd[ro[i]:ro[i+1]]))
        sid = row.get("sample_id")
        if task_of(row) == "HB":
            gt = gt_of(row)
            if gt:
                hb_by_gt[gt].append((k, i, sid))
        else:
            mc_rows.append((k, i, sid))
    del rd
print(f"HB分桶: {{g: len(hb_by_gt[g]) for g in 'ABCD'}}  MC: {len(mc_rows)}  {time.time()-t0:.0f}s")

random.seed(args.seed)
# 训练集: HB 每类 hb_per, MC mc_n; 验证集: 从剩余样本再各取同量 (零重叠)
train_sel, val_sel = [], []
for gt in "ABCD":
    pool = hb_by_gt[gt].copy()
    random.shuffle(pool)
    train_sel += [(k, i, sid, "HB", gt) for (k, i, sid) in pool[:args.hb_per]]
    val_sel += [(k, i, sid, "HB", gt) for (k, i, sid)
                in pool[args.hb_per:2 * args.hb_per]]
mc_pool = mc_rows.copy()
random.shuffle(mc_pool)
train_sel += [(k, i, sid, "MC", None) for (k, i, sid) in mc_pool[:args.mc_n]]
# MC 的 gt 在第二遍读取行数据时补齐
val_sel += [(k, i, sid, "MC", None) for (k, i, sid)
            in mc_pool[args.mc_n:2 * args.mc_n]]
assert len(train_sel) == 4 * args.hb_per + args.mc_n
assert len(val_sel) == 4 * args.hb_per + args.mc_n

def extract(sel, out_npz):
    recs, auds, refs = [], [], []
    cache = {}
    for j, (k, i, sid, task, gt) in enumerate(sel):
        g = root[k]
        if k not in cache:
            ro = np.asarray(g['records_offsets'][:], dtype=np.int64)
            rd = np.asarray(g['records_data'][:])
            mo = np.asarray(g['media_offsets'][:], dtype=np.int64)
            cache[k] = (ro, rd, mo, g['media_data'])
        ro, rd, mo, md = cache[k]
        row = json.loads(bytes(rd[ro[i]:ro[i+1]]))
        md = g['media_data']
        def blob(b):
            if isinstance(b, dict) and "venus_blob_index" in b:
                bi = int(b["venus_blob_index"])
                return np.asarray(md[mo[bi]:mo[bi+1]]).tobytes()
            return None
        ab = blob((row.get("audio") or {}).get("bytes"))
        if not ab:
            print(f"  !! {sid} 无音频, 跳过"); continue
        rb = blob((row.get("assistant_reference_audio") or {}).get("bytes")) \
            if row.get("assistant_reference_audio") else None
        rec = {"sample_id": row["sample_id"], "prompt": row["prompt"],
               "options": row["options"], "answer": row.get("answer"),
               "task": task, "gt": gt or gt_of(row)}
        recs.append(json.dumps(rec, ensure_ascii=False))
        auds.append(ab)
        refs.append(rb)
        if (j + 1) % 32 == 0:
            print(f"  [{out_npz}] {j+1}/{len(sel)} {time.time()-t0:.0f}s", flush=True)
    np.savez(out_npz, records=np.array(recs, dtype=object),
             audio=np.array(auds, dtype=object),
             ref=np.array(refs, dtype=object), allow_pickle=True)
    print(f"已存 {out_npz}: {len(recs)} 条")

n_tot = 4 * args.hb_per + args.mc_n
extract(train_sel, os.path.join(OUTDIR, f"{args.prefix}{n_tot}.npz"))
extract(val_sel, os.path.join(OUTDIR, f"{args.prefix}{n_tot}val.npz"))
print(f"完成, 总耗时 {time.time()-t0:.0f}s")
