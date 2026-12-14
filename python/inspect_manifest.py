#!/usr/bin/env python3
"""Exact, non-overlapping tensor manifest and fp8_scales auditor for CohereLabs/cohere-transcribe-2.0."""

from collections import defaultdict
import json
from pathlib import Path
from huggingface_hub import snapshot_download
from safetensors import safe_open
import torch


MODEL_ID = "CohereLabs/cohere-transcribe-2.0"


def classify_tensor(name: str) -> str:
    if name.startswith("encoder.pre_encode.conv."):
        return "encoder.pre_encode.conv"
    if name.startswith("encoder.pre_encode.out."):
        return "encoder.pre_encode.out"
    if name.startswith("encoder.layers."):
        parts = name.split(".")
        sub = ".".join(parts[3:])
        if sub.startswith("self_attn.linear_q.") or sub.startswith("self_attn.linear_k.") or sub.startswith("self_attn.linear_v."):
            return "encoder.self_attn.qkv"
        if sub.startswith("self_attn.linear_out."):
            return "encoder.self_attn.out"
        if sub.startswith("self_attn.q_norm.") or sub.startswith("self_attn.k_norm."):
            return "encoder.self_attn.qk_norm"
        if sub.startswith("feed_forward1.gate_proj.") or sub.startswith("feed_forward2.gate_proj."):
            return "encoder.ffn.gate"
        if sub.startswith("feed_forward1.up_proj.") or sub.startswith("feed_forward2.up_proj."):
            return "encoder.ffn.up"
        if sub.startswith("feed_forward1.down_proj.") or sub.startswith("feed_forward2.down_proj."):
            return "encoder.ffn.down"
        if sub.startswith("conv.pointwise_conv1."):
            return "encoder.conv.pw1"
        if sub.startswith("conv.pointwise_conv2."):
            return "encoder.conv.pw2"
        if sub.startswith("conv.depthwise_conv."):
            return "encoder.conv.dw"
        if sub.startswith("conv.batch_norm."):
            return "encoder.conv.bn"
        if sub.startswith("norm_"):
            return "encoder.norm"
        return f"encoder.other:{sub}"
    if name.startswith("encoder."):
        return f"encoder.top:{name}"
    if name.startswith("transf_decoder."):
        if "embed" in name or "lm_head" in name or "log_softmax" in name:
            return "decoder.embed_lmhead"
        if ".self_attention.q_proj" in name or ".self_attention.k_proj" in name or ".self_attention.v_proj" in name or ".self_attention.o_proj" in name:
            return "decoder.self_attn.proj"
        if ".cross_attention.q_proj" in name or ".cross_attention.k_proj" in name or ".cross_attention.v_proj" in name or ".cross_attention.o_proj" in name:
            return "decoder.cross_attn.proj"
        if ".ffn.gate_proj" in name or ".ffn.up_proj" in name:
            return "decoder.ffn.gate_up"
        if ".ffn.down_proj" in name:
            return "decoder.ffn.down"
        if "norm" in name:
            return "decoder.norm"
        return f"decoder.other:{name}"
    if name.startswith("aux_ctc.heads."):
        return "aux_ctc.ctc_80ms_head"
    if name.startswith("aux_ctc.boundary_head."):
        return "aux_ctc.boundary_10ms_head"
    return f"other:{name}"


def main() -> None:
    snap = Path(snapshot_download(MODEL_ID, local_files_only=True, ignore_patterns=["assets/*", "tests/*"]))
    print(f"Snapshot: {snap}")

    model_file = snap / "model.safetensors"
    fp8_file = snap / "fp8_scales.safetensors"

    cat_params = defaultdict(int)
    cat_bytes = defaultdict(int)
    cat_count = defaultdict(int)
    enc_block_params = defaultdict(int)
    tensors_meta = []

    dtype_bytes = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8, "I32": 4, "I8": 1}
    total_params = 0
    total_bytes = 0

    with safe_open(model_file, framework="pt", device="cpu") as f:
        for k in sorted(f.keys()):
            sl = f.get_slice(k)
            shape = list(sl.get_shape())
            dtype = str(sl.get_dtype())
            n = 1
            for s in shape:
                n *= s
            b = n * dtype_bytes.get(dtype, 2)
            cat = classify_tensor(k)
            cat_params[cat] += n
            cat_bytes[cat] += b
            cat_count[cat] += 1
            total_params += n
            total_bytes += b
            tensors_meta.append({"name": k, "shape": shape, "dtype": dtype, "params": n, "bytes": b, "category": cat})

            if k.startswith("encoder.layers."):
                layer_idx = int(k.split(".")[2])
                if layer_idx < 8:
                    enc_block_params["BlockA_L0_7 (feeds 80ms CTC)"] += n
                elif layer_idx < 24:
                    enc_block_params["BlockB_L8_23 (feeds 10ms Boundary)"] += n
                else:
                    enc_block_params["BlockC_L24_47 (text only)"] += n

    assert sum(cat_params.values()) == total_params, "Category sum mismatch!"

    print(f"\nTotal tensors: {len(tensors_meta)} | Total params: {total_params:,} ({total_params/1e6:.2f} M) | Raw size: {total_bytes/1e9:.3f} GB\n")
    print(f"{'Category':32s} | {'Tensors':>7s} | {'Params (M)':>10s} | {'Share':>6s} | {'BF16 MB':>8s}")
    print("-" * 76)
    for cat, n in sorted(cat_params.items(), key=lambda kv: -kv[1]):
        print(f"{cat:32s} | {cat_count[cat]:7d} | {n/1e6:10.3f} | {100*n/total_params:5.2f}% | {cat_bytes[cat]/1e6:8.2f}")

    print("\nEncoder depth blocks (note: config word_timestamp_layer=8, word_boundary_layer=24):")
    for blk, n in enc_block_params.items():
        print(f"  {blk:40s}: {n/1e6:8.2f} M ({100*n/total_params:5.2f}%)")

    # Inspect fp8_scales.safetensors
    fp8_stats = {}
    with safe_open(fp8_file, framework="pt", device="cpu") as f:
        vals = []
        sample = []
        for k in sorted(f.keys()):
            t = f.get_tensor(k)
            v = float(t.item())
            vals.append(v)
            if len(sample) < 10:
                sample.append((k, v))
        tvals = torch.tensor(vals)
        fp8_stats = {
            "count": len(vals),
            "min": float(tvals.min()),
            "median": float(tvals.median()),
            "max": float(tvals.max()),
            "sample": sample,
        }
    print(f"\nfp8_scales.safetensors: {fp8_stats['count']} scalars | min={fp8_stats['min']:.5g} median={fp8_stats['median']:.5g} max={fp8_stats['max']:.5g}")
    for k, v in fp8_stats["sample"][:6]:
        print(f"  {k:36s} = {v:.6g}")

    out_path = Path(__file__).resolve().parent.parent / "results" / "tensor_manifest.json"
    out_path.write_text(json.dumps({
        "model_id": MODEL_ID,
        "snapshot": str(snap),
        "total_tensors": len(tensors_meta),
        "total_params": total_params,
        "total_bytes": total_bytes,
        "categories": {k: {"tensors": cat_count[k], "params": cat_params[k], "bytes": cat_bytes[k]} for k in cat_params},
        "encoder_depth_blocks": dict(enc_block_params),
        "fp8_scales": fp8_stats,
        "tensors": tensors_meta,
    }, indent=2))
    print(f"\nSaved manifest to {out_path}")


if __name__ == "__main__":
    main()
