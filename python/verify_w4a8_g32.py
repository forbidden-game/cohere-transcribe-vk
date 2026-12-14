#!/usr/bin/env python3
"""Verify exact W4A8_G32 transcription accuracy across all 11 clips in results/bf16_reference.json.

Tests the exact math executed by the Vulkan W4A8_G32 DP4A Encoder & Decoder kernels:
  - Symmetric INT4 group-32 weights (FP16 scales, RTN)
  - Dynamic per-token symmetric INT8 activations (act_i8)
  - Exact offline SwiGLU diagonal channel smoothing (up_proj / s, down_proj * s)
  - Compares untied Q4_G32 lm_head vs F16/BF16 lm_head
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import soundfile as sf
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from metrics import error_rate
from quant_sweep import (
    MODEL_ID,
    ROOT,
    apply_quant_config,
    classify_module_name,
    collect_swiglu_down_amax,
)


def evaluate_transcription_only(model, processor, bf16_refs: list[dict]) -> dict:
    zh_ed = zh_n = en_ed = en_n = mix_ed = mix_n = noisy_ed = noisy_n = 0
    all_ed = all_n = drift_ed = drift_n = 0
    per_clip = []

    with torch.inference_mode():
        for ref in bf16_refs:
            wav, sr = sf.read(ref["path"], dtype="float32")
            inputs = processor.apply_transcription_request(wav, language=ref["lang"], sampling_rate=sr)
            inputs = inputs.to(model.device, dtype=model.dtype)

            out = model.generate(**inputs, return_alignment_logits=False)
            pred_text = processor.decode(
                out, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"]
            )[0]

            er, ed, nref = error_rate(ref["ref_text"], pred_text, ref["lang"])
            dr, ded, dn = error_rate(ref["pred_text"], pred_text, ref["lang"])

            all_ed += ed
            all_n += nref
            drift_ed += ded
            drift_n += dn
            if ref["category"].startswith("zh_clean") or ref["category"] == "zh_long":
                zh_ed += ed
                zh_n += nref
            elif ref["category"].startswith("en_clean"):
                en_ed += ed
                en_n += nref
            elif ref["category"] == "code_switch":
                mix_ed += ed
                mix_n += nref
            if "noisy" in ref["category"]:
                noisy_ed += ed
                noisy_n += nref

            per_clip.append({
                "id": ref["id"],
                "category": ref["category"],
                "pred_text": pred_text,
                "bf16_text": ref["pred_text"],
                "err_rate": er,
                "drift_vs_bf16": dr,
                "drift_edits": ded,
            })

    return {
        "zh_cer": zh_ed / max(zh_n, 1),
        "en_wer": en_ed / max(en_n, 1),
        "mixed_mer": mix_ed / max(mix_n, 1),
        "noisy_er": noisy_ed / max(noisy_n, 1),
        "overall_er": all_ed / max(all_n, 1),
        "drift_vs_bf16": drift_ed / max(drift_n, 1),
        "drift_edits": drift_ed,
        "drift_total": drift_n,
        "per_clip": per_clip,
    }


def main() -> None:
    bf16_ref_path = ROOT / "results" / "bf16_reference.json"
    bf16_refs = json.loads(bf16_ref_path.read_text())
    for r in bf16_refs:
        p = Path(r["path"])
        if not p.is_absolute():
            r["path"] = str(ROOT / p)
    print(f"Loaded {len(bf16_refs)} clips from {bf16_ref_path}", flush=True)

    snap = snapshot_download(MODEL_ID, local_files_only=True, ignore_patterns=["assets/*", "tests/*"])
    processor = AutoProcessor.from_pretrained(snap, local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        snap, dtype=torch.bfloat16, local_files_only=True
    ).eval()

    # Untie proj_out weight tensor so quantizing lm_head does NOT corrupt embed_tokens lookup table!
    if model.proj_out.weight.data_ptr() == model.model.decoder.embed_tokens.weight.data_ptr():
        model.proj_out.weight = nn.Parameter(model.proj_out.weight.detach().clone(), requires_grad=False)
        print("Untied proj_out.weight from embed_tokens.weight for accurate LM-head eval.", flush=True)

    orig_weights: dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.Conv1d)):
            orig_weights[name + ".weight"] = mod.weight.data.clone()
            if getattr(mod, "bias", None) is not None:
                orig_weights[name + ".bias"] = mod.bias.data.clone()

    # Calibrate SwiGLU down_proj activation maxima using 3 diverse clips (zh + en + code-switch)
    calib_ids = {"en_official_bcn", "zh_med_1", "mixed_zh_en"}
    calib_clips = [r for r in bf16_refs if r["id"] in calib_ids]
    print(f"Collecting SwiGLU down_proj amax on {len(calib_clips)} calibration clips...", flush=True)
    t0 = time.perf_counter()
    down_amax = collect_swiglu_down_amax(model, processor, calib_clips)
    max_val = max(float(v.max()) for v in down_amax.values())
    print(f"Collected {len(down_amax)} down_proj amax vectors in {time.perf_counter() - t0:.1f}s (max={max_val:.1f})", flush=True)

    # Summarize BF16 baseline across all 11 clips
    zh_ed = zh_n = en_ed = en_n = mix_ed = mix_n = noisy_ed = noisy_n = all_ed = all_n = 0
    for r in bf16_refs:
        all_ed += r["edits"]
        all_n += r["ref_len"]
        if r["category"].startswith("zh_clean") or r["category"] == "zh_long":
            zh_ed += r["edits"]
            zh_n += r["ref_len"]
        elif r["category"].startswith("en_clean"):
            en_ed += r["edits"]
            en_n += r["ref_len"]
        elif r["category"] == "code_switch":
            mix_ed += r["edits"]
            mix_n += r["ref_len"]
        if "noisy" in r["category"]:
            noisy_ed += r["edits"]
            noisy_n += r["ref_len"]
    bf16_summary = {
        "name": "BF16_reference",
        "est_gb": 4.295,
        "zh_cer": zh_ed / max(zh_n, 1),
        "en_wer": en_ed / max(en_n, 1),
        "mixed_mer": mix_ed / max(mix_n, 1),
        "noisy_er": noisy_ed / max(noisy_n, 1),
        "overall_er": all_ed / max(all_n, 1),
        "drift_vs_bf16": 0.0,
        "drift_edits": 0,
        "drift_total": all_n,
    }

    ENC_CORE = {"enc_qkv", "enc_o", "enc_ffn_gu", "enc_ffn_down", "enc_pw1", "enc_pw2"}
    DEC_CORE = {"dec_ffn", "dec_attn"}
    ALL_Q4_LM = ENC_CORE | DEC_CORE | {"lm_head"}
    ALL_Q4_NOLM = ENC_CORE | DEC_CORE

    configs = [
        {
            "name": "W4A16_G32_all_lmQ4",
            "rule": lambda role, _l: {"bits": 4, "group_size": 32} if role in ALL_Q4_LM else None,
        },
        {
            "name": "W4A8_G32_nosmooth_lmQ4",
            "rule": lambda role, _l: {"bits": 4, "group_size": 32, "act_i8": True} if role in ALL_Q4_LM else None,
        },
        {
            "name": "W4A8_G32_nosmooth_lmW8",
            "rule": lambda role, _l: (
                {"bits": 8, "act_i8": True} if role == "lm_head"
                else ({"bits": 4, "group_size": 32, "act_i8": True} if role in ALL_Q4_NOLM else None)
            ),
        },
        {
            "name": "W4A8_G32_nosmooth_lmF16",
            "rule": lambda role, _l: {"bits": 4, "group_size": 32, "act_i8": True} if role in ALL_Q4_NOLM else None,
        },
        {
            "name": "W4A8_G32_smooth050_lmF16",
            "smooth_swiglu": True,
            "smooth_alpha": 0.50,
            "rule": lambda role, _l: {"bits": 4, "group_size": 32, "act_i8": True} if role in ALL_Q4_NOLM else None,
        },
    ]

    results = [bf16_summary]
    print("\n" + "=" * 105, flush=True)
    print(f"{'Config':<26} | {'Size':>6} | {'zhCER':>6} | {'enWER':>6} | {'MixMER':>6} | {'Noisy':>6} | {'AllER':>6} | {'Drift':>13} | {'Time':>5}", flush=True)
    print("-" * 105, flush=True)
    print(
        f"{bf16_summary['name']:<26} | {bf16_summary['est_gb']:5.2f}G | "
        f"{bf16_summary['zh_cer']*100:5.2f}% | {bf16_summary['en_wer']*100:5.2f}% | "
        f"{bf16_summary['mixed_mer']*100:5.2f}% | {bf16_summary['noisy_er']*100:5.2f}% | "
        f"{bf16_summary['overall_er']*100:5.2f}% |  0.00% (0/{bf16_summary['drift_total']}) |   -  ",
        flush=True,
    )

    for cfg in configs:
        t1 = time.perf_counter()
        with apply_quant_config(model, orig_weights, cfg, down_amax) as est_gb:
            res = evaluate_transcription_only(model, processor, bf16_refs)
        dt = time.perf_counter() - t1
        entry = {"name": cfg["name"], "est_gb": round(est_gb, 3), "elapsed_s": round(dt, 1), **res}
        results.append(entry)
        print(
            f"{cfg['name']:<26} | {est_gb:5.2f}G | "
            f"{res['zh_cer']*100:5.2f}% | {res['en_wer']*100:5.2f}% | "
            f"{res['mixed_mer']*100:5.2f}% | {res['noisy_er']*100:5.2f}% | "
            f"{res['overall_er']*100:5.2f}% | "
            f"{res['drift_vs_bf16']*100:5.2f}% ({res['drift_edits']}/{res['drift_total']}) | {dt:4.1f}s",
            flush=True,
        )
        # Show any drifted clips for transparency
        drifted = [c for c in res["per_clip"] if c["drift_edits"] > 0]
        for c in drifted:
            print(f"    [drift] {c['id']} ({c['drift_edits']} edits):\n      BF16: {c['bf16_text']}\n      PRED: {c['pred_text']}", flush=True)

    out_path = ROOT / "results" / "w4a8_g32_verify.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\nSaved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
