#!/usr/bin/env python3
"""Offline fake-quantization & 10ms alignment accuracy sweep for CohereLabs/cohere-transcribe-2.0."""

from contextlib import contextmanager
import json
from pathlib import Path
import time
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from metrics import compare_alignments, error_rate

MODEL_ID = "CohereLabs/cohere-transcribe-2.0"
ROOT = Path(__file__).resolve().parent.parent


def quant_per_channel_sym(w: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Symmetric per-output-channel quantization matching Vulkan W8A16/W8A8."""
    orig_shape = w.shape
    w2 = w.float().reshape(orig_shape[0], -1)
    qmax = (1 << (bits - 1)) - 1
    amax = w2.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = amax / qmax
    q = torch.round(w2 / scale).clamp(-qmax, qmax)
    return (q * scale).reshape(orig_shape).to(w.dtype)


def quant_group_sym(w: torch.Tensor, bits: int, group_size: int, mse_clip: bool = False) -> torch.Tensor:
    """Symmetric group-wise quantization along K with FP16 scale matching Vulkan W4/W5/W6 Gxx."""
    orig_shape = w.shape
    w2 = w.float().reshape(orig_shape[0], -1)
    n, k = w2.shape
    if k % group_size != 0:
        return quant_per_channel_sym(w, bits=8)
    wg = w2.reshape(n, k // group_size, group_size)
    qmax = (1 << (bits - 1)) - 1
    amax = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)

    if not mse_clip:
        scale = (amax / qmax).to(torch.float16).float().clamp(min=1e-7)
        q = torch.round(wg / scale).clamp(-qmax, qmax)
        out = q * scale
    else:
        best_err = torch.full((n, k // group_size, 1), float("inf"), dtype=torch.float32)
        best_out = torch.zeros_like(wg)
        for alpha in (1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70):
            sc = ((amax * alpha) / qmax).to(torch.float16).float().clamp(min=1e-7)
            cand = torch.round(wg / sc).clamp(-qmax, qmax) * sc
            err = (wg - cand).pow(2).mean(dim=-1, keepdim=True)
            mask = err < best_err
            best_err = torch.where(mask, err, best_err)
            best_out = torch.where(mask, cand, best_out)
        out = best_out
    return out.reshape(orig_shape).to(w.dtype)


def dynamic_act_quant_i8(x: torch.Tensor) -> torch.Tensor:
    """Per-token symmetric dynamic INT8 activation quantization matching quant_act_i8.comp."""
    xf = x.float()
    # Linear: [..., K]; Conv1d pointwise: [B, C, T] -> quantize along C for each (B, T)
    if xf.ndim == 3 and xf.shape[1] in (1280, 2560, 3840) and xf.shape[2] != 1280 and xf.shape[2] != 3840:
        amax = xf.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    else:
        amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    sc = amax / 127.0
    q = torch.round(xf / sc).clamp(-127.0, 127.0)
    return (q * sc).to(x.dtype)


def classify_module_name(mod_name: str) -> tuple[str, int | None]:
    """Return (role, encoder_layer_idx_or_None) matching transformers CohereAsrV2 module paths."""
    if mod_name.startswith("model.encoder.layers."):
        parts = mod_name.split(".")
        lidx = int(parts[3])
        sub = ".".join(parts[4:])
        if sub in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
            return "enc_qkv", lidx
        if sub == "self_attn.o_proj":
            return "enc_o", lidx
        if sub in ("feed_forward1.gate_proj", "feed_forward1.up_proj", "feed_forward2.gate_proj", "feed_forward2.up_proj"):
            return "enc_ffn_gu", lidx
        if sub in ("feed_forward1.down_proj", "feed_forward2.down_proj"):
            return "enc_ffn_down", lidx
        if sub == "conv.pointwise_conv1":
            return "enc_pw1", lidx
        if sub == "conv.pointwise_conv2":
            return "enc_pw2", lidx
        return "sensitive", lidx
    if mod_name.startswith("model.decoder.layers."):
        parts = mod_name.split(".")
        sub = ".".join(parts[4:])
        if sub in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            return "dec_ffn", None
        if sub in (
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "encoder_attn.q_proj", "encoder_attn.k_proj", "encoder_attn.v_proj", "encoder_attn.o_proj",
        ):
            return "dec_attn", None
        return "sensitive", None
    if mod_name == "proj_out":
        return "lm_head", None
    return "sensitive", None


def collect_swiglu_down_amax(model, processor, calib_clips: list[dict]) -> dict[str, torch.Tensor]:
    """Collect per-channel input activation max for all Encoder feed_forward{1,2}.down_proj layers."""
    amax_map: dict[str, torch.Tensor] = {}
    hooks = []

    for name, mod in model.named_modules():
        role, _ = classify_module_name(name)
        if role == "enc_ffn_down" and isinstance(mod, nn.Linear):
            def make_hook(k):
                def _hook(_m, inp):
                    x = inp[0].detach().float()
                    ch_max = x.abs().reshape(-1, x.shape[-1]).amax(dim=0)
                    if k not in amax_map:
                        amax_map[k] = ch_max
                    else:
                        amax_map[k] = torch.maximum(amax_map[k], ch_max)
                return _hook
            hooks.append(mod.register_forward_pre_hook(make_hook(name)))

    with torch.inference_mode():
        for c in calib_clips:
            wav, sr = sf.read(c["path"], dtype="float32")
            inputs = processor.apply_transcription_request(wav, language=c["lang"], sampling_rate=sr)
            inputs = inputs.to(model.device, dtype=model.dtype)
            model.model.encoder(inputs["input_features"], attention_mask=inputs["attention_mask"])

    for h in hooks:
        h.remove()
    return amax_map


@contextmanager
def apply_quant_config(model, orig_weights: dict[str, torch.Tensor], cfg: dict, down_amax: dict[str, torch.Tensor] | None = None):
    """Temporarily replace module weights & optional dynamic activation hooks, then restore cleanly."""
    modified = []
    hooks = []
    mod_dict = dict(model.named_modules())

    # Optional exact offline SwiGLU up_proj -> down_proj SmoothQuant absorption
    smoothed_pairs = []
    if cfg.get("smooth_swiglu") and down_amax:
        alpha = cfg.get("smooth_alpha", 0.75)
        for down_name, act_max in down_amax.items():
            up_name = down_name.replace(".down_proj", ".up_proj")
            down_mod = mod_dict[down_name]
            up_mod = mod_dict[up_name]
            w_down_orig = orig_weights[down_name + ".weight"]
            w_up_orig = orig_weights[up_name + ".weight"]
            b_up_orig = orig_weights.get(up_name + ".bias")

            w_col_max = w_down_orig.float().abs().amax(dim=0).clamp(min=1e-5)
            s = (act_max.clamp(min=1e-5).pow(alpha) / w_col_max.pow(1.0 - alpha)).clamp(min=1e-3, max=1e3)
            # Mathematically exact across elementwise SwiGLU multiply: up / s, down * s
            up_mod.weight.data.copy_((w_up_orig.float() / s[:, None]).to(w_up_orig.dtype))
            if b_up_orig is not None:
                up_mod.bias.data.copy_((b_up_orig.float() / s).to(b_up_orig.dtype))
            down_mod.weight.data.copy_((w_down_orig.float() * s[None, :]).to(w_down_orig.dtype))
            smoothed_pairs.append((up_name, down_name))

    total_quant_bytes = 0
    total_bf16_bytes = 0

    for name, mod in mod_dict.items():
        if not isinstance(mod, (nn.Linear, nn.Conv1d)):
            continue
        w_key = name + ".weight"
        if w_key not in orig_weights:
            continue
        role, lidx = classify_module_name(name)
        rule = cfg["rule"](role, lidx)
        n_params = orig_weights[w_key].numel()

        if rule is None or rule["bits"] == 16:
            total_bf16_bytes += n_params * 2
            continue

        # Quantize from current weight (preserves SmoothQuant absorption if applied!)
        src_w = mod.weight.data if cfg.get("smooth_swiglu") else orig_weights[w_key]
        bits = rule["bits"]
        gs = rule.get("group_size", 0)
        if bits == 8 and gs == 0:
            qw = quant_per_channel_sym(src_w, bits=8)
            total_quant_bytes += n_params * 1 + src_w.shape[0] * 4
        else:
            qw = quant_group_sym(src_w, bits=bits, group_size=gs, mse_clip=rule.get("mse_clip", False))
            bpw = bits + (16.0 / gs)
            total_quant_bytes += int(n_params * bpw / 8.0)

        mod.weight.data.copy_(qw)
        modified.append(name)

        if rule.get("act_i8", False):
            def _act_hook(_m, inp):
                return (dynamic_act_quant_i8(inp[0]),) + inp[1:]
            hooks.append(mod.register_forward_pre_hook(_act_hook))

    # Add remaining non-quantized params (norms, embeddings, conv2d, aux_ctc)
    other_bytes = sum(t.numel() * 2 for k, t in orig_weights.items()) - sum(
        orig_weights[n + ".weight"].numel() * 2 for n, m in mod_dict.items()
        if isinstance(m, (nn.Linear, nn.Conv1d)) and (n + ".weight") in orig_weights
    )
    est_model_gb = (total_quant_bytes + total_bf16_bytes + other_bytes) / 1e9

    try:
        yield est_model_gb
    finally:
        for h in hooks:
            h.remove()
        restored = set(modified)
        for u, d in smoothed_pairs:
            restored.add(u)
            restored.add(d)
        for name in restored:
            mod = mod_dict[name]
            mod.weight.data.copy_(orig_weights[name + ".weight"])
            if (name + ".bias") in orig_weights and getattr(mod, "bias", None) is not None:
                mod.bias.data.copy_(orig_weights[name + ".bias"])


def evaluate_model(model, processor, bf16_refs: list[dict]) -> dict:
    zh_ed = zh_n = en_ed = en_n = mix_ed = mix_n = noisy_ed = noisy_n = 0
    all_ed = all_n = drift_ed = drift_n = 0
    s_maes, e_maes, p95s, f1_10s, f1_20s, f1_50s = [], [], [], [], [], []
    align_fails = 0
    per_clip = []

    with torch.inference_mode():
        for ref in bf16_refs:
            wav, sr = sf.read(ref["path"], dtype="float32")
            inputs = processor.apply_transcription_request(wav, language=ref["lang"], sampling_rate=sr)
            inputs = inputs.to(model.device, dtype=model.dtype)

            # Single generate with 10ms alignment_logits (avoids running encoder twice!)
            out = model.generate(**inputs, return_alignment_logits=True)
            pred_text = processor.decode(
                out.sequences, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"]
            )[0]

            # Fixed-text forced alignment using BF16 reference text (isolates Encoder+CTC+Boundary drift!)
            fixed_ts = processor.align_word_timestamps(
                ref["ref_text"],
                out.alignment_logits,
                inputs["attention_mask"],
                language=ref["lang"],
                audio_chunk_index=inputs["audio_chunk_index"],
            )
            al = compare_alignments(ref["fixed_chunks"], fixed_ts.get("chunks", []))
            er, ed, nref = error_rate(ref["ref_text"], pred_text, ref["lang"])
            dr, ded, dn = error_rate(ref["pred_text"], pred_text, ref["lang"])

            all_ed += ed
            all_n += nref
            drift_ed += ded
            drift_n += dn
            if ref["category"].startswith("zh_clean") or ref["category"] == "zh_long":
                zh_ed += ed; zh_n += nref
            elif ref["category"].startswith("en_clean"):
                en_ed += ed; en_n += nref
            elif ref["category"] == "code_switch":
                mix_ed += ed; mix_n += nref
            if "noisy" in ref["category"]:
                noisy_ed += ed; noisy_n += nref

            s_maes.append(al["start_mae_ms"])
            e_maes.append(al["end_mae_ms"])
            p95s.append(al["p95_ms"])
            f1_10s.append(al["f1_10ms"])
            f1_20s.append(al["f1_20ms"])
            f1_50s.append(al["f1_50ms"])
            if al["failed"]:
                align_fails += 1

            per_clip.append({
                "id": ref["id"], "pred_text": pred_text,
                "err_rate": er, "drift_vs_bf16": dr, "align": al,
            })

    return {
        "zh_cer": zh_ed / max(zh_n, 1),
        "en_wer": en_ed / max(en_n, 1),
        "mixed_mer": mix_ed / max(mix_n, 1),
        "noisy_er": noisy_ed / max(noisy_n, 1),
        "overall_er": all_ed / max(all_n, 1),
        "drift_vs_bf16": drift_ed / max(drift_n, 1),
        "start_mae_ms": float(np.mean(s_maes)),
        "end_mae_ms": float(np.mean(e_maes)),
        "p95_ms": float(np.mean(p95s)),
        "f1_10ms": float(np.mean(f1_10s)),
        "f1_20ms": float(np.mean(f1_20s)),
        "f1_50ms": float(np.mean(f1_50s)),
        "align_fails": align_fails,
        "per_clip": per_clip,
    }


def build_configs():
    ENC_CORE = {"enc_qkv", "enc_o", "enc_ffn_gu", "enc_ffn_down", "enc_pw1", "enc_pw2"}
    DEC_CORE = {"dec_ffn", "dec_attn"}

    return [
        {
            "name": "W8A16_all_core",
            "rule": lambda role, _l: {"bits": 8} if role in (ENC_CORE | DEC_CORE) else None,
        },
        {
            "name": "W8A8_naive_enc",
            "rule": lambda role, _l: (
                {"bits": 8, "act_i8": True} if role in (ENC_CORE - {"enc_pw2"})
                else ({"bits": 8} if role in ({"enc_pw2"} | DEC_CORE) else None)
            ),
        },
        {
            "name": "W8A8_protect_down",
            "rule": lambda role, _l: (
                {"bits": 8, "act_i8": True} if role in {"enc_qkv", "enc_o", "enc_ffn_gu", "enc_pw1"}
                else ({"bits": 8} if role in ({"enc_ffn_down", "enc_pw2"} | DEC_CORE) else None)
            ),
        },
        {
            "name": "W8A8_smooth_swiglu",
            "smooth_swiglu": True,
            "smooth_alpha": 0.75,
            "rule": lambda role, _l: (
                {"bits": 8, "act_i8": True} if role in (ENC_CORE - {"enc_pw2"})
                else ({"bits": 8} if role in ({"enc_pw2"} | DEC_CORE) else None)
            ),
        },
        {
            "name": "W6_G64_all_core",
            "rule": lambda role, _l: {"bits": 6, "group_size": 64} if role in (ENC_CORE | DEC_CORE) else None,
        },
        {
            "name": "W5_G64_all_core",
            "rule": lambda role, _l: {"bits": 5, "group_size": 64} if role in (ENC_CORE | DEC_CORE) else None,
        },
        {
            "name": "W4_G64_dec_only",
            "rule": lambda role, _l: {"bits": 4, "group_size": 64} if role in DEC_CORE else None,
        },
        {
            "name": "W4_G64_all_RTN",
            "rule": lambda role, _l: {"bits": 4, "group_size": 64} if role in (ENC_CORE | DEC_CORE) else None,
        },
        {
            "name": "W4_G32_all_RTN",
            "rule": lambda role, _l: {"bits": 4, "group_size": 32} if role in (ENC_CORE | DEC_CORE) else None,
        },
        {
            "name": "W4_G64_all_MSEclip",
            "rule": lambda role, _l: {"bits": 4, "group_size": 64, "mse_clip": True} if role in (ENC_CORE | DEC_CORE) else None,
        },
        {
            "name": "W4_G64_FFN_W8_Attn",
            "rule": lambda role, _l: (
                {"bits": 4, "group_size": 64, "mse_clip": True} if role in {"enc_ffn_gu", "enc_ffn_down", "dec_ffn"}
                else ({"bits": 8} if role in {"enc_qkv", "enc_o", "enc_pw1", "enc_pw2", "dec_attn"} else None)
            ),
        },
        {
            "name": "MixB_L0_23_W8_L24_47_W4FFN_DecW4",
            "rule": lambda role, lidx: (
                {"bits": 4, "group_size": 64, "mse_clip": True}
                if (role == "dec_ffn" or (role in {"enc_ffn_gu", "enc_ffn_down"} and lidx is not None and lidx >= 24))
                else ({"bits": 8} if role in (ENC_CORE | DEC_CORE) else None)
            ),
        },
    ]


def main() -> None:
    bf16_ref_path = ROOT / "results" / "bf16_reference.json"
    all_refs = json.loads(bf16_ref_path.read_text())
    # Balanced 7-clip core subset covering every category (zh short/med/noisy, en short/med/long-50w, zh-en mixed)
    CORE_IDS = {
        "en_short_1", "en_official_bcn", "en_official_fleurs",
        "zh_short_1", "zh_med_1", "zh_noisy_10db", "mixed_zh_en",
    }
    bf16_refs = [r for r in all_refs if r["id"] in CORE_IDS]

    snap = snapshot_download(MODEL_ID, local_files_only=True, ignore_patterns=["assets/*", "tests/*"])
    processor = AutoProcessor.from_pretrained(snap, local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        snap, dtype=torch.bfloat16, local_files_only=True
    ).eval()

    # Verify exact module coverage (fail loudly if anything mismatched!)
    from collections import Counter
    role_counts = Counter()
    orig_weights = {}
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.Conv1d)):
            r, _ = classify_module_name(name)
            role_counts[r] += 1
            orig_weights[name + ".weight"] = mod.weight.data.clone()
            if getattr(mod, "bias", None) is not None:
                orig_weights[name + ".bias"] = mod.bias.data.clone()
    assert role_counts["enc_qkv"] == 144 and role_counts["enc_o"] == 48, f"Bad enc attn counts: {role_counts}"
    assert role_counts["enc_ffn_gu"] == 192 and role_counts["enc_ffn_down"] == 96, f"Bad enc ffn counts: {role_counts}"
    assert role_counts["dec_ffn"] == 24 and role_counts["dec_attn"] == 64, f"Bad dec counts: {role_counts}"
    print(f"Verified module mapping: {dict(role_counts)}", flush=True)

    def summarize_bf16(refs):
        zh_ed = zh_n = en_ed = en_n = mix_ed = mix_n = noisy_ed = noisy_n = all_ed = all_n = 0
        for r in refs:
            all_ed += r["edits"]; all_n += r["ref_len"]
            if r["category"].startswith("zh_clean") or r["category"] == "zh_long":
                zh_ed += r["edits"]; zh_n += r["ref_len"]
            elif r["category"].startswith("en_clean"):
                en_ed += r["edits"]; en_n += r["ref_len"]
            elif r["category"] == "code_switch":
                mix_ed += r["edits"]; mix_n += r["ref_len"]
            if "noisy" in r["category"]:
                noisy_ed += r["edits"]; noisy_n += r["ref_len"]
        return {
            "zh_cer": zh_ed / max(zh_n, 1), "en_wer": en_ed / max(en_n, 1),
            "mixed_mer": mix_ed / max(mix_n, 1), "noisy_er": noisy_ed / max(noisy_n, 1),
            "overall_er": all_ed / max(all_n, 1), "drift_vs_bf16": 0.0,
        }

    b0 = summarize_bf16(bf16_refs)
    print("\nCollecting calibration activation stats for SwiGLU down_proj SmoothQuant...", flush=True)
    down_amax = collect_swiglu_down_amax(model, processor, bf16_refs[:4])

    print(
        f"\n{'Config':33s} | {'Size':>5s} | {'zhCER':>6s} | {'enWER':>6s} | {'MixMER':>6s} | "
        f"{'Noisy':>6s} | {'Drift':>6s} | {'sMAE':>5s} | {'P95':>5s} | {'F1@10':>5s} | {'F1@20':>5s}",
        flush=True,
    )
    print("-" * 124, flush=True)
    print(
        f"{'BF16_reference':33s} | {'4.30G':>5s} | {100*b0['zh_cer']:5.2f}% | {100*b0['en_wer']:5.2f}% | "
        f"{100*b0['mixed_mer']:5.2f}% | {100*b0['noisy_er']:5.2f}% | {'0.00%':>6s} | "
        f"{'0.0':>5s} | {'0.0':>5s} | {'100.0':>5s} | {'100.0':>5s}",
        flush=True,
    )

    sweep_results = [{"name": "BF16_reference", "est_gb": 4.295, **b0, "start_mae_ms": 0.0, "end_mae_ms": 0.0, "p95_ms": 0.0, "f1_10ms": 1.0, "f1_20ms": 1.0, "f1_50ms": 1.0, "align_fails": 0}]

    for cfg in build_configs():
        t0 = time.perf_counter()
        with apply_quant_config(model, orig_weights, cfg, down_amax=down_amax) as est_gb:
            m = evaluate_model(model, processor, bf16_refs)
        dt = time.perf_counter() - t0
        print(
            f"{cfg['name']:33s} | {est_gb:4.2f}G | {100*m['zh_cer']:5.2f}% | {100*m['en_wer']:5.2f}% | "
            f"{100*m['mixed_mer']:5.2f}% | {100*m['noisy_er']:5.2f}% | {100*m['drift_vs_bf16']:5.2f}% | "
            f"{m['start_mae_ms']:5.1f} | {m['p95_ms']:5.1f} | {100*m['f1_10ms']:5.1f} | {100*m['f1_20ms']:5.1f}  ({dt:.0f}s)",
            flush=True,
        )
        sweep_results.append({"name": cfg["name"], "est_gb": round(est_gb, 3), "eval_sec": round(dt, 1), **m})
        (ROOT / "results" / "quant_sweep.json").write_text(json.dumps(sweep_results, ensure_ascii=False, indent=2))

    print(f"\nSaved complete quantization sweep to {ROOT / 'results' / 'quant_sweep.json'}", flush=True)


if __name__ == "__main__":
    main()
