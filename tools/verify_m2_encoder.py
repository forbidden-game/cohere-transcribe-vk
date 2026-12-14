#!/usr/bin/env python3
"""Milestone M2 Encoder parity, live Vulkan-Encoder->PyTorch-Decoder transcription check, & GPU timing."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2EncoderModelOutput

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from metrics import error_rate  # noqa: E402
from quant_sweep import MODEL_ID, apply_quant_config  # noqa: E402


def run_c(args: list[str]) -> None:
    cmd = [str(ROOT / "build" / "test_m2"), *args]
    res = subprocess.run(cmd, check=False, text=True, capture_output=True)
    if res.stdout:
        print(res.stdout, end="")
    if res.returncode != 0:
        if res.stderr:
            print(res.stderr, end="")
        raise RuntimeError(f"test_m2 failed (rc={res.returncode})")


def dump_encoder_stages(model, mel_t: torch.Tensor, mask_t: torch.Tensor, out_dir: Path, tag: str) -> dict[int, Path]:
    captured: dict[int, torch.Tensor] = {}
    hooks = []
    hooks.append(model.model.encoder.subsampler.register_forward_hook(
        lambda _m, _inp, out: captured.__setitem__(0, out.detach().float().cpu())
    ))
    for lidx in (0, 23, 47):
        hooks.append(model.model.encoder.layers[lidx].register_forward_hook(
            lambda _m, _inp, out, s=lidx + 1: captured.__setitem__(s, out.detach().float().cpu())
        ))

    with torch.inference_mode():
        enc_out = model.model.encoder(mel_t.to(model.dtype), attention_mask=mask_t)
        enc_T = int(enc_out.attention_mask[0].sum().item())
        captured[49] = enc_out.last_hidden_state.detach().float().cpu()
        bridged = model.model.multi_modal_projector(enc_out.last_hidden_state)
        captured[-1] = bridged.detach().float().cpu()

    for h in hooks:
        h.remove()

    paths: dict[int, Path] = {}
    for stage, tensor in captured.items():
        arr = np.ascontiguousarray(tensor[0, :enc_T].numpy(), dtype="<f4")
        p = out_dir / f"{tag}_stage{stage}.f32"
        p.write_bytes(arr.tobytes())
        paths[stage] = p
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path, help="Path to .ct2vk model (q4_g32)")
    args = ap.parse_args()

    work = ROOT / "data" / "m2_parity"
    work.mkdir(parents=True, exist_ok=True)

    print("=== 1. Vulkan 1.3 Device Discovery & Capabilities ===")
    run_c(["--info"])

    snap = Path(snapshot_download(MODEL_ID, local_files_only=True, ignore_patterns=["assets/*", "tests/*"]))
    proc = AutoProcessor.from_pretrained(snap, local_files_only=True)
    proc.feature_extractor.dither = 0.0
    model = AutoModelForSpeechSeq2Seq.from_pretrained(snap, dtype=torch.bfloat16, local_files_only=True).eval()
    refs = {r["id"]: r for r in json.loads((ROOT / "results" / "bf16_reference.json").read_text())}

    orig_weights = {}
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.Conv1d)):
            orig_weights[name + ".weight"] = mod.weight.data.clone()
            if getattr(mod, "bias", None) is not None:
                orig_weights[name + ".bias"] = mod.bias.data.clone()

    ENC_CORE = {"enc_qkv", "enc_o", "enc_ffn_gu", "enc_ffn_down", "enc_pw1", "enc_pw2"}
    w4a8_cfg = {
        "name": "W4A8_G32_nosmooth",
        "rule": lambda role, _l: {"bits": 4, "group_size": 32, "act_i8": True} if role in ENC_CORE else None,
    }

    print("\n=== 2. Layer-by-Layer Vulkan Q4_G32 vs PyTorch Exact W4A8_G32 Parity ===")
    for cid, min_s49, min_final in (("en_short_1", 0.995, 0.995), ("mixed_zh_en", 0.970, 0.960)):
        r = refs[cid]
        wav, sr = sf.read(ROOT / r["path"], dtype="float32")
        feats = proc.feature_extractor(wav, sampling_rate=sr, return_tensors="pt", return_attention_mask=True)
        mel_t, mask_t = feats["input_features"], feats["attention_mask"]
        tot, val = int(mel_t.shape[1]), int(mask_t[0].sum().item())
        mel_bin = work / f"{cid}.mel.f32"
        mel_bin.write_bytes(np.ascontiguousarray(mel_t[0].numpy(), dtype="<f4").tobytes())

        with apply_quant_config(model, orig_weights, w4a8_cfg, None):
            q4_paths = dump_encoder_stages(model, mel_t, mask_t, work, f"{cid}_w4a8")

        specs = [
            f"0:{q4_paths[0]}:0.9999",
            f"1:{q4_paths[1]}:0.999",
            f"24:{q4_paths[24]}:0.998",
            f"49:{q4_paths[49]}:{min_s49}",
            f"-1:{q4_paths[-1]}:{min_final}",
        ]
        print(f"  Clip: {cid} (mel={val}/{tot})")
        run_c(["--parity", str(args.model), str(mel_bin), str(tot), str(val), *specs])

    print("\n=== 3. Live End-to-End Proof: Real Vulkan GPU 48L Encoder -> PyTorch Decoder ===")
    total_drift_edits = 0
    total_units = 0
    for cid in ("en_short_1", "zh_short_1", "zh_med_1", "mixed_zh_en"):
        r = refs[cid]
        wav, sr = sf.read(ROOT / r["path"], dtype="float32")
        inputs = proc.apply_transcription_request(wav, language=r["lang"], sampling_rate=sr)
        mel_t, mask_t = inputs["input_features"], inputs["attention_mask"]
        tot, val = int(mel_t.shape[1]), int(mask_t[0].sum().item())
        mel_bin = work / f"{cid}_e2e.mel.f32"
        mel_bin.write_bytes(np.ascontiguousarray(mel_t[0].numpy(), dtype="<f4").tobytes())

        # Dump Stage 49 (encoder.final_norm output [enc_T, 1280]) from real Vulkan GPU
        vk_s49 = work / f"{cid}_vk_s49.f32"
        run_c(["--dump", str(args.model), str(mel_bin), str(tot), str(val), "49", str(vk_s49)])
        arr = np.fromfile(vk_s49, dtype=np.float32).reshape(1, -1, 1280)
        enc_T = arr.shape[1]

        with torch.inference_mode():
            enc_outputs = CohereAsrV2EncoderModelOutput(
                last_hidden_state=torch.from_numpy(arr).to(model.dtype),
                attention_mask=torch.ones((1, enc_T), dtype=torch.int),
            )
            out_ids = model.generate(
                encoder_outputs=enc_outputs,
                decoder_input_ids=inputs["decoder_input_ids"],
            )
            pred = proc.decode(out_ids, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0]

        dr, ded, dn = error_rate(r["pred_text"], pred, r["lang"])
        total_drift_edits += ded
        total_units += dn
        status = "[EXACT MATCH]" if ded == 0 else f"[DRIFT {ded}/{dn}]"
        print(f"  {cid:<12} | {status}")
        print(f"    BF16  : {r['pred_text']}")
        print(f"    VULKAN: {pred}")
        if ded != 0:
            raise RuntimeError(f"Live Vulkan Encoder transcription drifted on {cid}: {ded} edits!")

    print(f"[PASS] Live Vulkan 48L Encoder -> PyTorch Decoder: 0/{total_units} edits (0.00% drift across all 4 clips!)")

    print("\n=== 4. Real End-to-End 48-Layer Vulkan Encoder Benchmarks ===")
    run_c(["--bench", str(args.model)])
    print("\nALL MILESTONE M2 GATES PASSED!")


if __name__ == "__main__":
    main()
