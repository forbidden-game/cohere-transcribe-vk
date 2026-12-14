#!/usr/bin/env python3
"""Run official BF16 CohereLabs/cohere-transcribe-2.0 reference baseline (text + 10ms alignment + L8/L24)."""

import json
from pathlib import Path
import time
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from metrics import error_rate

MODEL_ID = "CohereLabs/cohere-transcribe-2.0"
ROOT = Path(__file__).resolve().parent.parent


def run_single_clip(model, processor, wav_path: str, lang: str | None, ref_text: str):
    wav, sr = sf.read(wav_path, dtype="float32")
    assert sr == 16000, f"Expected 16kHz, got {sr}"

    t0 = time.perf_counter()
    inputs = processor.apply_transcription_request(wav, language=lang, sampling_rate=sr)
    inputs = inputs.to(model.device, dtype=model.dtype)

    with torch.inference_mode():
        # Run generate with 10ms alignment_logits in a single pass
        out = model.generate(**inputs, return_alignment_logits=True)
        # Also run encoder once for L8/L24 fingerprint (reference for Phase 1 Vulkan validation)
        enc_out = model.model.encoder(
            inputs["input_features"],
            attention_mask=inputs["attention_mask"],
            output_hidden_states=True,
        )
        forced_logits = model.get_alignment_logits(enc_out, inputs["input_features"], inputs["attention_mask"])

    elapsed = time.perf_counter() - t0
    pred_text = processor.decode(
        out.sequences, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"]
    )[0]

    # Free-decode 10ms timestamps
    free_ts = processor.align_word_timestamps(
        [pred_text],
        out.alignment_logits,
        inputs["attention_mask"],
        language=lang,
        audio_chunk_index=inputs["audio_chunk_index"],
    )[0]

    # Fixed-text forced alignment (using ref_text)
    fixed_ts = processor.align_word_timestamps(
        ref_text,
        forced_logits,
        inputs["attention_mask"],
        language=lang,
        audio_chunk_index=inputs["audio_chunk_index"],
    )

    er, ed, nref = error_rate(ref_text, pred_text, lang)
    hs = enc_out.hidden_states  # tuple of hidden states
    l8_norm = float(hs[8].float().norm().item()) if len(hs) > 8 else 0.0
    l24_norm = float(hs[24].float().norm().item()) if len(hs) > 24 else 0.0
    l48_norm = float(enc_out.last_hidden_state.float().norm().item())

    return {
        "pred_text": pred_text,
        "err_rate": er,
        "edits": ed,
        "ref_len": nref,
        "cpu_bf16_sec": round(elapsed, 3),
        "enc_frames": int(enc_out.last_hidden_state.shape[1]),
        "l8_norm": l8_norm,
        "l24_norm": l24_norm,
        "l48_norm": l48_norm,
        "free_chunks": free_ts.get("chunks", []),
        "free_unaligned": free_ts.get("unaligned_words", []),
        "fixed_chunks": fixed_ts.get("chunks", []),
        "fixed_unaligned": fixed_ts.get("unaligned_words", []),
    }


def main() -> None:
    eval_manifest_path = ROOT / "data" / "eval_clips" / "eval_manifest.json"
    clips = json.loads(eval_manifest_path.read_text())

    snap = snapshot_download(MODEL_ID, local_files_only=True, ignore_patterns=["assets/*", "tests/*"])
    print(f"Loading official BF16 model from {snap} ...")
    t_load = time.perf_counter()
    processor = AutoProcessor.from_pretrained(snap, local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        snap, dtype=torch.bfloat16, local_files_only=True
    ).eval()
    print(f"Loaded in {time.perf_counter() - t_load:.2f}s (device={model.device}, dtype={model.dtype})\n")

    results = []
    for c in clips:
        res = run_single_clip(model, processor, c["path"], c["lang"], c["ref_text"])
        rec = {**c, **res}
        results.append(rec)
        print(
            f"  {c['id']:20s} | {c['duration_s']:5.2f}s (M={res['enc_frames']:3d}) | "
            f"CPU={res['cpu_bf16_sec']:5.2f}s | ER={100*res['err_rate']:5.2f}% | "
            f"fixed_chunks={len(res['fixed_chunks']):2d} (unaligned={len(res['fixed_unaligned'])})"
        )
        print(f"    REF : {c['ref_text'][:90]}")
        print(f"    PRED: {res['pred_text'][:90]}")
        if res["fixed_chunks"]:
            print(f"    TS0 : {res['fixed_chunks'][:3]}")

    out_path = ROOT / "results" / "bf16_reference.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\nSaved BF16 reference baseline to {out_path}")


if __name__ == "__main__":
    main()
