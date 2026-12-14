#!/usr/bin/env python3
"""End-to-end Milestone M1 parity suite: compares C11 ct2vk_core against official PyTorch CohereAsrV2Processor."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from transformers import AutoProcessor

ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "CohereLabs/cohere-transcribe-2.0"


def run_c(args: list[str]) -> None:
    cmd = [str(ROOT / "build" / "test_m1"), *args]
    res = subprocess.run(cmd, check=False, text=True, capture_output=True)
    if res.stdout:
        print(res.stdout, end="")
    if res.returncode != 0:
        if res.stderr:
            print(res.stderr, end="")
        raise RuntimeError(f"test_m1 failed (rc={res.returncode}): {' '.join(cmd)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path, help="Path to converted .ct2vk model")
    args = ap.parse_args()

    work = ROOT / "data" / "m1_parity"
    work.mkdir(parents=True, exist_ok=True)

    print("=== 1. .ct2vk Model Load, SHA-256, Alignment & SWAR Contract ===")
    run_c(["--model", str(args.model)])

    snap = Path(snapshot_download(MODEL_ID, local_files_only=True, ignore_patterns=["assets/*", "tests/*"]))
    proc = AutoProcessor.from_pretrained(snap, local_files_only=True)
    fe = proc.feature_extractor

    print("\n=== 2. C11 WAV + Mel Spectrogram Parity vs Official PyTorch (dither=0.0) ===")
    orig_dither = fe.dither
    fe.dither = 0.0  # Exact deterministic comparison (isolates STFT/Mel/Norm math)
    wav_clips = [
        ROOT / "data" / "eval_clips" / "en_short_1.wav",
        ROOT / "data" / "eval_clips" / "zh_short_1.wav",
        ROOT / "data" / "eval_clips" / "mixed_zh_en.wav",
    ]
    for wp in wav_clips:
        wav, sr = sf.read(wp, dtype="float32")
        assert sr == 16000 and wav.ndim == 1
        feats = fe(wav, sampling_rate=sr, return_tensors="pt", return_attention_mask=True)
        ref_mel = feats["input_features"][0].cpu().numpy().astype("<f4")  # [total_frames, 128]
        valid_frames = int(feats["attention_mask"][0].sum().item())
        ref_bin = work / f"{wp.stem}.mel.f32"
        ref_bin.write_bytes(np.ascontiguousarray(ref_mel).tobytes())
        run_c(["--mel", str(args.model), str(wp), str(ref_bin), str(valid_frames)])
    fe.dither = orig_dither

    print("\n=== 3. C11 >35s Energy-Valley Chunker Parity vs Official PyTorch ===")
    rng = np.random.default_rng(2026)
    sr = 16000
    chunk_cases = [
        ("exact_35s", 35.0, []),
        ("48.2s_valley", 48.2, [(32.3, 32.8)]),
        ("102.3s_multi", 102.3, [(31.5, 32.1), (63.2, 63.9), (96.0, 96.5)]),
    ]
    for name, dur_s, valleys in chunk_cases:
        n = int(round(dur_s * sr))
        sig = (0.25 * rng.standard_normal(n)).astype(np.float32)
        for v0, v1 in valleys:
            sig[int(v0 * sr) : int(v1 * sr)] *= 0.01
        t_sig = torch.from_numpy(sig)
        pt_chunks = fe._split_audio_chunks_energy(t_sig)
        spans = []
        off = 0
        for ch in pt_chunks:
            L = ch.shape[0]
            spans.append(f"{off}:{off + L}")
            off += L
        assert off == n
        pcm_bin = work / f"{name}.pcm.f32"
        pcm_bin.write_bytes(np.ascontiguousarray(sig, dtype="<f4").tobytes())
        run_c(["--chunk", str(pcm_bin), ",".join(spans)])

    print("\n=== 4. C11 Prompt Table Parity (15 Languages x 2 Styles = 30 Cases) ===")
    langs = ["auto", "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]
    dummy_wav = np.zeros(1600, dtype=np.float32)
    for lang in langs:
        for mode in ("clean", "verbatim"):
            req = proc.apply_transcription_request(
                dummy_wav,
                language=None if lang == "auto" else lang,
                transcript_mode=mode,
                sampling_rate=16000,
            )
            ids = req["decoder_input_ids"][0].tolist()
            run_c(["--prompt", str(args.model), lang, mode, ",".join(str(x) for x in ids)])
    print("[PASS] All 30 language x style prompts matched official CohereAsrV2Processor bit-for-bit.")

    print("\n=== 5. C11 SentencePiece Detokenizer & Chunk-Join Parity ===")
    decode_texts = [
        "Hello world, this is Cohere Transcribe 2.0!",
        "我想查询我目前的账户余额，顺便测试一下 100% 中英文混读 GPU Vulkan。",
        "Café résumé naïve — 日本語テスト & 한국어 테스트!",
    ]
    for txt in decode_texts:
        # Round-trip through official tokenizer encode -> add prompt/eos specials -> compare official decode vs C11
        tok_ids = [13764, 7, 4, 5, 222, 50] + proc.tokenizer.encode(txt, add_special_tokens=False) + [3]
        pt_dec = proc.decode(tok_ids, skip_special_tokens=True)
        run_c(["--decode", str(args.model), ",".join(str(x) for x in tok_ids), pt_dec])
    print("[PASS] SentencePiece UTF-8 / CJK / mixed-script / special-token detokenization matched 100%.")

    # Multi-chunk joining parity (zh no-space, en space, auto CJK no-space, auto Latin space)
    run_c(["--join", "zh", "1", "第一段中文", "第二段中文", "第一段中文第二段中文"])
    run_c(["--join", "en", "0", "First sentence.", "Second sentence.", "First sentence. Second sentence."])
    run_c(["--join", "auto", "0", "自动检测中文第一段", "第二段。", "自动检测中文第一段第二段。"])
    run_c(["--join", "auto", "0", "Auto detect English part one.", "Part two.", "Auto detect English part one. Part two."])
    print("[PASS] Multi-chunk language-aware text stitching matched 100%.")

    print("\nALL MILESTONE M1 GATES PASSED!")


if __name__ == "__main__":
    main()
