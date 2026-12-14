#!/usr/bin/env python3
"""Milestone M3 Zero-PyTorch End-to-End Verification across all 11 clips + >35s multi-chunk audio.

Runs ONLY our compiled pure C11 + Vulkan 1.3 binary (`build/test_m3`) for all inference,
then scores its transcripts against the recorded PyTorch BF16 reference (`results/bf16_reference.json`).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from metrics import error_rate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path, help="Path to .ct2vk model")
    args = ap.parse_args()

    refs = json.loads((ROOT / "results" / "bf16_reference.json").read_text())

    # Synthesize a real 53.6s >35s multi-chunk clip (mixed_zh_en 24.3s + 0.5s silence + en_official_fleurs 29.3s)
    work = ROOT / "data" / "m3_e2e"
    work.mkdir(parents=True, exist_ok=True)
    w1, sr1 = sf.read(ROOT / "data/eval_clips/en_official_fleurs.wav", dtype="float32")
    w2, sr2 = sf.read(ROOT / "data/eval_clips/en_official_bcn.wav", dtype="float32")
    assert sr1 == 16000 and sr2 == 16000
    long_wav_path = work / "long_41s_en.wav"
    long_audio = np.concatenate([w1, np.zeros(8000, dtype=np.float32), w2])  # 29.3 + 0.5 + 11.0 = 40.8s (>35s!)
    sf.write(long_wav_path, long_audio, 16000, subtype="PCM_16")

    # Build batch args for build/test_m3 (all 11 reference clips + 40.8s multi-chunk clip)
    cli_args = [str(ROOT / "build" / "test_m3"), str(args.model)]
    for r in refs:
        lang = r["lang"] if r["lang"] else "auto"
        cli_args.append(f"{lang}:verbatim:{ROOT / r['path']}")
    cli_args.append(f"en:verbatim:{long_wav_path}")

    print(f"Running pure C11 + Vulkan 1.3 binary on {len(refs)} public clips + 1 long (40.8s) clip...", flush=True)
    proc = subprocess.run(cli_args, check=False, text=True, capture_output=True)
    if proc.stderr:
        print(proc.stderr, end="")
    if proc.returncode != 0:
        raise RuntimeError(f"test_m3 failed with rc={proc.returncode}")

    lines = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    assert len(lines) == len(refs) + 1

    zh_ed = zh_n = en_ed = en_n = mix_ed = mix_n = noisy_ed = noisy_n = 0
    all_ed = all_n = drift_ed = drift_n = 0

    print("\n" + "=" * 116)
    print(f"{'Clip ID':<18} | {'Dur':>5} | {'Enc':>7} | {'Dec':>7} | {'Total':>7} | {'RTF':>6} | {'Tok/s':>6} | {'Drift':>10} | {'Status'}")
    print("-" * 116)

    for r, got in zip(refs, lines[: len(refs)]):
        pred = got["text"]
        er, ed, nref = error_rate(r["ref_text"], pred, r["lang"])
        dr, ded, dn = error_rate(r["pred_text"], pred, r["lang"])

        all_ed += ed; all_n += nref
        drift_ed += ded; drift_n += dn
        if r["category"].startswith("zh_clean") or r["category"] == "zh_long":
            zh_ed += ed; zh_n += nref
        elif r["category"].startswith("en_clean"):
            en_ed += ed; en_n += nref
        elif r["category"] == "code_switch":
            mix_ed += ed; mix_n += nref
        if "noisy" in r["category"]:
            noisy_ed += ed; noisy_n += nref

        rtf = (got["audio_sec"] * 1000.0) / max(got["total_ms"], 1e-3)
        tps = (got["tokens"] * 1000.0) / max(got["decode_ms"], 1e-3)
        tag = "EXACT" if ded == 0 else f"DIFF({ded})"
        print(
            f"{r['id']:<18} | {got['audio_sec']:4.1f}s | {got['encode_ms']:5.1f}ms | "
            f"{got['decode_ms']:5.1f}ms | {got['total_ms']:5.1f}ms | {rtf:5.1f}x | "
            f"{tps:6.1f} | {ded:2d}/{dn:<3d}     | {tag}"
        )
        if ded > 0:
            print(f"    BF16  : {r['pred_text']}")
            print(f"    VULKAN: {pred}")

    print("-" * 116)
    drift_pct = 100.0 * drift_ed / max(drift_n, 1)
    print(
        f"Summary (11 clips, ZERO PyTorch): zhCER={100*zh_ed/max(zh_n,1):.2f}% | "
        f"enWER={100*en_ed/max(en_n,1):.2f}% | MixMER={100*mix_ed/max(mix_n,1):.2f}% | "
        f"Noisy={100*noisy_ed/max(noisy_n,1):.2f}% | AllER={100*all_ed/max(all_n,1):.2f}% | "
        f"Drift vs BF16={drift_pct:.2f}% ({drift_ed}/{drift_n})"
    )

    # Check long 40.8s multi-chunk clip!
    long_res = lines[-1]
    ref_map = {r["id"]: r["pred_text"] for r in refs}
    expected_long = ref_map["en_official_fleurs"] + " " + ref_map["en_official_bcn"]
    ldr, lded, ldn = error_rate(expected_long, long_res["text"], "en")
    print(
        f"\nLong >35s Chunker E2E (40.8s, chunks={long_res['chunks']}, "
        f"enc={long_res['encode_ms']:.1f}ms, dec={long_res['decode_ms']:.1f}ms, total={long_res['total_ms']:.1f}ms):"
    )
    print(f"  Drift vs stitched BF16: {100*ldr:.2f}% ({lded}/{ldn} words)")
    print(f"  VULKAN: {long_res['text']}")

    if long_res["chunks"] < 2:
        raise RuntimeError(f"Expected >= 2 chunks for 40.8s audio, got {long_res['chunks']}")
    if drift_pct > 1.0:
        raise RuntimeError(f"E2E drift vs BF16 too high: {drift_pct:.2f}%")

    print("\nALL MILESTONE M3 ZERO-PYTORCH E2E GATES PASSED!")


if __name__ == "__main__":
    main()
