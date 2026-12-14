#!/usr/bin/env python3
"""Prepare a fast, deterministic local audio regression suite (zh, en, zh-en mixed, noisy; 2s..30s)."""

import json
from pathlib import Path
import urllib.request
import numpy as np
import soundfile as sf
import librosa

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "eval_clips"
SR = 16000


def fetch_minds14_clips(cfg: str, lang_code: str, buckets: list[tuple[str, float, float]], length: int = 80):
    url = f"https://datasets-server.huggingface.co/rows?dataset=PolyAI/minds14&config={cfg}&split=train&offset=0&length={length}"
    with urllib.request.urlopen(url, timeout=20) as r:
        data = json.loads(r.read())
    picked = {}
    for item in data.get("rows", []):
        if len(picked) == len(buckets):
            break
        row = item["row"]
        txt = str(row.get("transcription", "")).strip()
        audio_info = row.get("audio", [])
        if not txt or not audio_info:
            continue
        src_url = audio_info[0]["src"]
        tmp = OUT_DIR / f"_tmp_{cfg}_{item['row_idx']}.wav"
        try:
            if not tmp.exists():
                urllib.request.urlretrieve(src_url, tmp)
            wav, _ = librosa.load(tmp, sr=SR, mono=True)
            wav = wav.astype(np.float32)
            dur = len(wav) / SR
        except Exception:
            continue
        for tag, lo, hi in buckets:
            if tag not in picked and lo <= dur <= hi and len(txt) >= 5:
                picked[tag] = {
                    "audio": wav, "text": txt, "dur": dur,
                    "lang": lang_code, "source": f"PolyAI/minds14/{cfg}#{item['row_idx']}",
                }
                break
        tmp.unlink(missing_ok=True)
    return picked


def add_colored_noise(clean: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(len(clean)).astype(np.float32)
    noise = np.zeros_like(white)
    for i in range(1, len(white)):
        noise[i] = 0.85 * noise[i - 1] + 0.15 * white[i]
    sig_rms = float(np.sqrt(np.mean(clean ** 2))) + 1e-8
    noi_rms = float(np.sqrt(np.mean(noise ** 2))) + 1e-8
    scaled = noise * (sig_rms / (noi_rms * (10.0 ** (snr_db / 20.0))))
    return np.clip(clean + scaled, -1.0, 1.0).astype(np.float32)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []

    # 1. Cohere official samples (en long ~17s + en disfluency ~9s)
    official_urls = [
        ("en_official_fleurs", "en",
         "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/fleurs_en_us_test_0346.wav",
         "Their thermal behavior is not as steady as large caves on Earth that often maintain a fairly constant temperature, but is consistent with these being deep holes in the ground, said Glenn Cushing of the United States Geological Survey Astrogeology Team and of Northern Arizona University located in Flagstaff, Arizona."),
        ("en_official_bcn", "en",
         "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/bcn_weather.mp3",
         "Yesterday it was, uh, 35 degrees in Barcelona, but today the temperature will go go down to minus, uh, 20 degrees."),
    ]
    en_loaded = {}
    for cid, lang, url, ref in official_urls:
        raw_path = OUT_DIR / f"{cid}_raw{Path(url).suffix}"
        if not raw_path.exists():
            urllib.request.urlretrieve(url, raw_path)
        wav, _ = librosa.load(raw_path, sr=SR, mono=True)
        wav = wav.astype(np.float32)
        out_wav = OUT_DIR / f"{cid}.wav"
        sf.write(out_wav, wav, SR)
        en_loaded[cid] = (wav, ref)
        manifest.append({
            "id": cid, "path": str(out_wav), "lang": lang, "category": "en_clean",
            "duration_s": round(len(wav) / SR, 2), "ref_text": ref, "source": url,
        })

    # 2. Real Mandarin (zh-CN) & English (en-US) clips from PolyAI/minds14 across short/medium durations
    zh_clips = fetch_minds14_clips("zh-CN", "zh", [
        ("zh_short_1", 2.0, 5.0),
        ("zh_short_2", 3.5, 6.0),
        ("zh_med_1", 6.5, 11.0),
        ("zh_med_2", 11.0, 18.0),
    ])
    en_clips = fetch_minds14_clips("en-US", "en", [
        ("en_short_1", 2.0, 5.5),
    ], length=40)

    for tag, info in list(zh_clips.items()) + list(en_clips.items()):
        out_wav = OUT_DIR / f"{tag}.wav"
        sf.write(out_wav, info["audio"], SR)
        manifest.append({
            "id": tag, "path": str(out_wav), "lang": info["lang"],
            "category": f"{info['lang']}_clean",
            "duration_s": round(info["dur"], 2), "ref_text": info["text"], "source": info["source"],
        })

    # 3. Synthesize realistic composite stress cases: long Mandarin (~24-30s), zh-en code-switch, and 10dB noisy
    silence = np.zeros(int(0.35 * SR), dtype=np.float32)
    zh_list = list(zh_clips.values())
    assert len(zh_list) >= 3, f"Expected >=3 Mandarin clips, got {len(zh_list)}"

    # Long Mandarin (~20-30s, under 34s single chunk)
    parts_w, parts_t = [], []
    total_dur = 0.0
    for it in zh_list:
        if total_dur + it["dur"] + 0.4 <= 32.0:
            if parts_w:
                parts_w.append(silence)
                total_dur += 0.35
            parts_w.append(it["audio"])
            parts_t.append(it["text"])
            total_dur += it["dur"]
    long_zh = np.concatenate(parts_w)
    p = OUT_DIR / "zh_long_concat.wav"
    sf.write(p, long_zh, SR)
    manifest.append({
        "id": "zh_long_concat", "path": str(p), "lang": "zh", "category": "zh_long",
        "duration_s": round(len(long_zh) / SR, 2), "ref_text": "".join(parts_t), "source": "concat_zh",
    })

    # zh-en code-switch clip (auto language=None)
    en_bcn_w, en_bcn_t = en_loaded["en_official_bcn"]
    mix_wav = np.concatenate([zh_list[0]["audio"], silence, en_bcn_w, silence, zh_list[1]["audio"]])
    p = OUT_DIR / "mixed_zh_en.wav"
    sf.write(p, mix_wav, SR)
    manifest.append({
        "id": "mixed_zh_en", "path": str(p), "lang": None, "category": "code_switch",
        "duration_s": round(len(mix_wav) / SR, 2),
        "ref_text": f"{zh_list[0]['text']} {en_bcn_t} {zh_list[1]['text']}", "source": "splice_zh_en",
    })

    # 10 dB Noisy Mandarin + 10 dB Noisy English
    zh_noisy = add_colored_noise(zh_list[2]["audio"], snr_db=10.0, seed=2026)
    p = OUT_DIR / "zh_noisy_10db.wav"
    sf.write(p, zh_noisy, SR)
    manifest.append({
        "id": "zh_noisy_10db", "path": str(p), "lang": "zh", "category": "zh_noisy",
        "duration_s": round(len(zh_noisy) / SR, 2), "ref_text": zh_list[2]["text"], "source": "noisy_10db_zh",
    })

    en_f_w, en_f_t = en_loaded["en_official_fleurs"]
    en_noisy = add_colored_noise(en_f_w, snr_db=10.0, seed=2027)
    p = OUT_DIR / "en_noisy_10db.wav"
    sf.write(p, en_noisy, SR)
    manifest.append({
        "id": "en_noisy_10db", "path": str(p), "lang": "en", "category": "en_noisy",
        "duration_s": round(len(en_noisy) / SR, 2), "ref_text": en_f_t, "source": "noisy_10db_en",
    })

    manifest_path = OUT_DIR / "eval_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Prepared {len(manifest)} eval clips -> {manifest_path}")
    for m in manifest:
        print(f"  {m['id']:20s} | lang={str(m['lang']):4s} | {m['duration_s']:5.2f}s | {m['category']:12s} | {m['ref_text'][:48]}")


if __name__ == "__main__":
    main()
