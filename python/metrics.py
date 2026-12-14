"""Shared ASR text (CER/WER/MER) and 10ms word-timestamp alignment metrics."""

import re
import unicodedata
import numpy as np


def _normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower().strip()
    # Remove punctuation (ASCII & CJK)
    text = re.sub(r"[^\w\s\u4e00-\u9fff]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_mixed(text: str, mode: str = "auto") -> list[str]:
    """Tokenize into CJK characters + space-delimited Latin words (MER/CER/WER)."""
    norm = _normalize_text(text)
    if not norm:
        return []
    if mode == "en":
        return norm.split()
    if mode == "zh":
        # Characters (ignoring spaces) for Mandarin CER
        return [c for c in norm if not c.isspace()]
    # Mixed MER: each CJK char is a token, each Latin/numeric run is a token
    tokens = []
    buf = []
    for ch in norm:
        if "\u4e00" <= ch <= "\u9fff":
            if buf:
                tokens.append("".join(buf))
                buf = []
            tokens.append(ch)
        elif ch.isspace():
            if buf:
                tokens.append("".join(buf))
                buf = []
        else:
            buf.append(ch)
    if buf:
        tokens.append("".join(buf))
    return tokens


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    m, n = len(ref), len(hyp)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        ri = ref[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if ri == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def error_rate(ref_text: str, hyp_text: str, lang: str | None) -> tuple[float, int, int]:
    mode = "zh" if lang == "zh" else ("en" if lang == "en" else "mixed")
    r = tokenize_mixed(ref_text, mode)
    h = tokenize_mixed(hyp_text, mode)
    if not r:
        return (0.0 if not h else 1.0), len(h), 0
    ed = edit_distance(r, h)
    return ed / len(r), ed, len(r)


def compare_alignments(ref_chunks: list[dict], hyp_chunks: list[dict]) -> dict:
    """Compare word/token timestamps against reference BF16 chunks (for fixed-text forced alignment)."""
    n_ref = len(ref_chunks)
    n_hyp = len(hyp_chunks)
    if n_ref == 0:
        return {
            "n_ref": 0, "n_hyp": n_hyp, "matched": 0,
            "start_mae_ms": 0.0, "end_mae_ms": 0.0, "p95_ms": 0.0,
            "f1_10ms": 1.0, "f1_20ms": 1.0, "f1_50ms": 1.0, "failed": False,
        }
    if n_hyp == 0:
        return {
            "n_ref": n_ref, "n_hyp": 0, "matched": 0,
            "start_mae_ms": 999.0, "end_mae_ms": 999.0, "p95_ms": 999.0,
            "f1_10ms": 0.0, "f1_20ms": 0.0, "f1_50ms": 0.0, "failed": True,
        }

    # Align chunks by index when same length, or greedily by matching text
    pairs = []
    if n_ref == n_hyp:
        pairs = list(zip(ref_chunks, hyp_chunks))
    else:
        j = 0
        for rc in ref_chunks:
            rt = rc["text"].strip()
            found = None
            for k in range(j, min(n_hyp, j + 5)):
                if hyp_chunks[k]["text"].strip() == rt:
                    found = k
                    break
            if found is not None:
                pairs.append((rc, hyp_chunks[found]))
                j = found + 1

    if not pairs:
        return {
            "n_ref": n_ref, "n_hyp": n_hyp, "matched": 0,
            "start_mae_ms": 999.0, "end_mae_ms": 999.0, "p95_ms": 999.0,
            "f1_10ms": 0.0, "f1_20ms": 0.0, "f1_50ms": 0.0, "failed": True,
        }

    start_errs = []
    end_errs = []
    both_errs = []
    for rc, hc in pairs:
        rs, re_ = rc["timestamp"]
        hs, he_ = hc["timestamp"]
        se = abs(float(hs) - float(rs)) * 1000.0
        ee = abs(float(he_) - float(re_)) * 1000.0
        start_errs.append(se)
        end_errs.append(ee)
        both_errs.append(max(se, ee))

    arr_s = np.array(start_errs)
    arr_e = np.array(end_errs)
    arr_b = np.array(both_errs)

    def f1_at(tol_ms: float) -> float:
        tp = float(np.sum(arr_b <= tol_ms))
        return (2.0 * tp) / (n_ref + n_hyp) if (n_ref + n_hyp) > 0 else 1.0

    return {
        "n_ref": n_ref,
        "n_hyp": n_hyp,
        "matched": len(pairs),
        "start_mae_ms": float(arr_s.mean()),
        "end_mae_ms": float(arr_e.mean()),
        "p95_ms": float(np.percentile(arr_b, 95)),
        "f1_10ms": f1_at(10.0),
        "f1_20ms": f1_at(20.0),
        "f1_50ms": f1_at(50.0),
        "failed": len(pairs) < 0.8 * n_ref,
    }
