#!/usr/bin/env python3
"""Deterministic, calibration-free converter from HuggingFace Cohere Transcribe 2.0 to .ct2vk v1.

Supports:
  --profile q4_g32  (default): W4A8_G32_nosmooth_lmW8 (~1.22 GB, 0.00% drift across 11-clip suite)
  --profile f16_ref          : Unquantized FP16 core weights (~4.22 GB) for numerical parity bring-up
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers.audio_utils import mel_filter_bank

MAGIC = b"CT2VK001"
FORMAT_VERSION = 1
DATA_ALIGN = 256

PROFILE_Q4_G32_LMW8 = 1
PROFILE_F16_REF = 2

DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_Q8_CH_K4 = 2
DTYPE_Q4_G32_N8 = 3
DTYPE_Q4_G32_K8 = 4

ENC_FLAG_QK_NORM = 1 << 0
ENC_FLAG_MLP_BIAS = 1 << 1
ENC_FLAG_ATTN_OUT_BIAS = 1 << 2
ENC_FLAG_CONV_BIAS = 1 << 3

VOCAB_FLAG_SPECIAL = 1 << 0
PROMPT_FLAG_NO_SPACE_JOIN = 1 << 0

NO_SPACE_LANGS = {"zh", "ja"}
HEADER_FMT = (
    "<"
    "8sIIII32s"        # 56B: magic, version, flags, profile, reserved0, sha256
    "QQQQQQ"           # 48B: file_size, meta_off/sz, dir_off, tensor_cnt, data_off
    "IIIIIIIIfffI"     # 48B: encoder hyperparams (12 x 4B)
    "IIIIIIIIIIIIff"   # 56B: decoder hyperparams (14 x 4B)
    "IIIIfffffI"       # 40B: audio & chunking hyperparams (10 x 4B)
    "264s"             # 264B: zero pad -> total 512B
)
TENSOR_ENTRY_FMT = "<64sII4I2IQQQQ"
PROMPT_ENTRY_FMT = "<8sI8II8III"

assert struct.calcsize(HEADER_FMT) == 512, struct.calcsize(HEADER_FMT)
assert struct.calcsize(TENSOR_ENTRY_FMT) == 128, struct.calcsize(TENSOR_ENTRY_FMT)
assert struct.calcsize(PROMPT_ENTRY_FMT) == 88, struct.calcsize(PROMPT_ENTRY_FMT)


def align_up(val: int, align: int = DATA_ALIGN) -> int:
    return (val + align - 1) & ~(align - 1)


def pack_swar_u4(q_int32: np.ndarray) -> np.ndarray:
    """Pack last axis of length 8 signed int4 values [-7..7] into SWAR-interleaved uint32."""
    assert q_int32.shape[-1] == 8
    u = (q_int32 + 8).astype(np.uint32)
    packed = (
        ((u[..., 0] | (u[..., 4] << 4)) << 0)
        | ((u[..., 1] | (u[..., 5] << 4)) << 8)
        | ((u[..., 2] | (u[..., 6] << 4)) << 16)
        | ((u[..., 3] | (u[..., 7] << 4)) << 24)
    )
    return np.ascontiguousarray(packed, dtype="<u4")


def quantize_q4_g32_n8(w_f32: np.ndarray) -> tuple[bytes, bytes]:
    """Symmetric INT4 group-32 along K, packed [K, N/8] SWAR + float16 scales [K/32, N]."""
    assert w_f32.ndim == 2
    n, k = w_f32.shape
    assert n % 8 == 0 and k % 32 == 0, f"Bad shape for Q4_G32_N8: {(n, k)}"
    wg = w_f32.reshape(n, k // 32, 32)
    amax = np.abs(wg).max(axis=2, keepdims=True)
    sc_f16 = (amax / 7.0).astype("<f2")
    sc_f32 = sc_f16.astype(np.float32)
    safe_sc = np.where(sc_f32 == 0.0, 1.0, sc_f32)
    q = np.where(sc_f32 == 0.0, 0, np.clip(np.rint(wg / safe_sc), -7.0, 7.0)).astype(np.int32)
    q_kn = np.ascontiguousarray(q.reshape(n, k).T)  # [K, N]
    packed = pack_swar_u4(q_kn.reshape(k, n // 8, 8))  # [K, N/8]
    scales_gn = np.ascontiguousarray(sc_f16.reshape(n, k // 32).T, dtype="<f2")  # [K/32, N]
    return packed.tobytes(), scales_gn.tobytes()


def quantize_q4_g32_k8(w_f32: np.ndarray) -> tuple[bytes, bytes]:
    """Symmetric INT4 group-32 along K, packed [N, K/8] SWAR + float16 scales [N, K/32]."""
    assert w_f32.ndim == 2
    n, k = w_f32.shape
    assert k % 32 == 0, f"Bad shape for Q4_G32_K8: {(n, k)}"
    wg = w_f32.reshape(n, k // 32, 32)
    amax = np.abs(wg).max(axis=2, keepdims=True)
    sc_f16 = (amax / 7.0).astype("<f2")
    sc_f32 = sc_f16.astype(np.float32)
    safe_sc = np.where(sc_f32 == 0.0, 1.0, sc_f32)
    q = np.where(sc_f32 == 0.0, 0, np.clip(np.rint(wg / safe_sc), -7.0, 7.0)).astype(np.int32)
    packed = pack_swar_u4(q.reshape(n, k // 8, 8))  # [N, K/8]
    scales_ng = np.ascontiguousarray(sc_f16.reshape(n, k // 32), dtype="<f2")  # [N, K/32]
    return packed.tobytes(), scales_ng.tobytes()


def quantize_q8_ch_k4(w_f32: np.ndarray) -> tuple[bytes, bytes]:
    """Per-output-channel symmetric INT8 [N, K] + float32 scales [N]."""
    assert w_f32.ndim == 2
    n, k = w_f32.shape
    assert k % 4 == 0
    amax = np.abs(w_f32).max(axis=1, keepdims=True)
    sc = (amax / 127.0).astype("<f4")
    safe_sc = np.where(sc == 0.0, 1.0, sc)
    q = np.where(sc == 0.0, 0, np.clip(np.rint(w_f32 / safe_sc), -127.0, 127.0)).astype(np.int8)
    return np.ascontiguousarray(q).tobytes(), np.ascontiguousarray(sc.reshape(n), dtype="<f4").tobytes()


def build_metadata_blob(snap: Path, cfg: dict) -> bytes:
    """Serialize tokenizer vocab + special flags + official language/style prompt table."""
    tj = json.loads((snap / "tokenizer.json").read_text())
    proc_cfg = json.loads((snap / "processor_config.json").read_text())

    vocab_size = int(cfg["vocab_size"])
    vocab_map: dict[str, int] = tj["model"]["vocab"]
    special_ids = {int(t["id"]) for t in tj.get("added_tokens", []) if t.get("special", False)}

    id_to_piece = [""] * vocab_size
    for piece, tid in vocab_map.items():
        if 0 <= tid < vocab_size:
            id_to_piece[tid] = piece
    for t in tj.get("added_tokens", []):
        tid = int(t["id"])
        if 0 <= tid < vocab_size:
            id_to_piece[tid] = t["content"]

    def tok_id(tok: str) -> int:
        if tok in vocab_map:
            return int(vocab_map[tok])
        for t in tj.get("added_tokens", []):
            if t["content"] == tok:
                return int(t["id"])
        raise KeyError(f"Token not found in tokenizer.json: {tok!r}")

    langs_cfg = proc_cfg["prompt_slots"]["language"]
    auto_tok = langs_cfg["auto"]  # "unklang"
    lang_list = ["auto"] + list(langs_cfg["values"])

    prefix_ids = [tok_id("▁"), tok_id("<|startofcontext|>"), tok_id("<|startoftranscript|>"), tok_id("<|pnc|>")]
    clean_tok_id = tok_id("<|clean|>")
    verbatim_tok_id = tok_id("<|verbatim|>")

    out = bytearray()
    out += struct.pack("<II", vocab_size, len(lang_list))
    for tid in range(vocab_size):
        piece_b = id_to_piece[tid].encode("utf-8")
        flags = VOCAB_FLAG_SPECIAL if tid in special_ids else 0
        out += struct.pack("<HBB", len(piece_b), flags, 0)
        out += piece_b

    for lang in lang_list:
        ltok = f"<|{auto_tok}|>" if lang == "auto" else f"<|{lang}|>"
        lid = tok_id(ltok)
        clean_seq = prefix_ids + [clean_tok_id, lid]
        verb_seq = prefix_ids + [verbatim_tok_id, lid]
        assert len(clean_seq) <= 8 and len(verb_seq) <= 8
        clean_padded = clean_seq + [0] * (8 - len(clean_seq))
        verb_padded = verb_seq + [0] * (8 - len(verb_seq))
        pflags = PROMPT_FLAG_NO_SPACE_JOIN if lang in NO_SPACE_LANGS else 0
        lang_b = lang.encode("ascii")
        assert len(lang_b) < 8
        out += struct.pack(
            PROMPT_ENTRY_FMT,
            lang_b.ljust(8, b"\x00"),
            len(clean_seq),
            *clean_padded,
            len(verb_seq),
            *verb_padded,
            pflags,
            0,
        )

    return bytes(out)


def convert(model_source: str, output_path: Path, profile: str) -> None:
    t0 = time.perf_counter()
    src_path = Path(model_source)
    if src_path.is_dir():
        snap = src_path
    else:
        snap = Path(snapshot_download(model_source, local_files_only=True, ignore_patterns=["assets/*", "tests/*"]))

    cfg = json.loads((snap / "config.json").read_text())
    proc_cfg = json.loads((snap / "processor_config.json").read_text())
    fe_cfg = proc_cfg["feature_extractor"]
    ecfg = cfg["encoder_config"]
    dcfg = cfg["decoder_config"]

    profile_id = PROFILE_Q4_G32_LMW8 if profile == "q4_g32" else PROFILE_F16_REF
    print(f"Converting {snap.name} -> {output_path} (profile={profile})", flush=True)

    meta_blob = build_metadata_blob(snap, cfg)

    # Record tensor entries: (name, dtype, shape_tuple, data_bytes_obj, scale_bytes_obj)
    tensors_out: list[tuple[str, int, tuple[int, ...], bytes, bytes]] = []
    consumed_keys: set[str] = set()

    def add_f32(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype="<f4")
        tensors_out.append((name, DTYPE_F32, tuple(a.shape), a.tobytes(), b""))

    def add_f16(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype="<f2")
        tensors_out.append((name, DTYPE_F16, tuple(a.shape), a.tobytes(), b""))

    def add_linear(name: str, arr_f32: np.ndarray, q_dtype: int) -> None:
        if profile_id == PROFILE_F16_REF or q_dtype == DTYPE_F16:
            add_f16(name, arr_f32)
        elif q_dtype == DTYPE_Q4_G32_N8:
            d, s = quantize_q4_g32_n8(arr_f32)
            tensors_out.append((name, DTYPE_Q4_G32_N8, tuple(arr_f32.shape), d, s))
        elif q_dtype == DTYPE_Q4_G32_K8:
            d, s = quantize_q4_g32_k8(arr_f32)
            tensors_out.append((name, DTYPE_Q4_G32_K8, tuple(arr_f32.shape), d, s))
        elif q_dtype == DTYPE_Q8_CH_K4:
            d, s = quantize_q8_ch_k4(arr_f32)
            tensors_out.append((name, DTYPE_Q8_CH_K4, tuple(arr_f32.shape), d, s))
        else:
            raise ValueError(f"Unsupported q_dtype: {q_dtype}")

    # 1. Exact FP32 Mel filterbank [128, 257] and periodic=False Hann window [400]
    n_fft = int(fe_cfg["n_fft"])
    win_len = int(fe_cfg["win_length"])
    n_mels = int(fe_cfg["feature_size"])
    sr = int(fe_cfg["sampling_rate"])
    fb = mel_filter_bank(
        num_frequency_bins=n_fft // 2 + 1,
        num_mel_filters=n_mels,
        min_frequency=0.0,
        max_frequency=sr / 2.0,
        sampling_rate=sr,
        norm="slaney",
        mel_scale="slaney",
        dtype=np.float32,
    )
    add_f32("mel.fb", np.ascontiguousarray(fb.T))  # [128, 257]
    win = torch.hann_window(win_len, periodic=False, dtype=torch.float32).numpy()
    add_f32("mel.window", win)  # [400]

    with safe_open(snap / "model.safetensors", framework="pt", device="cpu") as sf:
        all_keys = set(sf.keys())

        def get_f32(key: str) -> np.ndarray:
            consumed_keys.add(key)
            return sf.get_tensor(key).float().numpy()

        # Mark intentionally replaced/omitted keys
        for k in all_keys:
            if k.startswith("aux_ctc.") or k.startswith("preprocessor.featurizer."):
                consumed_keys.add(k)

        # 2. Encoder pre_encode Conv2D + out proj
        for cid in (0, 2, 3, 5, 6):
            add_f16(f"enc.pre.conv{cid}.w", get_f32(f"encoder.pre_encode.conv.{cid}.weight"))
            add_f32(f"enc.pre.conv{cid}.b", get_f32(f"encoder.pre_encode.conv.{cid}.bias"))
        add_f16("enc.pre.out.w", get_f32("encoder.pre_encode.out.weight"))
        add_f32("enc.pre.out.b", get_f32("encoder.pre_encode.out.bias"))

        # 3. Encoder Conformer layers
        n_enc = int(ecfg["num_hidden_layers"])
        for i in range(n_enc):
            p = f"encoder.layers.{i}"
            # Norms
            add_f32(f"enc.{i}.norm_ff1.w", get_f32(f"{p}.norm_feed_forward1.weight"))
            add_f32(f"enc.{i}.norm_attn.w", get_f32(f"{p}.norm_self_att.weight"))
            add_f32(f"enc.{i}.norm_conv.w", get_f32(f"{p}.norm_conv.weight"))
            add_f32(f"enc.{i}.norm_ff2.w", get_f32(f"{p}.norm_feed_forward2.weight"))
            add_f32(f"enc.{i}.attn.q_norm.w", get_f32(f"{p}.self_attn.q_norm.weight"))
            add_f32(f"enc.{i}.attn.k_norm.w", get_f32(f"{p}.self_attn.k_norm.weight"))

            # FFN1 & FFN2
            for ffn_idx in (1, 2):
                for proj in ("gate", "up", "down"):
                    add_linear(
                        f"enc.{i}.ff{ffn_idx}.{proj}.w",
                        get_f32(f"{p}.feed_forward{ffn_idx}.{proj}_proj.weight"),
                        DTYPE_Q4_G32_N8,
                    )
                    add_f32(
                        f"enc.{i}.ff{ffn_idx}.{proj}.b",
                        get_f32(f"{p}.feed_forward{ffn_idx}.{proj}_proj.bias"),
                    )

            # Self-Attention
            add_linear(f"enc.{i}.attn.q.w", get_f32(f"{p}.self_attn.linear_q.weight"), DTYPE_Q4_G32_N8)
            add_linear(f"enc.{i}.attn.k.w", get_f32(f"{p}.self_attn.linear_k.weight"), DTYPE_Q4_G32_N8)
            add_linear(f"enc.{i}.attn.v.w", get_f32(f"{p}.self_attn.linear_v.weight"), DTYPE_Q4_G32_N8)
            add_linear(f"enc.{i}.attn.o.w", get_f32(f"{p}.self_attn.linear_out.weight"), DTYPE_Q4_G32_N8)
            add_f32(f"enc.{i}.attn.o.b", get_f32(f"{p}.self_attn.linear_out.bias"))

            # Conv module: pw1, folded (dw + bn), pw2
            pw1_w = get_f32(f"{p}.conv.pointwise_conv1.weight").squeeze(-1)
            add_linear(f"enc.{i}.conv.pw1.w", pw1_w, DTYPE_Q4_G32_N8)
            add_f32(f"enc.{i}.conv.pw1.b", get_f32(f"{p}.conv.pointwise_conv1.bias"))

            dw_w = get_f32(f"{p}.conv.depthwise_conv.weight").squeeze(1)  # [C, K]
            dw_b = get_f32(f"{p}.conv.depthwise_conv.bias")              # [C]
            bn_w = get_f32(f"{p}.conv.batch_norm.weight")
            bn_b = get_f32(f"{p}.conv.batch_norm.bias")
            bn_mean = get_f32(f"{p}.conv.batch_norm.running_mean")
            bn_var = get_f32(f"{p}.conv.batch_norm.running_var")
            consumed_keys.add(f"{p}.conv.batch_norm.num_batches_tracked")
            bn_scale = bn_w / np.sqrt(bn_var + 1e-5)
            folded_w = dw_w * bn_scale[:, None]
            folded_b = (dw_b - bn_mean) * bn_scale + bn_b
            add_f32(f"enc.{i}.conv.dw.w", folded_w)
            add_f32(f"enc.{i}.conv.dw.b", folded_b)

            pw2_w = get_f32(f"{p}.conv.pointwise_conv2.weight").squeeze(-1)
            add_linear(f"enc.{i}.conv.pw2.w", pw2_w, DTYPE_Q4_G32_N8)
            add_f32(f"enc.{i}.conv.pw2.b", get_f32(f"{p}.conv.pointwise_conv2.bias"))

        add_f32("enc.final_norm.w", get_f32("encoder.final_norm.weight"))
        add_f16("enc.bridge.w", get_f32("transf_decoder._decoder.encoder_bridge.weight"))

        # 4. Decoder Embedding, Layers, Final Norm, and LM Head
        embed_w = get_f32("transf_decoder._decoder.embedding.token_embedding.weight")
        add_f16("dec.embed.w", embed_w)

        n_dec = int(dcfg["num_hidden_layers"])
        for i in range(n_dec):
            p = f"transf_decoder._decoder.layers.{i}"
            # Self-attention (M=1 GEMV -> Q4_G32_K8)
            add_f32(f"dec.{i}.sa.norm.w", get_f32(f"{p}.self_norm.weight"))
            add_f32(f"dec.{i}.sa.q_norm.w", get_f32(f"{p}.self_attention.q_norm.weight"))
            add_f32(f"dec.{i}.sa.k_norm.w", get_f32(f"{p}.self_attention.k_norm.weight"))
            add_linear(f"dec.{i}.sa.q.w", get_f32(f"{p}.self_attention.q_proj.weight"), DTYPE_Q4_G32_K8)
            add_linear(f"dec.{i}.sa.k.w", get_f32(f"{p}.self_attention.k_proj.weight"), DTYPE_Q4_G32_K8)
            add_linear(f"dec.{i}.sa.v.w", get_f32(f"{p}.self_attention.v_proj.weight"), DTYPE_Q4_G32_K8)
            add_linear(f"dec.{i}.sa.o.w", get_f32(f"{p}.self_attention.o_proj.weight"), DTYPE_Q4_G32_K8)

            # Cross-attention: k/v run once per chunk as GEMM (Q4_G32_N8), q/o run per token (Q4_G32_K8)
            add_f32(f"dec.{i}.ca.norm.w", get_f32(f"{p}.cross_norm.weight"))
            add_f32(f"dec.{i}.ca.q_norm.w", get_f32(f"{p}.cross_attention.q_norm.weight"))
            add_f32(f"dec.{i}.ca.k_norm.w", get_f32(f"{p}.cross_attention.k_norm.weight"))
            add_linear(f"dec.{i}.ca.q.w", get_f32(f"{p}.cross_attention.q_proj.weight"), DTYPE_Q4_G32_K8)
            add_linear(f"dec.{i}.ca.k.w", get_f32(f"{p}.cross_attention.k_proj.weight"), DTYPE_Q4_G32_N8)
            add_linear(f"dec.{i}.ca.v.w", get_f32(f"{p}.cross_attention.v_proj.weight"), DTYPE_Q4_G32_N8)
            add_linear(f"dec.{i}.ca.o.w", get_f32(f"{p}.cross_attention.o_proj.weight"), DTYPE_Q4_G32_K8)

            # SwiGLU FFN (M=1 GEMV -> Q4_G32_K8)
            add_f32(f"dec.{i}.ffn.norm.w", get_f32(f"{p}.ffn_norm.weight"))
            add_linear(f"dec.{i}.ffn.gate.w", get_f32(f"{p}.ffn.gate_proj.weight"), DTYPE_Q4_G32_K8)
            add_linear(f"dec.{i}.ffn.up.w", get_f32(f"{p}.ffn.up_proj.weight"), DTYPE_Q4_G32_K8)
            add_linear(f"dec.{i}.ffn.down.w", get_f32(f"{p}.ffn.down_proj.weight"), DTYPE_Q4_G32_K8)

        add_f32("dec.final_norm.w", get_f32("transf_decoder._decoder.final_norm.weight"))
        add_linear("dec.lm_head.w", embed_w, DTYPE_Q8_CH_K4)

        unconsumed = sorted(all_keys - consumed_keys)
        if unconsumed:
            raise RuntimeError(f"Unconsumed tensors in model.safetensors ({len(unconsumed)}): {unconsumed[:10]}")

    # Compute exact section offsets (header 512B | meta | dir | 256B-aligned tensor payloads)
    meta_offset = 512
    meta_size = len(meta_blob)
    tensor_dir_offset = align_up(meta_offset + meta_size, 16)
    tensor_count = len(tensors_out)
    data_offset = align_up(tensor_dir_offset + tensor_count * 128, DATA_ALIGN)

    dir_bytes = bytearray()
    cur = data_offset
    write_plan: list[tuple[int, bytes]] = []

    for name, dtype, shape, dbytes, sbytes in tensors_out:
        name_b = name.encode("ascii")
        assert len(name_b) < 64, f"Tensor name too long: {name}"
        assert 1 <= len(shape) <= 4
        shape4 = list(shape) + [0] * (4 - len(shape))

        cur = align_up(cur, DATA_ALIGN)
        d_off = cur
        write_plan.append((d_off, dbytes))
        cur += len(dbytes)

        if sbytes:
            cur = align_up(cur, DATA_ALIGN)
            s_off = cur
            write_plan.append((s_off, sbytes))
            cur += len(sbytes)
        else:
            s_off = 0

        dir_bytes += struct.pack(
            TENSOR_ENTRY_FMT,
            name_b.ljust(64, b"\x00"),
            dtype,
            len(shape),
            *shape4,
            0,
            0,
            d_off,
            len(dbytes),
            s_off,
            len(sbytes),
        )

    file_size = align_up(cur, DATA_ALIGN)

    # Stream payload sections and compute exact SHA-256 over [512 .. file_size)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256()

    with output_path.open("wb") as f:
        f.write(b"\x00" * 512)  # Placeholder header
        pos = 512

        def write_hashed(chunk: bytes) -> None:
            nonlocal pos
            f.write(chunk)
            sha.update(chunk)
            pos += len(chunk)

        def pad_to(target: int) -> None:
            assert target >= pos, f"Offset regression: {target} < {pos}"
            if target > pos:
                write_hashed(b"\x00" * (target - pos))

        write_hashed(meta_blob)
        pad_to(tensor_dir_offset)
        write_hashed(bytes(dir_bytes))
        for off, blob in write_plan:
            pad_to(off)
            write_hashed(blob)
        pad_to(file_size)

        enc_flags = 0
        if ecfg.get("qk_norm", True):
            enc_flags |= ENC_FLAG_QK_NORM
        if ecfg.get("mlp_bias", True):
            enc_flags |= ENC_FLAG_MLP_BIAS
        if ecfg.get("attention_output_bias", True):
            enc_flags |= ENC_FLAG_ATTN_OUT_BIAS
        if ecfg.get("convolution_bias", True):
            enc_flags |= ENC_FLAG_CONV_BIAS

        header = struct.pack(
            HEADER_FMT,
            MAGIC,
            FORMAT_VERSION,
            0,  # flags (HAS_AUX_CTC=0)
            profile_id,
            0,
            sha.digest(),
            file_size,
            meta_offset,
            meta_size,
            tensor_dir_offset,
            tensor_count,
            data_offset,
            # Encoder hyperparams
            int(ecfg["num_hidden_layers"]),
            int(ecfg["hidden_size"]),
            int(ecfg["num_attention_heads"]),
            int(ecfg["intermediate_size"]),
            int(ecfg["conv_kernel_size"]),
            int(ecfg["subsampling_conv_channels"]),
            int(ecfg["subsampling_factor"]),
            int(ecfg["num_mel_bins"]),
            float(ecfg["rms_norm_eps"]),
            float(ecfg["rope_parameters"]["rope_theta"]),
            float(ecfg["feed_forward_residual_scale"]),
            enc_flags,
            # Decoder hyperparams
            int(dcfg["num_hidden_layers"]),
            int(dcfg["hidden_size"]),
            int(dcfg["num_attention_heads"]),
            int(dcfg["num_key_value_heads"]),
            int(dcfg["head_dim"]),
            int(dcfg["intermediate_size"]),
            int(dcfg["vocab_size"]),
            int(dcfg["max_position_embeddings"]),
            int(dcfg["pad_token_id"]),
            int(dcfg["eos_token_id"]),
            int(dcfg["bos_token_id"]),
            int(cfg["decoder_start_token_id"]),
            float(dcfg["rms_norm_eps"]),
            float(dcfg["rope_parameters"]["rope_theta"]),
            # Audio frontend & chunking hyperparams
            sr,
            n_fft,
            win_len,
            int(fe_cfg["hop_length"]),
            float(fe_cfg["preemphasis"]),
            float(fe_cfg["dither"]),
            math.ldexp(1.0, -24),
            float(fe_cfg["max_audio_clip_s"]),
            float(fe_cfg["overlap_chunk_second"]),
            1600,
            b"\x00" * 264,
        )
        assert len(header) == 512
        f.seek(0)
        f.write(header)

    dt = time.perf_counter() - t0
    print(
        f"Wrote {output_path} ({file_size / 1e9:.3f} GB, {tensor_count} tensors, "
        f"sha256={sha.hexdigest()[:16]}...) in {dt:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Cohere Transcribe 2.0 checkpoint to .ct2vk v1")
    ap.add_argument("--model", default="CohereLabs/cohere-transcribe-2.0", help="HF model ID or local snapshot dir")
    ap.add_argument("--output", required=True, type=Path, help="Output .ct2vk file path")
    ap.add_argument("--profile", choices=["q4_g32", "f16_ref"], default="q4_g32", help="Quantization profile")
    args = ap.parse_args()
    convert(args.model, args.output, args.profile)


if __name__ == "__main__":
    main()
