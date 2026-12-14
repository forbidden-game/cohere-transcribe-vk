#!/usr/bin/env python3
"""M4 End-to-End Verification Suite for cohere-transcribe-vk (ct2vk CLI, OpenAI HTTP, UDS, libct2vk.so)."""

import ctypes
import http.client
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.parse
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "ct2vk"
LIB = ROOT / "build" / "libct2vk.so"
MODEL = ROOT / "data" / "models" / "cohere-transcribe-2.0-q4g32.ct2vk"
REF_JSON = ROOT / "results" / "bf16_reference.json"
LONG_WAV = ROOT / "data" / "m3_e2e" / "long_41s_en.wav"
UDS_PATH = Path("/tmp/ct2vk_m4_verify.sock")
HOST = "127.0.0.1"
PORT = 18178


def assert_eq(label: str, got, expected):
    if got != expected:
        raise AssertionError(f"[{label}] mismatch:\n  got:      {got!r}\n  expected: {expected!r}")


def run_cmd(args, timeout=60):
    t0 = time.perf_counter()
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout, cwd=str(ROOT))
    dt = (time.perf_counter() - t0) * 1000.0
    return p, dt


def load_ref_map():
    with open(REF_JSON, "r", encoding="utf-8") as f:
        rows = json.load(f)
    return {r["id"]: r for r in rows}


def read_wav_pcm16(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        return wf.readframes(wf.getnframes())


def build_multipart(fields: dict, file_field: str, filename: str, file_bytes: bytes, content_type="audio/wav"):
    boundary = "----ct2vkM4VerifyBoundary987654"
    parts = []
    for k, v in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
            f"{v}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
        + file_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def http_req(method: str, path: str, body: bytes = None, headers: dict = None):
    conn = http.client.HTTPConnection(HOST, PORT, timeout=60)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, dict(resp.getheaders()), data
    finally:
        conn.close()


def uds_transcribe(uds_path: Path, pcm16: bytes, lang: str = "auto", clean: bool = False):
    lang_bytes = lang.encode("ascii")[:8].ljust(8, b"\x00")
    flags = 1 if clean else 0
    hdr = struct.pack("<4sIII8s", b"CTVK", 1, len(pcm16), flags, lang_bytes)
    assert len(hdr) == 24
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(30.0)
    t0 = time.perf_counter()
    try:
        s.connect(str(uds_path))
        s.sendall(hdr)
        s.sendall(pcm16)
        raw_len = b""
        while len(raw_len) < 4:
            chunk = s.recv(4 - len(raw_len))
            if not chunk:
                raise RuntimeError("EOF reading UDS response length")
            raw_len += chunk
        (resp_len,) = struct.unpack("<I", raw_len)
        payload = b""
        while len(payload) < resp_len:
            chunk = s.recv(resp_len - len(payload))
            if not chunk:
                raise RuntimeError("EOF reading UDS response payload")
            payload += chunk
    finally:
        s.close()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return json.loads(payload.decode("utf-8")), dt_ms


def wait_server_ready(proc: subprocess.Popen, timeout_s: float = 20.0):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate()
            raise RuntimeError(f"ct2vk serve exited early ({proc.returncode}):\n{out}\n{err}")
        try:
            status, _, body = http_req("GET", "/health")
            if status == 200:
                return json.loads(body.decode("utf-8"))
        except OSError:
            pass
        time.sleep(0.1)
    raise TimeoutError("ct2vk serve did not become ready in time")


def main():
    assert BIN.exists(), f"Missing {BIN}"
    assert LIB.exists(), f"Missing {LIB}"
    assert MODEL.exists(), f"Missing {MODEL}"
    refs = load_ref_map()

    print("=== [1/5] Shared library ABI smoke test (ctypes -> libct2vk.so) ===")
    lib = ctypes.CDLL(str(LIB))
    lib.ct2vk_status_str.argtypes = [ctypes.c_int]
    lib.ct2vk_status_str.restype = ctypes.c_char_p
    lib.ct2vk_list_devices.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
    lib.ct2vk_list_devices.restype = ctypes.c_int
    ok_str = lib.ct2vk_status_str(0).decode("ascii")
    assert ok_str.lower() == "ok", f"Unexpected status str: {ok_str}"
    dev_count = ctypes.c_uint32(0)
    rc = lib.ct2vk_list_devices(None, 0, ctypes.byref(dev_count))
    assert rc == 0 and dev_count.value >= 1, f"ct2vk_list_devices via libct2vk.so failed: rc={rc}, count={dev_count.value}"
    print(f"  PASS: libct2vk.so ct2vk_status_str(0)={ok_str}, ct2vk_list_devices count={dev_count.value}")

    print("\n=== [2/5] CLI `ct2vk info` & `ct2vk transcribe` & `ct2vk bench` ===")
    p, dt = run_cmd([str(BIN), "info"])
    assert p.returncode == 0, f"ct2vk info failed: {p.stderr}"
    assert "Vulkan physical device" in p.stdout and "DP4A=YES" in p.stdout, p.stdout
    print(f"  PASS: ct2vk info ({dt:.0f} ms)")
    for line in p.stdout.strip().splitlines()[:4]:
        print(f"    {line}")

    # Transcribe EN (plain text)
    en_ref = refs["en_short_1"]
    p, dt = run_cmd([str(BIN), "transcribe", "-m", str(MODEL), "-l", "en", en_ref["path"]])
    assert p.returncode == 0, p.stderr
    assert_eq("cli_en_plain", p.stdout.strip(), en_ref["pred_text"])
    print(f"  PASS: ct2vk transcribe EN plain ({dt:.0f} ms wall) -> {p.stdout.strip()!r}")

    # Transcribe ZH (--json)
    zh_ref = refs["zh_short_1"]
    p, dt = run_cmd([str(BIN), "transcribe", "-m", str(MODEL), "-l", "zh", "--json", zh_ref["path"]])
    assert p.returncode == 0, p.stderr
    j = json.loads(p.stdout)
    assert_eq("cli_zh_json", j["text"], zh_ref["pred_text"])
    assert j["chunks"] == 1 and j["tokens"] > 0 and j["rtf"] > 5.0, j
    print(f"  PASS: ct2vk transcribe ZH --json ({j['total_ms']:.1f} ms, {j['rtf']:.1f}x RTF) -> {j['text']!r}")

    # Transcribe mixed ZH/EN (-l auto)
    mix_ref = refs["mixed_zh_en"]
    p, dt = run_cmd([str(BIN), "transcribe", "-m", str(MODEL), "-l", "auto", "--json", mix_ref["path"]])
    assert p.returncode == 0, p.stderr
    j = json.loads(p.stdout)
    norm_punct = lambda s: s.replace("。", "").replace(",", "").replace("，", "").replace(".", "")
    assert_eq("cli_mixed_auto_norm", norm_punct(j["text"]), norm_punct(mix_ref["pred_text"]))
    print(f"  PASS: ct2vk transcribe mixed -l auto ({j['total_ms']:.1f} ms, {j['rtf']:.1f}x RTF)")

    # Transcribe EN with --clean style (smoke check: succeeds & non-empty)
    p, _ = run_cmd([str(BIN), "transcribe", "-m", str(MODEL), "-l", "en", "--clean", en_ref["path"]])
    assert p.returncode == 0 and len(p.stdout.strip()) > 0, p.stderr
    print(f"  PASS: ct2vk transcribe --clean -> {p.stdout.strip()!r}")

    # Bench with real wav
    bcn_ref = refs["en_official_bcn"]
    p, dt = run_cmd([str(BIN), "bench", "-m", str(MODEL), "--wav", bcn_ref["path"], "-l", "en"])
    assert p.returncode == 0 and "RTF" in p.stdout, p.stdout + p.stderr
    print(f"  PASS: ct2vk bench --wav ({dt:.0f} ms wall)")
    for line in p.stdout.strip().splitlines():
        print(f"    {line}")

    print("\n=== [3/5] Service startup: OpenAI HTTP + UDS + idle-unload ===")
    if UDS_PATH.exists():
        UDS_PATH.unlink()

    srv = subprocess.Popen(
        [
            str(BIN), "serve",
            "-m", str(MODEL),
            "--host", HOST,
            "--port", str(PORT),
            "--uds", str(UDS_PATH),
            "--idle-unload-sec", "2",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(ROOT),
    )

    try:
        health = wait_server_ready(srv)
        assert health["status"] == "ok" and health["model_loaded"] is True, health
        assert len(health["device"]) > 0, health
        print(f"  PASS: GET /health -> {health}")

        st, _, body = http_req("GET", "/v1/models")
        assert st == 200, (st, body)
        models = json.loads(body.decode("utf-8"))
        assert models["object"] == "list" and models["data"][0]["id"] == "cohere-transcribe-2.0", models
        print(f"  PASS: GET /v1/models -> {models['data'][0]['id']}")

        st, _, _ = http_req("GET", "/nonexistent")
        assert st == 404, f"Expected 404, got {st}"
        print("  PASS: GET /nonexistent -> 404")

        # Real `curl -F` test (verifies Expect: 100-continue does NOT stall for 1000ms!)
        t0 = time.perf_counter()
        p, curl_ms = run_cmd([
            "curl", "-sS", "-f",
            "-F", f"file=@{en_ref['path']}",
            "-F", "language=en",
            "-F", "response_format=verbose_json",
            f"http://{HOST}:{PORT}/v1/audio/transcriptions",
        ])
        assert p.returncode == 0, p.stderr
        cj = json.loads(p.stdout)
        assert_eq("curl_en_verbose_json", cj["text"], en_ref["pred_text"])
        assert cj["language"] == "en" and cj["chunks"] == 1 and cj["duration"] > 2.5, cj
        assert curl_ms < 800.0, f"curl took {curl_ms:.1f} ms — possible Expect: 100-continue stall!"
        print(f"  PASS: curl -F multipart verbose_json ({curl_ms:.1f} ms wall, engine {cj['total_ms']:.1f} ms)")

        # Python HTTP multipart: response_format=text on ZH
        zh_bytes = (ROOT / zh_ref["path"]).read_bytes()
        mp_body, mp_ct = build_multipart(
            {"language": "zh", "response_format": "text"},
            "file", "zh_short_1.wav", zh_bytes,
        )
        st, hdrs, body = http_req("POST", "/v1/audio/transcriptions", mp_body, {"Content-Type": mp_ct})
        assert st == 200, (st, body)
        assert_eq("http_zh_text", body.decode("utf-8").strip(), zh_ref["pred_text"])
        print(f"  PASS: POST multipart response_format=text (ZH) -> {body.decode('utf-8').strip()!r}")

        # Python HTTP raw WAV body with query params
        en_bytes = (ROOT / en_ref["path"]).read_bytes()
        st, _, body = http_req(
            "POST",
            "/v1/audio/transcriptions?language=en&response_format=json",
            en_bytes,
            {"Content-Type": "audio/wav"},
        )
        assert st == 200, (st, body)
        rj = json.loads(body.decode("utf-8"))
        assert_eq("http_raw_wav_json", rj["text"], en_ref["pred_text"])
        print("  PASS: POST raw audio/wav (?language=en&response_format=json)")

        # >35s multi-chunk clip over HTTP
        if LONG_WAV.exists():
            long_bytes = LONG_WAV.read_bytes()
            mp_body, mp_ct = build_multipart(
                {"language": "en", "response_format": "verbose_json"},
                "file", "long_41s_en.wav", long_bytes,
            )
            t0 = time.perf_counter()
            st, _, body = http_req("POST", "/v1/audio/transcriptions", mp_body, {"Content-Type": mp_ct})
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert st == 200, (st, body)
            lj = json.loads(body.decode("utf-8"))
            assert lj["chunks"] >= 2 and lj["duration"] > 35.0 and len(lj["text"]) > 100, lj
            print(f"  PASS: POST >35s multi-chunk WAV ({lj['duration']:.1f}s -> {lj['chunks']} chunks in {dt_ms:.0f} ms)")

        print("\n=== [4/5] Live UDS Binary PCM16 Protocol ===")
        zh_pcm = read_wav_pcm16(ROOT / zh_ref["path"])
        uj, u_ms = uds_transcribe(UDS_PATH, zh_pcm, lang="zh", clean=False)
        assert uj["ok"] is True, uj
        assert_eq("uds_zh", uj["text"], zh_ref["pred_text"])
        print(f"  PASS: UDS PCM16 ZH ({u_ms:.1f} ms round-trip, engine {uj['total_ms']:.1f} ms) -> {uj['text']!r}")

        en_pcm = read_wav_pcm16(ROOT / en_ref["path"])
        uj2, u_ms2 = uds_transcribe(UDS_PATH, en_pcm, lang="en", clean=False)
        assert uj2["ok"] is True, uj2
        assert_eq("uds_en", uj2["text"], en_ref["pred_text"])
        print(f"  PASS: UDS PCM16 EN ({u_ms2:.1f} ms round-trip, engine {uj2['total_ms']:.1f} ms)")

        # Malformed UDS header returns structured JSON error without crashing server
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(5.0)
        s.connect(str(UDS_PATH))
        s.sendall(struct.pack("<4sIII8s", b"NOPE", 1, 0, 0, b"\x00" * 8))
        (err_len,) = struct.unpack("<I", s.recv(4))
        err_j = json.loads(s.recv(err_len).decode("utf-8"))
        s.close()
        assert err_j["ok"] is False, err_j
        print(f"  PASS: UDS malformed header gracefully rejected -> {err_j}")

        print("\n=== [5/5] Idle Unload (--idle-unload-sec 2) -> Auto-Reload -> SIGTERM Clean Exit ===")
        time.sleep(2.7)
        st, _, body = http_req("GET", "/health")
        assert st == 200
        h_idle = json.loads(body.decode("utf-8"))
        assert h_idle["model_loaded"] is False, f"Expected model_loaded=False after idle, got {h_idle}"
        print(f"  PASS: Idle unload verified (GET /health -> model_loaded={h_idle['model_loaded']})")

        # Trigger transparent reload via UDS
        uj3, reload_ms = uds_transcribe(UDS_PATH, en_pcm, lang="en", clean=False)
        assert uj3["ok"] is True, uj3
        assert_eq("uds_after_reload", uj3["text"], en_ref["pred_text"])
        st, _, body = http_req("GET", "/health")
        h_reloaded = json.loads(body.decode("utf-8"))
        assert h_reloaded["model_loaded"] is True, h_reloaded
        print(f"  PASS: Transparent auto-reload verified ({reload_ms:.1f} ms incl. reload + inference, engine {uj3['total_ms']:.1f} ms)")

        # SIGTERM clean shutdown + UDS unlink
        srv.send_signal(signal.SIGTERM)
        rc = srv.wait(timeout=10)
        assert rc == 0, f"Expected clean SIGTERM exit 0, got {rc}\nstderr:\n{srv.stderr.read()}"
        assert not UDS_PATH.exists(), f"UDS socket {UDS_PATH} was not unlinked on shutdown!"
        print("  PASS: SIGTERM clean exit (rc=0) and UDS socket unlinked")

    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()
        if UDS_PATH.exists():
            UDS_PATH.unlink()

    print("\nALL M4 END-TO-END CHECKS PASSED!")


if __name__ == "__main__":
    main()
