"""Self-contained isolated daemon regression test with inert desktop stubs.

Runs completely offline by default using a built-in mock ct2vk UDS server and
synthesized 16 kHz PCM16LE audio. No real microphone, compositor, notification,
keyboard, network, or clipboard is accessed.

Usage:
    python3 test_batch_headless.py                    # mock ct2vk, normal paste
    python3 test_batch_headless.py --focus-change     # copy-only on focus move
    python3 test_batch_headless.py --stale-clipboard  # abort paste if clipboard stale
    python3 test_batch_headless.py --no-overlap       # strict post-release batch mode
"""
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parent
STATE = Path.home() / ".local/state/ct2vk-dictate"


def state_hashes():
    return {
        n: hashlib.sha256((STATE / n).read_bytes()).hexdigest()
        for n in ("last.txt", "last-result.json", "clipboard.txt")
        if (STATE / n).exists()
    }


def make_test_pcm(duration_sec: float = 2.0, freq_hz: float = 440.0) -> bytes:
    """Generate 16 kHz mono PCM16LE tone with clear RMS energy for VAD/meter tests."""
    sample_rate = 16000
    n_samples = int(sample_rate * duration_sec)
    amp = 10000
    frames = bytearray(n_samples * 2)
    for i in range(n_samples):
        val = int(amp * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
        struct.pack_into("<h", frames, i * 2, val)
    return bytes(frames)


def recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError("short read")
        buf.extend(chunk)
    return bytes(buf)


def start_mock_ct2vk(sock_path: Path, stop_ev: threading.Event, response_text: str):
    """Minimal mock of ct2vk binary UDS protocol (24B CTVK header + raw PCM16LE)."""
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(8)
    srv.settimeout(0.1)

    def serve():
        try:
            while not stop_ev.is_set():
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                with conn:
                    hdr = recv_exact(conn, 24)
                    magic, version, pcm_bytes, _flags, _lang = struct.unpack("<4sIII8s", hdr)
                    assert magic == b"CTVK" and version == 1, (magic, version)
                    _pcm = recv_exact(conn, pcm_bytes)
                    payload = json.dumps(
                        {
                            "ok": True,
                            "text": response_text,
                            "tokens": 6,
                            "chunks": 1,
                            "audio_sec": round(pcm_bytes / 32000.0, 3),
                            "encode_ms": 12.0,
                            "decode_ms": 8.0,
                            "total_ms": 20.0,
                        },
                        ensure_ascii=False,
                    ).encode("utf-8")
                    conn.sendall(struct.pack("<I", len(payload)) + payload)
        finally:
            srv.close()

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    return t


def main():
    before = state_hashes()
    focus_change = "--focus-change" in sys.argv
    stale_clipboard = "--stale-clipboard" in sys.argv
    force_no_overlap = "--no-overlap" in sys.argv
    expected_text = "Mock dictation transcript ok."

    report = {
        "real_desktop_interaction": False,
        "focus_change_case": focus_change,
        "stale_clipboard_case": stale_clipboard,
    }

    with tempfile.TemporaryDirectory(prefix="ct2vk-dictate-test-", dir="/tmp") as directory:
        root = Path(directory)
        home = root / "home"
        run = root / "run"
        bin_dir = root / "bin"
        for p in (home / ".local/state/ct2vk-dictate", run / "hypr/test", bin_dir):
            p.mkdir(parents=True)

        audio_path = root / "sample.pcm"
        audio_path.write_bytes(make_test_pcm(duration_sec=2.0))

        stop = threading.Event()
        mock_sock = run / "mock-ct2vk.sock"
        threads = [start_mock_ct2vk(mock_sock, stop, expected_text)]

        config = {
            "provider": "ct2vk",
            "mode": "batch",
            "socket": str(mock_sock),
            "model": "cohere-transcribe-2.0-q4g32",
            "language": "auto",
            "style": "clean",
            "overlap": not force_no_overlap,
        }
        overlap_active = bool(config["overlap"])
        (home / ".local/state/ct2vk-dictate/provider.json").write_text(json.dumps(config))

        scripts = {
            "pw-record": """#!/usr/bin/env python3
import os, signal, sys
from pathlib import Path
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
sys.stdout.buffer.write(Path(os.environ['TEST_AUDIO']).read_bytes())
sys.stdout.buffer.flush()
Path(os.environ['TEST_ROOT'], 'recorder-ready').write_text('ready')
while True:
    signal.pause()
""",
            "wtype": """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
with Path(os.environ['TEST_ROOT'], 'typing.jsonl').open('a') as f:
    f.write(json.dumps(sys.argv[1:]) + '\\n')
raise SystemExit(70)
""",
            "wl-paste": """#!/usr/bin/env python3
import os, sys
from pathlib import Path
root = Path(os.environ['TEST_ROOT'])
counter = root / 'clipboard-reads'
n = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(n))
if os.environ.get('TEST_STALE_CLIPBOARD') == '1' or n <= 2:
    sys.stdout.write('old clipboard')
else:
    sys.stdout.buffer.write((Path.home() / '.local/state/ct2vk-dictate/clipboard.txt').read_bytes())
""",
            "systemctl": """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
with Path(os.environ['TEST_ROOT'], 'systemctl.jsonl').open('a') as f:
    f.write(json.dumps(sys.argv[1:]) + '\\n')
""",
            "notify-send": "#!/bin/sh\nexit 0\n",
        }
        for name, source in scripts.items():
            p = bin_dir / name
            p.write_text(source)
            p.chmod(0o755)

        def ipc_server(path: Path, event_stream: bool):
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.bind(str(path))
            s.listen()
            s.settimeout(0.1)
            try:
                while not stop.is_set():
                    try:
                        c, _ = s.accept()
                    except TimeoutError:
                        continue
                    if event_stream:
                        threading.Thread(
                            target=lambda sock: (stop.wait(), sock.close()),
                            args=(c,),
                            daemon=True,
                        ).start()
                    else:
                        with c:
                            command = c.recv(8192).decode()
                            if command == "j/activewindow":
                                address = "0xdead" if focus_change and (root / "released").exists() else "0xfeed"
                                c.sendall(json.dumps({"address": address}).encode())
                            elif command.startswith("dispatch "):
                                assert "send_key_state" in command and "CTRL SHIFT" in command
                                assert "terminal" in command and "state='up'" in command
                                with (root / "pasting.jsonl").open("a") as f:
                                    f.write(
                                        json.dumps(
                                            {
                                                "command": command,
                                                "clipboard": (
                                                    home / ".local/state/ct2vk-dictate/clipboard.txt"
                                                ).read_text(),
                                            }
                                        )
                                        + "\n"
                                    )
                                c.sendall(b"ok\n")
                            else:
                                raise AssertionError(command)
            finally:
                s.close()

        for name, is_events in [(".socket.sock", False), (".socket2.sock", True)]:
            t = threading.Thread(target=ipc_server, args=(run / "hypr/test" / name, is_events), daemon=True)
            t.start()
            threads.append(t)

        env = dict(
            os.environ,
            HOME=str(home),
            XDG_RUNTIME_DIR=str(run),
            HYPRLAND_INSTANCE_SIGNATURE="test",
            WAYLAND_DISPLAY="nonexistent-test-display",
            PATH=str(bin_dir) + ":/usr/bin:/bin",
            TEST_ROOT=str(root),
            TEST_AUDIO=str(audio_path),
            TEST_STALE_CLIPBOARD="1" if stale_clipboard else "0",
        )
        proc = subprocess.Popen(
            [str(ROOT / "ct2vk-dictate"), "daemon"],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )

        def control(action: str):
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(3)
                s.connect(str(run / "ct2vk-dictate.sock"))
                s.sendall(action.encode())
                return json.loads(s.recv(8192))

        hud_events = []

        def subscribe(timeout):
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(timeout)
            s.connect(str(run / "ct2vk-dictate.sock"))
            s.sendall(b"subscribe\n")
            return s.makefile()

        def collect(stream):
            try:
                for line in stream:
                    hud_events.append(json.loads(line))
            except OSError:
                pass

        def states():
            return [e for e in hud_events if "state" in e]

        try:
            for _ in range(100):
                if (run / "ct2vk-dictate.sock").exists() and all(
                    (run / "hypr/test" / n).exists() for n in [".socket.sock", ".socket2.sock"]
                ):
                    break
                time.sleep(0.02)

            threading.Thread(target=collect, args=(subscribe(None),), daemon=True).start()
            assert control("start")["ok"]

            for _ in range(100):
                if (root / "recorder-ready").exists():
                    break
                time.sleep(0.02)
            assert (root / "recorder-ready").exists(), "Fake recorder did not start"

            time.sleep(1.0)
            assert control("status")["busy"]
            assert not (root / "typing.jsonl").exists(), "Typing happened before release"
            assert not (root / "pasting.jsonl").exists(), "Pasting happened before release"
            assert not (home / ".local/state/ct2vk-dictate/last-result.json").exists()
            assert [e["state"] for e in states()] == ["idle", "recording"], states()
            recording = states()[1]
            assert recording["paste"] is True and recording["limit"] == 180, recording
            levels = [e["level"] for e in hud_events if "level" in e]
            assert len(levels) >= 25 and all(0 <= lv <= 1 for lv in levels) and max(levels) > 0.3

            report["hud_levels_while_held"] = len(levels)
            report["overlap_active"] = overlap_active

            released = time.monotonic()
            (root / "released").write_text("released")
            assert control("stop")["ok"]

            for _ in range(200):
                if not control("status")["busy"]:
                    break
                time.sleep(0.05)

            result = json.loads((home / ".local/state/ct2vk-dictate/last-result.json").read_text())
            assert result["final"], result
            assert result["text"] == expected_text, result
            assert not (root / "typing.jsonl").exists(), "Text was injected as keystrokes"
            assert (home / ".local/state/ct2vk-dictate/clipboard.txt").read_text() == result["text"]

            if focus_change or stale_clipboard:
                assert not (root / "pasting.jsonl").exists(), "Unsafe paste was sent"
                assert not result["pasted"]
                if stale_clipboard:
                    assert result["error"] and not result["clipboard_ready"]
                else:
                    assert result["paused"] and result["clipboard_ready"] and not result["error"]
            else:
                calls = [json.loads(ln) for ln in (root / "pasting.jsonl").read_text().splitlines()]
                assert len(calls) == 1 and calls[0]["clipboard"] == result["text"], calls
                assert "ASR target focus changed" in calls[0]["command"]
                assert int((root / "clipboard-reads").read_text()) >= 3
                assert result["pasted"] and result["clipboard_ready"] and not result["error"], result

            for _ in range(50):
                if len(states()) >= 4:
                    break
                time.sleep(0.02)
            assert [e["state"] for e in states()[:-1]] == ["idle", "recording", "transcribing"], states()
            chars = len(result["text"])
            expected_last = (
                {"state": "error", "code": "clipboard", "kept": "text"}
                if stale_clipboard
                else {"state": "done", "outcome": "copied", "chars": chars}
                if focus_change
                else {"state": "done", "outcome": "pasted", "chars": chars}
            )
            assert states()[-1] == expected_last, states()
            assert json.loads(subscribe(3).readline()) == {"state": "idle"}

            report["hud_states"] = states()
            report["release_to_complete_seconds"] = round(time.monotonic() - released, 3)
            report["passed"] = True
        finally:
            proc.terminate()
            try:
                _, stderr = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                _, stderr = proc.communicate()
            stop.set()
            for t in threads:
                t.join(timeout=1)
            if stderr.strip():
                report["stderr"] = stderr[-1000:]

    assert state_hashes() == before, "User state directory changed during isolated test"
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
