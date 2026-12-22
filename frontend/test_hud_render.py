"""Offscreen render and behaviour test for the dictation HUD and bar mark.

Runs the real hud/ components inside Quickshell on Qt's offscreen platform, with
the installed Omarchy shell kit and the current theme, and writes one image per
language showing every phase. No surface is mapped on the desktop. The real
daemon, microphone, clipboard and network are not involved: the components
subscribe to a stand-in socket in a private runtime directory.

    python3 -B test_hud_render.py            # en and zh-CN into evidence/hud/
"""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading

ROOT = Path(__file__).resolve().parent
SHELL = Path(os.environ.get("OMARCHY_PATH", "/usr/share/omarchy")) / "shell"
CHECKS = (
    "garbageIgnored",
    "recordingOpens",
    "levelClamped",
    "idleEndsLivePhase",
    "unknownErrorIsGeneric",
    "resultSurvivesIdle",
    "resultDismissesItself",
    "lostDaemonEndsLivePhase",
    "everySceneOpen",
    "barFollowsDaemon",
    "barPhases",
    "saved",
)


def stand_in_daemon(path: Path) -> list:
    """Accepts subscribers the way the daemon does and reports them transcribing."""
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    server.listen(32)
    requests, clients = [], []

    def serve() -> None:
        while True:
            try:
                client, _ = server.accept()
            except OSError:
                return
            clients.append(client)
            requests.append(client.recv(64))
            client.sendall(b'{"state":"transcribing","since":1}\n')

    threading.Thread(target=serve, daemon=True).start()
    return requests


def render(language: str, output: Path) -> dict:
    with tempfile.TemporaryDirectory(prefix="hud-render-") as directory:
        root = Path(directory)
        config = root / "config"
        config.mkdir()
        (config / "Commons").symlink_to(SHELL / "Commons")
        (config / "Ui").symlink_to(SHELL / "Ui")
        (config / "hud").symlink_to(ROOT / "hud")
        (config / "shell.qml").write_text((ROOT / "test_hud_render.qml").read_text())

        xdg = root / "xdg"
        (xdg / "omarchy").mkdir(parents=True)
        (xdg / "omarchy" / "language").write_text(language + "\n")
        fonts = Path.home() / ".config" / "fontconfig"
        if fonts.exists():
            (xdg / "fontconfig").symlink_to(fonts)

        runtime = root / "run"
        runtime.mkdir(mode=0o700)
        requests = stand_in_daemon(runtime / "ct2vk-dictate.sock")
        env = dict(
            os.environ,
            QT_QPA_PLATFORM="offscreen",
            XDG_CONFIG_HOME=str(xdg),
            XDG_RUNTIME_DIR=str(runtime),
            OMARCHY_PATH=str(SHELL.parent),
            HUD_RENDER_OUTPUT=str(output),
        )
        run = subprocess.run(
            ["quickshell", "--path", str(config)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
    assert requests and set(requests) == {b"subscribe\n"}, requests
    log = run.stdout + run.stderr
    marker = [line for line in log.splitlines() if "HUD_RENDER " in line]
    assert marker, "HUD harness did not finish:\n" + log[-3000:]
    checks = json.loads(marker[-1].split("HUD_RENDER ", 1)[1])
    failed = [name for name in CHECKS if checks.get(name) is not True]
    assert not failed, f"HUD checks failed ({language}): {failed}\n{log[-3000:]}"
    problems = [
        line for line in log.splitlines()
        if "hud/" in line and ("WARN" in line or "ERROR" in line)
    ]
    assert not problems, "QML problems in hud/:\n" + "\n".join(problems)
    return checks


def main() -> None:
    target = ROOT / "evidence" / "hud"
    target.mkdir(parents=True, exist_ok=True)
    report = {}
    for language in sys.argv[1:] or ["en", "zh-CN"]:
        report[language] = render(language, target / f"phases-{language}.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
