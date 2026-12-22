# `ct2vk-dictate` — Native C Push-to-Talk Dictation Frontend & QML HUD

A low-latency, pure-C11 desktop push-to-talk dictation client and Wayland/Quickshell HUD built to pair directly with [`ct2vk serve`](../README.md) over sub-millisecond binary Unix Domain Socket IPC.

## Key Design Highlights

1. **In-Speech Adaptive VAD + Background `ct2vk` Overlap (`pipeline.c`)**
   - While you hold the hotkey, an adaptive noise-floor VAD tracks speech and pauses in real time on 20 ms PCM16LE frames.
   - Natural pauses (`>= 480 ms` after `>= 8 s`, or `>= 900 ms` after `>= 4.5 s`) commit segments in the background to `ct2vk` over binary UDS (`0.3–0.7 ms` IPC overhead), so long utterances finish almost instantaneously on key release.
   - Non-stop monologues are automatically split at minimum-energy RMS valleys (`<= 26 s` lookback window) well below Cohere Transcribe 2.0's 35 s window.
   - Short single-segment utterances (`>= 1.8 s` speech + `500 ms` pause) trigger non-destructive speculative ASR (and optional speculative LLM polish) while you pause.
2. **Optional Single-Shot Global LLM Consolidation (`postprocess.c`)**
   - Multi-segment recordings stitch raw ASR outputs cleanly (stripping artificial chunk-boundary periods without fusing CJK characters) and run **one global OpenAI-compatible LLM pass** on key release to fix cross-segment phrasing, self-corrections, filler words, and punctuation — with a built-in zero-latency CJK punctuation normalizer and safety circuit breaker if the LLM is disabled, slow, or rejects output.
3. **Focus-Guarded, Clipboard-Verified Delivery (`client.c`)**
   - Never injects character-by-character keystrokes (`wtype` / `ydotool`) that break CJK IMEs or lose text on focus changes.
   - Writes the full transcript to a persistent Wayland clipboard service (`wl-copy --foreground`), polls `wl-paste` until byte-for-byte verified, verifies the originally focused window address has not changed, and dispatches a single `Ctrl+V` (or `Ctrl+Shift+V` for terminal windows). If focus moved while speaking, it switches automatically to copy-only mode and alerts the HUD.
4. **Decoupled Pure-Display QML HUD & Bar Widget (`hud/`)**
   - The C daemon is the sole source of truth and broadcasts lightweight JSON lines (`idle`, `recording`, 25 Hz RMS `level`, `transcribing`, `done`, `error`) to up to 8 non-blocking UDS subscribers (`events.c`).
   - The Omarchy / Quickshell HUD renders on a non-focusing overlay layer with an empty input mask (never steals focus or blocks clicks) and displays a real 2-second microphone loudness history waveform + top-bar 4-bar status indicator.

## Build & Verify (Linux)

### Dependencies
- Build: C11 compiler (`gcc`/`clang`), `pkg-config`, `libcurl`, `json-c`, `libutf8proc`
- Runtime (Wayland / Hyprland reference integration): `pipewire` (`pw-record`), `wl-clipboard` (`wl-copy`, `wl-paste`), `systemd --user`, optional `omarchy-shell` / `quickshell` for the QML HUD, optional `ffmpeg` (only if using cloud batch adapters)

### Build & Run Self-Tests

```bash
make -C frontend test
```

### Run Offline Headless Integration Tests

Uses a built-in mock `ct2vk` UDS server and inert desktop stubs in `/tmp` — never touches your real microphone, compositor, clipboard, or state directory:

```bash
python3 frontend/test_batch_headless.py
python3 frontend/test_batch_headless.py --focus-change
python3 frontend/test_batch_headless.py --stale-clipboard
python3 frontend/test_batch_headless.py --no-overlap
```

### Run Offscreen QML HUD Verification (Omarchy / Quickshell)

```bash
python3 -B frontend/test_hud_render.py
```

## Quick Setup with `ct2vk serve`

1. Start the local `ct2vk` server (`ct2vk.service` or CLI):
   ```bash
   ct2vk serve \
     -m ~/.local/share/ct2vk/cohere-transcribe-2.0-q4g32.ct2vk \
     --host 127.0.0.1 --port 8178 \
     --uds /run/user/$(id -u)/ct2vk.sock \
     --idle-unload-sec 600
   ```
2. Configure `~/.local/state/ct2vk-dictate/provider.json` from [`examples/ct2vk.example.json`](examples/ct2vk.example.json) (pure local) or [`examples/ct2vk-llm-postprocess.example.json`](examples/ct2vk-llm-postprocess.example.json) (local ASR + optional LLM polish).
3. Install the daemon, systemd units, and optional Omarchy HUD plugin:
   ```bash
   ./frontend/install.sh
   ```
4. Bind a push-to-talk hold hotkey (see [`integration/asr-keyboard.xkb`](integration/asr-keyboard.xkb) and [`integration/hyprland-bindings.example.lua`](integration/hyprland-bindings.example.lua)):
   - Key down → `ct2vk-dictate start`
   - Key up → `ct2vk-dictate stop`

## Adapting to Other Desktops / OSes

The audio capture, VAD overlap pipeline (`pipeline.c`), binary `ct2vk` UDS client (`provider_ct2vk.c`), LLM post-processor (`postprocess.c`), and HUD JSON event bus (`events.c`) are completely decoupled from Hyprland/Omarchy. Only three small functions in [`client.c`](client.c) interact with the desktop environment:

| Desktop Hook in `client.c` | Current Wayland / Hyprland Implementation | Porting Target (GNOME / KDE / macOS / Windows) |
| --- | --- | --- |
| `capture_start()` | `stdbuf -o0 pw-record --rate=16000 --channels=1 --format=s16 --raw -` | PipeWire/PulseAudio, CoreAudio, or WASAPI capture |
| `focused_window()` / `focus_events()` | Hyprland `.socket.sock` (`j/activewindow`) & `.socket2.sock` | Window-manager active-window API (or copy-only mode) |
| `clipboard()` / `paste_into()` | `wl-copy` + `wl-paste` verification + Hyprland `send_key_state` | `xclip`/`pbcopy`/Win32 clipboard + single verified paste |

See [`DESIGN.md`](DESIGN.md) for the full state machine, HUD JSON wire protocol, failure taxonomy, and architectural invariants.
