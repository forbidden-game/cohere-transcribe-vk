# Frontend Architecture & Design (`ct2vk-dictate`)

This document specifies the desktop dictation frontend packaged with `cohere-transcribe-vk`: a native C11 push-to-talk daemon (`ct2vk-dictate`) with in-speech adaptive VAD overlap, optional global LLM post-processing, focus-guarded clipboard delivery, and a decoupled QML HUD + top-bar status indicator.

---

## 1. End-to-End Lifecycle

### Local `ct2vk` Overlap Mode (Default)

```text
IDLE
  └─ Hold hotkey down (`ct2vk-dictate start`)
       → Capture active window address + subscribe to focus changes
       → Start unbuffered 16 kHz mono PCM16LE capture (`stdbuf -o0 pw-record`)
       → Stream 25 Hz RMS dBFS levels to HUD subscribers (`events.c`)
       → Feed 20 ms frames to adaptive VAD (`pipeline.c`):
            • Natural pause (>=480ms after >=8s, or >=900ms after >=4.5s)
              or forced energy-valley cut (<=26s) → enqueue segment to background `ct2vk` UDS worker
            • Short single-segment pause (>=1.8s speech + 500ms pause)
              → run non-destructive speculative ASR (+ optional speculative LLM preview)
  └─ Release hotkey (`ct2vk-dictate stop`)
       → Drain trailing microphone bytes
       → Flush remaining tail PCM to `ct2vk` UDS worker (0.3–0.7 ms IPC overhead)
       → Stitch raw segments cleanly (strip artificial forced-cut periods without fusing CJK)
       → Optional single-shot global LLM consolidation (`postprocess.c`, or instant CJK punct fallback)
       → Save `last.txt` + write persistent clipboard + verify exact readback via `wl-paste`
       → Re-verify focused window address atomically → send single `Ctrl+V` (or `Ctrl+Shift+V` for terminals)
       → Publish `done` (`pasted` / `copied`) to HUD → IDLE
```

### Strict Post-Release Batch Mode (`"overlap": false` or Cloud Batch Providers)

```text
IDLE → RECORDING (local PCM only; zero network/typing while held)
     → Release → Drain PCM → Local `ct2vk` UDS (or Ogg/Opus 24kbps HTTPS POST)
     → Optional LLM polish → Verified clipboard write → Focus-guarded paste → IDLE
```

---

## 2. Module Boundaries

| File | Responsibility |
| --- | --- |
| `client.c` | Control UDS (`$XDG_RUNTIME_DIR/ct2vk-dictate.sock`), push-to-talk lifecycle, PipeWire capture, Hyprland focus tracking, verified clipboard delivery, focus-guarded paste. |
| `pipeline.c` / `.h` | Append-only PCM buffer, adaptive noise-floor VAD, energy-valley cut finder (`<=26 s`), background `ct2vk` worker thread, speculative short-speech preview, single-shot global LLM consolidation handoff. |
| `provider_ct2vk.c` | Binary UDS client for `ct2vk serve` (24-byte `CTVK` v1 header + raw 16 kHz PCM16LE → length-prefixed UTF-8 JSON). |
| `postprocess.c` / `.h` | Optional OpenAI-compatible HTTPS LLM text cleanup (punctuation, filler removal, self-correction, cross-segment consolidation) with zero-latency UTF-8 CJK punctuation fallback and length/sanity circuit breaker. |
| `asr_provider.c` / `.h` | Modular provider registry (`ct2vk` local default, plus optional `dashscope` / `volc_flash` batch HTTP adapters), strict config allowlist validation, unified metrics output. |
| `http_post.c` / `.h` | Cancellable `libcurl` HTTP/2 JSON transport with response header extraction, no blind retries or redirects. |
| `audio.c` / `.h` | PCM16LE → Ogg/Opus 24 kbps (`ffmpeg`) + Base64 helper (used only by optional cloud HTTP batch adapters; unused by local `ct2vk`). |
| `events.c` / `.h` | Non-blocking newline-delimited JSON event bus for up to 8 subscribers, live-state replay (`recording`/`transcribing`), and 25 Hz RMS dBFS loudness meter (`-60..-12 dBFS` → `0.0..1.0`). |
| `hud/` | Omarchy / Quickshell QML plugin (`local.dictation`): bottom-center overlay HUD card (`Hud.qml`, `Waveform.qml`) and top-bar 4-bar status mark (`Widget.qml`, `BarIcon.qml`). Pure display — never initiates or cancels dictation. |

---

## 3. HUD & Bar Widget Protocol

```text
Hotkey ──► ct2vk-dictate start/stop ──► Daemon (capture, VAD overlap, ct2vk UDS, paste)
                                          │ control socket: send "subscribe\n"
                                          ▼ (newline-delimited JSON, non-blocking)
                        hud/ (Dictation.qml + Widget.qml) ──► Bottom HUD card + Top-bar mark
```

- **Strict isolation:** Each surface (`Dictation.qml` HUD and each monitor's `Widget.qml` bar mark) holds its own `Link.qml` socket with exponential reconnect backoff (`1 s → 30 s`). Slow or disconnected UI clients are dropped non-blockingly so the UI can never stall audio capture.
- **Privacy & safety by construction:** Transcripts, file paths, credentials, and raw error logs **never** enter the HUD event stream — only fixed state tokens and integers:

| JSON Message | Meaning |
| --- | --- |
| `{"state":"idle"}` | Idle (initial state on subscribe, or daemon shutdown). |
| `{"state":"recording","since":<epoch_ms>,"limit":180,"paste":true\|false}` | Active recording; re-emitted with `paste:false` the moment window focus changes. |
| `{"level":0.0..1.0}` | Recent 40 ms RMS loudness mapped linearly from `-60..-12 dBFS` (25 Hz while recording). |
| `{"state":"transcribing","since":<epoch_ms>}` | Hotkey released; finalizing tail ASR + optional LLM consolidation. |
| `{"state":"done","outcome":"pasted"\|"copied","chars":N}` | Delivered via verified paste, or copied only because focus moved. |
| `{"state":"done","outcome":"empty"\|"ignored"}` | Pure silence / shorter than 100 ms (`< 3200` bytes). |
| `{"state":"error","code":<enum>,"kept":"clipboard"\|"text"\|"recording"\|"none"}` | Failure category (`no-window`, `microphone`, `storage`, `credential`, `encode`, `network`, `timeout`, `provider`, `clipboard`, `paste`, `cancelled`) and what artifact was preserved. |

- **UI invariants:**
  - Every phase has a distinct icon, accent color, and label; red is reserved strictly for active microphone or error.
  - Recording renders the real ~2 s microphone loudness history (dotted line during silence), morphing smoothly into a travelling wave during `transcribing`.
  - The HUD renders on an overlay layer with `WlrKeyboardFocus.None` and an empty input mask (`mask: Region {}`) so it never steals focus or blocks clicks — preserving the daemon's focus-guarded paste target.
  - One-shot outcomes (`done`, `error`) are **not** replayed to late-connecting subscribers and auto-dismiss based on reading need (`pasted` 1.0 s, `ignored` 1.6 s, `empty` 1.8 s, `copied` 3.2 s, `error` 5.0 s). When zero HUD subscribers are connected, actionable outcomes fall back to `notify-send`.

---

## 4. Text Delivery & Failure Safety

1. **Clipboard as both delivery & recovery:** The full transcript is saved to `~/.local/state/ct2vk-dictate/last.txt` and `clipboard.txt`, served by `ct2vk-dictate-clipboard.service` (`wl-copy --foreground`), and polled via `wl-paste` until exact byte equality before pasting.
2. **IME-safe atomic paste:** Only a hex-validated window address enters the compositor paste command — recognized text never flows through simulated keystrokes or IME composition. Normal windows receive `Ctrl+V`; windows tagged `terminal` receive `Ctrl+Shift+V`.
3. **Focus protection:** Any window focus change during recording or transcription automatically demotes delivery to copy-only. The compositor command re-checks active window equality immediately before emitting the paste key event.
4. **Limits & recovery:** 180 s max recording (HUD warns red in final 15 s); `< 100 ms` ignored locally; single active dictation session at a time; raw PCM retained on failure (`~/.local/state/ct2vk-dictate/recordings/`, `umask 0077`). Credentials (only needed for optional LLM post-processing or cloud adapters) stay strictly in mode-`0600` private files and are zeroed with `explicit_bzero` after use.
