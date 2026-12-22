// Pure logic for the dictation HUD: validates the daemon's status lines and
// decides how each phase is presented. No QML types and no state.

// What the HUD shows. "recording" and "transcribing" are live: they last as long
// as the daemon says. The rest are results, shown for holdMs() and then dismissed.
var RESULT_PHASES = ["pasted", "copied", "empty", "ignored"]
var ERROR_CODES = ["no-window", "microphone", "storage", "credential", "encode",
  "network", "timeout", "provider", "clipboard", "paste"]
var KEPT = ["clipboard", "text", "recording"]

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value))
}

function wholeNumber(value, max) {
  var n = Number(value)
  return isFinite(n) && n > 0 ? Math.min(Math.floor(n), max) : 0
}

function hidden() {
  return { phase: "hidden", since: 0, limit: 0, paste: true, chars: 0, code: "", kept: "" }
}

// One line from the daemon becomes { level } for a meter update, a view for a
// state change, or null when it is not a message this HUD understands. The
// stream is local, but nothing from it reaches the screen unvalidated: every
// field is a bounded number or one of the known words above.
function parse(line) {
  if (typeof line !== "string" || line.length === 0 || line.length > 512) return null
  var message
  try {
    message = JSON.parse(line)
  } catch (e) {
    return null
  }
  if (!message || typeof message !== "object" || Array.isArray(message)) return null
  if (typeof message.level === "number" && isFinite(message.level))
    return { level: clamp(message.level, 0, 1) }

  var view = hidden()
  if (message.state === "idle") return view
  if (message.state === "recording") {
    view.phase = "recording"
    view.since = wholeNumber(message.since, 1e15)
    view.limit = wholeNumber(message.limit, 3600)
    view.paste = message.paste !== false
    return view
  }
  if (message.state === "transcribing") {
    view.phase = "transcribing"
    view.since = wholeNumber(message.since, 1e15)
    return view
  }
  if (message.state === "done" && RESULT_PHASES.indexOf(message.outcome) !== -1) {
    view.phase = message.outcome
    view.chars = wholeNumber(message.chars, 1e6)
    return view
  }
  if (message.state === "error") {
    view.phase = "error"
    view.code = ERROR_CODES.indexOf(message.code) !== -1 ? message.code : "unknown"
    view.kept = KEPT.indexOf(message.kept) !== -1 ? message.kept : ""
    return view
  }
  return null
}

function isLive(phase) {
  return phase === "recording" || phase === "transcribing"
}

// How long a result stays up. A paste confirms itself in the target window, so
// it only flashes; anything asking the user to act or read stays longer.
function holdMs(phase) {
  if (phase === "pasted") return 1000
  if (phase === "ignored") return 1600
  if (phase === "empty") return 1800
  if (phase === "copied") return 3200
  if (phase === "error") return 5000
  return 0
}

// Material Design glyphs from the Nerd Font the shell already draws with.
function glyph(phase) {
  if (phase === "recording") return String.fromCodePoint(0xF036C)    // microphone
  if (phase === "transcribing") return String.fromCodePoint(0xF0772) // loading
  if (phase === "pasted") return String.fromCodePoint(0xF012C)       // check
  if (phase === "copied") return String.fromCodePoint(0xF018F)       // content-copy
  if (phase === "empty") return String.fromCodePoint(0xF036D)        // microphone-off
  if (phase === "ignored") return String.fromCodePoint(0xF030C)      // keyboard
  if (phase === "error") return String.fromCodePoint(0xF0026)        // alert
  return ""
}

// Palette role of the glyph: red means the microphone is open or something
// failed, accent means progress or success, muted means nothing happened.
function tone(phase) {
  if (phase === "recording" || phase === "error") return "urgent"
  if (phase === "transcribing" || phase === "pasted") return "accent"
  if (phase === "empty" || phase === "ignored") return "muted"
  return "text"
}

// The daemon stops recording by itself at the limit; warn for the last seconds.
function nearLimit(view, nowMs) {
  return view.phase === "recording" && view.limit > 0 && view.limit - elapsed(view, nowMs) <= 15
}

function elapsed(view, nowMs) {
  return view.since > 0 ? Math.max(0, Math.floor((nowMs - view.since) / 1000)) : 0
}

function clock(seconds) {
  var s = Math.max(0, Math.floor(seconds))
  var rest = s % 60
  return Math.floor(s / 60) + ":" + (rest < 10 ? "0" : "") + rest
}
