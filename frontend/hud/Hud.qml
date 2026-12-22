import QtQuick
import qs.Commons
import qs.Commons as Commons
import qs.Ui
import "Model.js" as Model

// The dictation card. One row answers "what is it doing right now":
//
//   recording     red microphone, live waveform, "Listening", running clock
//   transcribing  spinner, travelling wave, "Transcribing", seconds waited
//   pasted        check, "Inserted", character count           (flashes)
//   copied        copy glyph, "Copied", why it was not pasted  (stays to be read)
//   empty         muted microphone, "No speech heard"
//   ignored       keyboard, "Too short", how to hold the key
//   error         red border and alert, what failed, what was kept
//
// Every phase has its own glyph, colour and words, so none can be mistaken for
// another, and all text is the plugin's own: the daemon only sends known words
// and numbers (see Model.parse). The card shares the OSD's geometry and tokens
// so it reads as part of the shell.
Item {
  id: hud

  // The last view worth drawing. It stays while the card fades out, so the
  // exit shows the result rather than an emptied card.
  property var view: Model.hidden()
  property bool open: false
  // True while the card needs a surface: from the first event until the exit
  // fade is over. The owner maps and unmaps its window on this.
  property bool wanted: false
  // Set when a view replaces another on an open card. Only then do size and
  // position animate; a fresh card appears already in its final shape.
  property bool morph: false
  property real level: 0
  property real now: 0

  readonly property string phase: view.phase
  readonly property bool live: Model.isLive(phase)
  readonly property bool urgentDetail: Model.nearLimit(view, now)

  readonly property string label: {
    if (phase === "hidden") return ""
    return strings.t(phase === "error" ? "error." + view.code : "phase." + phase)
  }
  readonly property string detail: {
    if (phase === "recording") {
      var time = Model.clock(Model.elapsed(view, now))
      if (urgentDetail) time += " / " + Model.clock(view.limit)
      return view.paste ? time : time + " · " + strings.t("detail.copyOnly")
    }
    if (phase === "transcribing") return Model.clock(Model.elapsed(view, now))
    if (phase === "pasted" && view.chars > 0)
      return strings.tn("detail.chars", view.chars).arg(Commons.I18n.formatNumber(view.chars))
    if (phase === "copied" || phase === "ignored") return strings.t("detail." + phase)
    if (phase === "error" && view.kept !== "") return strings.t("kept." + view.kept)
    return ""
  }

  readonly property color textColor: Commons.Color.popups.text
  readonly property color quietColor: Util.alpha(textColor, 0.6)
  readonly property color glyphColor: {
    var tone = Model.tone(phase)
    if (tone === "urgent") return Commons.Color.urgent
    if (tone === "accent") return Commons.Color.accent
    return tone === "muted" ? quietColor : textColor
  }

  // Measured like the OSD: fixed columns plus the text, so the card keeps the
  // same padding on every side whatever the phase says.
  readonly property int pad: Style.space(16)
  readonly property int gap: Style.space(14)
  readonly property int rowHeight: 2 * Math.round(Style.font.displayLarge / 2)
  readonly property int iconBox: Style.space(24)
  readonly property int textX: iconBox + gap + (live ? wave.width + gap : 0)
  readonly property int contentWidth: textX + Math.ceil(words.width)

  implicitWidth: card.width
  implicitHeight: card.height

  // Feed one line of the daemon's status stream.
  function receive(line) {
    var next = Model.parse(String(line))
    if (!next) return
    if (next.level !== undefined) {
      if (open && phase === "recording") level = next.level
      return
    }
    if (next.phase === "hidden") {
      // Idle only ends a live phase, as when the daemon restarts mid-recording.
      // A result is already on its own timer and stays to be read.
      if (open && live) dismiss()
      return
    }
    morph = open
    now = Date.now()
    if (next.phase !== "recording") level = 0
    view = next
    open = true
    wanted = true
    exitTimer.stop()
    holdTimer.stop()
    if (Model.holdMs(next.phase) > 0) {
      holdTimer.interval = Model.holdMs(next.phase)
      holdTimer.start()
    }
  }

  // The daemon went away: a live phase can no longer be trusted.
  function connectionLost() {
    if (open && live) dismiss()
  }

  function dismiss() {
    open = false
    holdTimer.stop()
    exitTimer.restart()
  }

  Commons.Translations {
    id: strings
    directory: Qt.resolvedUrl("i18n")
  }

  Timer {
    id: holdTimer
    onTriggered: hud.dismiss()
  }

  Timer {
    id: exitTimer
    // The exit fade, plus a frame so the last one is drawn before unmapping.
    interval: Style.duration(120) + 30
    onTriggered: if (!hud.open) hud.wanted = false
  }

  Timer {
    interval: 200
    repeat: true
    running: hud.open && hud.live
    onTriggered: hud.now = Date.now()
  }

  BorderSurface {
    id: card

    readonly property int stroke: Math.max(1, Style.space(2))

    width: borderLeft + hud.pad + hud.contentWidth + hud.pad + borderRight
    height: borderTop + hud.pad + hud.rowHeight + hud.pad + borderBottom
    color: Util.alpha(Commons.Color.background, 0.97)
    borderSpec: hud.phase === "error"
      ? Border.flat(Commons.Color.urgent, stroke)
      : Border.surfaceSpec("popups", "border", Commons.Color.popups.border, stroke)
    radius: Style.cornerRadius
    clip: true
    transformOrigin: Item.Bottom
    opacity: hud.open ? 1 : 0
    scale: hud.open ? 1 : 0.97

    Behavior on opacity {
      NumberAnimation { duration: Style.duration(hud.open ? 160 : 120); easing.type: Easing.OutCubic }
    }
    Behavior on scale {
      NumberAnimation { duration: Style.duration(hud.open ? 160 : 120); easing.type: Easing.Bezier; easing.bezierCurve: Style.easeOut }
    }
    Behavior on width {
      enabled: hud.morph
      NumberAnimation { duration: Style.duration(200); easing.type: Easing.Bezier; easing.bezierCurve: Style.easeOut }
    }

    Item {
      id: row
      x: card.borderLeft + hud.pad
      y: card.borderTop + hud.pad
      width: hud.contentWidth
      height: hud.rowHeight

      // The voice, felt at the microphone itself: a disc that swells with the
      // level the waveform is drawing.
      Rectangle {
        anchors.centerIn: icon
        width: hud.iconBox
        height: width
        radius: width / 2
        color: Util.alpha(Commons.Color.urgent, 0.22)
        visible: hud.phase === "recording"
        scale: 0.85 + 0.6 * wave.smoothed
      }

      OpticalGlyph {
        id: icon
        width: hud.iconBox
        height: hud.iconBox
        anchors.verticalCenter: parent.verticalCenter
        paintedSize: Style.space(20)
        fontSize: Style.font.displayLarge
        text: Model.glyph(hud.phase)
        color: hud.glyphColor

        // A spinner is the one constant motion here, so it turns linearly.
        RotationAnimation on rotation {
          running: hud.open && hud.phase === "transcribing" && !Style.reduceMotion
          from: 0
          to: 360
          duration: 900
          loops: Animation.Infinite
          onRunningChanged: if (!running) icon.rotation = 0
        }
      }

      Waveform {
        id: wave
        x: hud.iconBox + hud.gap
        height: parent.height
        mode: !hud.open ? "off" : hud.phase === "recording" ? "live" : hud.phase === "transcribing" ? "busy" : "off"
        level: hud.level
        color: Commons.Color.accent
        opacity: hud.live ? 1 : 0

        Behavior on opacity {
          enabled: hud.morph
          NumberAnimation { duration: Style.duration(120); easing.type: Easing.OutCubic }
        }
      }

      Row {
        id: words
        x: hud.textX
        anchors.verticalCenter: parent.verticalCenter
        spacing: Style.space(10)

        Behavior on x {
          enabled: hud.morph
          NumberAnimation { duration: Style.duration(200); easing.type: Easing.Bezier; easing.bezierCurve: Style.easeOut }
        }

        Text {
          textFormat: Text.PlainText
          text: hud.label
          color: hud.phase === "error" ? Commons.Color.urgent : hud.textColor
          font.family: Style.font.family
          font.bold: true
          font.pixelSize: Style.font.title
        }

        Text {
          textFormat: Text.PlainText
          visible: text !== ""
          text: hud.detail
          color: hud.urgentDetail ? Commons.Color.urgent : hud.quietColor
          font.family: Style.font.family
          font.pixelSize: Style.font.title
        }
      }
    }
  }
}
