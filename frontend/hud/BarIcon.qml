import QtQuick
import qs.Commons

// The dictation mark for the bar: four bars of a voice waveform, the HUD's
// waveform in miniature. At rest it is a fixed silhouette; while recording the
// bars follow the microphone, and while the recognizer answers a wave runs
// through them, so the bar tells the same story as the card.
//
// The root is a box of fixed size on purpose. The bar scales an icon to its
// painted bounds, and bars that change height would otherwise change the scale
// of the whole mark on every frame.
Rectangle {
  id: icon

  property string phase: "idle"   // "idle" | "recording" | "transcribing"
  property real level: 0          // latest loudness from the daemon, 0..1
  property color tint: "white"

  // Artwork grid, in the bar's default icon pixels: 2px bars, 1px apart. The
  // width is odd because the bar's icon slot is; an odd mark lands on whole
  // pixels there instead of between them.
  readonly property int barWidth: 2
  readonly property int pitch: 3
  // The silhouette at rest, as fractions of the height.
  readonly property var rest: [0.5, 1, 0.33, 0.67]
  // Each bar sways at its own pace while recording, so the mark looks spoken
  // rather than pumped as one block. Cycles per second.
  readonly property var sway: [2.3, 3.1, 2.7, 3.6]

  property real smoothed: 0   // level after meter ballistics, as in the HUD
  property real clock: 0      // seconds of animation in the current phase

  width: 11
  height: 12
  color: "transparent"

  function shape(index) {
    if (phase === "recording") {
      // The swing stays shallow enough that a loud voice never drops a bar to
      // the dot that means silence.
      var swing = Style.reduceMotion ? 1 : 0.7 + 0.3 * Math.sin(2 * Math.PI * (clock * sway[index] + index * 0.31))
      return Math.pow(smoothed, 1.5) * swing
    }
    if (phase === "transcribing" && !Style.reduceMotion)
      return 0.25 + 0.75 * (0.5 + 0.5 * Math.sin(2 * Math.PI * (clock * 1.1 - index / 4)))
    return rest[index]
  }

  onPhaseChanged: {
    clock = 0
    smoothed = 0
  }

  FrameAnimation {
    running: icon.phase !== "idle"
    onTriggered: {
      var dt = Math.min(frameTime, 0.1)
      var settle = icon.level > icon.smoothed ? 0.025 : 0.1
      icon.smoothed += (icon.level - icon.smoothed) * (1 - Math.exp(-dt / settle))
      icon.clock += dt
    }
  }

  Repeater {
    model: icon.rest.length

    Rectangle {
      required property int index

      x: index * icon.pitch
      width: icon.barWidth
      // Even heights keep a centered bar on whole pixels.
      height: Math.max(2, 2 * Math.round(icon.height * icon.shape(index) / 2))
      y: (icon.height - height) / 2
      radius: width / 2
      color: icon.tint

      // Live phases set the height every frame; only the return to rest eases.
      Behavior on height {
        enabled: icon.phase === "idle"
        NumberAnimation { duration: Style.duration(160); easing.type: Easing.OutCubic }
      }
    }
  }
}
