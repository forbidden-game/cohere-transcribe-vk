import QtQuick
import qs.Commons

// The moving part of the HUD: one row of bars with two behaviours.
//   live  the microphone's loudness as a history that scrolls right to left,
//         with the newest sound entering at the right edge.
//   busy  a wave travelling through the same bars while the recognizer answers.
// Going from live to busy morphs the recorded shape into the wave, so releasing
// the key reads as "what you said is now being worked on". The live meter is
// information, not decoration, so it keeps moving with animations turned off;
// only the travelling wave stands still then.
Item {
  id: wave

  property string mode: "off"   // "off" | "live" | "busy"
  property real level: 0        // latest loudness from the daemon, 0..1
  property color color: "white"

  readonly property int count: 28
  readonly property int barWidth: Style.space(3)
  readonly property int pitch: barWidth + Style.space(3)
  readonly property int minBar: Math.max(2, Style.space(2))
  // Seconds of sound per bar; the row then shows about the last two seconds.
  readonly property real stepSeconds: 0.07

  // One value more than fits: the last one is the bar sliding in from under
  // the clipped right edge, and it follows `smoothed` until it has entered.
  property var history: blank()
  // The level after meter ballistics: rises at once, falls back slowly.
  property real smoothed: 0
  property real scroll: 0   // 0..1 of the way to the next bar
  property real blend: 0    // 0 shows the history, 1 the travelling wave
  property real travel: 0   // position of the wave, in cycles

  implicitWidth: count * pitch - (pitch - barWidth)
  clip: true

  function blank() {
    var values = []
    for (var i = 0; i <= count; i++) values.push(0)
    return values
  }

  function advance(seconds) {
    // A stalled frame must not fling the row forward.
    var dt = Math.min(seconds, 0.1)
    if (mode === "live") {
      var settle = level > smoothed ? 0.025 : 0.1
      smoothed += (level - smoothed) * (1 - Math.exp(-dt / settle))
      var next = scroll + dt / stepSeconds
      if (next >= 1) {
        var shifted = history.slice(1)
        shifted[count - 1] = smoothed
        shifted.push(0)
        history = shifted
        next -= Math.floor(next)
      }
      scroll = next
    } else if (mode === "busy" && !Style.reduceMotion) {
      travel = (travel + dt * 1.1) % 1
    }
  }

  onModeChanged: {
    if (mode === "live") {
      history = blank()
      smoothed = 0
      scroll = 0
      blend = 0
    }
  }

  // Loudness to bar height. The curve keeps room noise near the floor and lets
  // the dips between words show, so speech reads as speech.
  function liveShape(index) {
    return Math.pow(index === count ? smoothed : history[index], 1.8)
  }

  // A crest moving left to right under a bell envelope, 0..1.
  function crest(index) {
    return 0.5 + 0.5 * Math.sin(2 * Math.PI * (index / 11 - travel))
  }

  function busyShape(index) {
    return 0.12 + 0.6 * Math.sin(Math.PI * (index + 0.5) / count) * crest(index)
  }

  FrameAnimation {
    running: wave.mode !== "off"
    onTriggered: wave.advance(frameTime)
  }

  NumberAnimation {
    target: wave
    property: "blend"
    to: 1
    running: wave.mode === "busy"
    duration: Style.duration(260)
    easing.type: Easing.OutCubic
  }

  Item {
    // The history scrolls; the wave sits still and moves through the bars.
    x: -wave.scroll * wave.pitch * (1 - wave.blend)
    height: parent.height

    Repeater {
      model: wave.count + 1

      Rectangle {
        required property int index
        readonly property real shape: wave.liveShape(index) * (1 - wave.blend) + wave.busyShape(index) * wave.blend
        // Old sound fades out at the left edge, and new sound fades in at the
        // right, instead of being cut by the clip.
        readonly property real liveOpacity: index === wave.count ? wave.scroll
          : Math.max(0, Math.min(1, (index + 1 - wave.scroll) / 6))

        x: index * wave.pitch
        width: wave.barWidth
        // Even heights keep the bar on whole pixels while centered.
        height: Math.max(wave.minBar, 2 * Math.round(wave.height * shape / 2))
        y: Math.round((wave.height - height) / 2)
        radius: Math.min(width / 2, Style.cornerRadius)
        color: wave.color
        opacity: liveOpacity * (1 - wave.blend) + (0.35 + 0.65 * wave.crest(index)) * wave.blend
      }
    }
  }
}
