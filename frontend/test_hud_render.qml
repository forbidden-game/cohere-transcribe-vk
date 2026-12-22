import QtQuick
import QtQuick.Window
import Quickshell
import qs.Commons as Commons
import "hud"

// Offscreen harness for the dictation HUD and bar mark, run by
// test_hud_render.py. It feeds the real components the same status lines the
// daemon sends, renders every phase side by side into one image, and checks
// their behaviour. Nothing is mapped on the desktop: the platform is Qt's
// offscreen one, and the only daemon is the test's own stand-in.
ShellRoot {
  id: harness

  readonly property string output: Quickshell.env("HUD_RENDER_OUTPUT")
  property double started: 0
  property var checks: ({})

  function line(message) { return JSON.stringify(message) }
  function recording(agoMs, paste) {
    return line({ state: "recording", since: Date.now() - agoMs, limit: 180, paste: paste })
  }
  // A plausible voice: syllables whose loudness drifts over a phrase.
  function voice(seconds) {
    var syllable = 0.5 + 0.5 * Math.sin(2 * Math.PI * 3.7 * seconds)
    return 0.28 + 0.62 * syllable * (0.55 + 0.45 * Math.sin(2 * Math.PI * 0.9 * seconds + 1))
  }

  // Each scene: caption, whether a voice is heard, and lines due at a time.
  readonly property var scenes: [
    { caption: "recording", voice: true, steps: [[0, function() { return harness.recording(7000, true) }]] },
    { caption: "recording, silence", voice: false, steps: [[0, function() { return harness.recording(3000, true) }]] },
    { caption: "recording, focus lost", voice: true, steps: [[0, function() { return harness.recording(12000, true) }],
                                                             [1500, function() { return harness.recording(13500, false) }]] },
    { caption: "recording, near limit", voice: true, steps: [[0, function() { return harness.recording(169000, true) }]] },
    { caption: "transcribing", voice: true, steps: [[0, function() { return harness.recording(5000, true) }],
        [2200, function() { return harness.line({ state: "transcribing", since: Date.now() - 2000 }) }]] },
    { caption: "pasted", voice: false, steps: [[2500, function() { return harness.line({ state: "done", outcome: "pasted", chars: 42 }) }]] },
    { caption: "copied", voice: false, steps: [[2500, function() { return harness.line({ state: "done", outcome: "copied", chars: 42 }) }]] },
    { caption: "empty", voice: false, steps: [[2500, function() { return harness.line({ state: "done", outcome: "empty" }) }]] },
    { caption: "ignored", voice: false, steps: [[2500, function() { return harness.line({ state: "done", outcome: "ignored" }) }]] },
    { caption: "error: network", voice: false, steps: [[2500, function() { return harness.line({ state: "error", code: "network", kept: "recording" }) }]] },
    { caption: "error: paste", voice: false, steps: [[2500, function() { return harness.line({ state: "error", code: "paste", kept: "clipboard" }) }]] },
    { caption: "error: no window", voice: false, steps: [[2500, function() { return harness.line({ state: "error", code: "no-window", kept: "none" }) }]] }
  ]


  // The bar mark, scripted the same way. The stand-in daemon tells every
  // subscriber it is transcribing, so each scene first states its own phase.
  readonly property var barScenes: [
    { caption: "offline", online: false, voice: false, steps: [[400, function() { return harness.line({ state: "idle" }) }]] },
    { caption: "idle", online: true, voice: false, steps: [[400, function() { return harness.line({ state: "idle" }) }]] },
    // A held note rather than speech, so the still never lands between syllables.
    { caption: "recording", online: true, voice: 0.85, steps: [[400, function() { return harness.recording(0, true) }]] },
    { caption: "silence", online: true, voice: false, steps: [[400, function() { return harness.recording(0, true) }]] },
    { caption: "transcribing", online: true, voice: false, steps: [[400, function() { return harness.line({ state: "transcribing", since: Date.now() }) }]] }
  ]

  // Send a scene's due lines to its component, and a voice while it records.
  function drive(scene, target, elapsed) {
    var steps = scene.modelData.steps
    while (scene.sent < steps.length && steps[scene.sent][0] <= elapsed) {
      target.receive(steps[scene.sent][1]())
      scene.sent++
    }
    if (target.phase !== "recording") return
    var heard = scene.modelData.voice
    target.receive(line({ level: heard === true ? voice(elapsed / 1000) : (heard || 0.02) }))
  }

  // Left alone with the stand-in daemon: proves the subscription end to end.
  Widget { id: wired; visible: false }
  // Behaviour checks on a card that is never drawn, in step with the scenes.
  Hud { id: probe; visible: false }

  function probeEarly() {
    probe.receive("<img src=\"https://example.invalid/x\">")
    probe.receive(line({ state: "done", outcome: "<b>pasted</b>" }))
    probe.receive(line({ state: "idle" }))
    checks.garbageIgnored = !probe.open && !probe.wanted

    probe.receive(recording(0, true))
    probe.receive(line({ level: 7 }))
    checks.recordingOpens = probe.open && probe.wanted && probe.phase === "recording"
    checks.levelClamped = probe.level === 1
    probe.receive(line({ state: "idle" }))
    checks.idleEndsLivePhase = !probe.open && probe.wanted

    probe.receive(line({ state: "error", code: "<i>x</i>", kept: "/etc/passwd" }))
    checks.unknownErrorIsGeneric = probe.view.code === "unknown" && probe.view.kept === ""
      && probe.label.indexOf("<") === -1 && probe.detail === ""

    probe.receive(line({ state: "done", outcome: "pasted", chars: 3 }))
    probe.receive(line({ level: 0.9 }))
    probe.receive(line({ state: "idle" }))
    checks.resultSurvivesIdle = probe.open && probe.phase === "pasted" && probe.level === 0
  }

  function probeLate() {
    // The paste result was shown at t=0 for one second.
    checks.resultDismissesItself = !probe.open && !probe.wanted
    probe.receive(recording(0, true))
    probe.connectionLost()
    checks.lostDaemonEndsLivePhase = !probe.open
  }

  Window {
    id: window
    width: 760
    height: column.height + 32
    visible: true
    color: "black"

    // The fonts the shell draws with. Wayland resolves the `monospace` alias
    // through fontconfig; the offscreen platform needs the family by name.
    Binding {
      target: Commons.Style
      property: "fontFamily"
      value: Commons.Style.resolvedFontFamily
    }

    // Stands in for a desktop behind the translucent card.
    Rectangle {
      anchors.fill: parent
      gradient: Gradient {
        orientation: Gradient.Horizontal
        GradientStop { position: 0; color: Qt.darker(Commons.Color.background, 1.6) }
        GradientStop { position: 1; color: Qt.darker(Commons.Color.accent, 1.8) }
      }
    }

    Column {
      id: column
      y: 16
      width: parent.width

      Repeater {
        id: stage
        model: harness.scenes

        Item {
          required property var modelData
          property int sent: 0
          property alias hud: hud
          width: column.width
          height: hud.implicitHeight + 20

          Text {
            x: 20
            anchors.verticalCenter: parent.verticalCenter
            textFormat: Text.PlainText
            text: parent.modelData.caption
            color: Commons.Color.foreground
            opacity: 0.5
            font.family: Commons.Style.font.family
            font.pixelSize: Commons.Style.font.bodySmall
          }

          Hud {
            id: hud
            x: 250
            anchors.verticalCenter: parent.verticalCenter
          }
        }
      }

      // The bar mark at its real size on a strip of bar, then enlarged to
      // judge the drawing.
      Item {
        width: column.width
        height: strip.height + zoom.height + 44

        Text {
          x: 20
          y: strip.y + (strip.height - height) / 2
          textFormat: Text.PlainText
          text: "bar"
          color: Commons.Color.foreground
          opacity: 0.5
          font.family: Commons.Style.font.family
          font.pixelSize: Commons.Style.font.bodySmall
        }

        Rectangle {
          id: strip
          x: 250
          y: 12
          width: marks.width + 16
          height: Commons.Style.bar.sizeHorizontal
          color: Commons.Color.bar.background

          Row {
            id: marks
            x: 8

            Repeater {
              id: barStage
              model: harness.barScenes

              Widget {
                required property var modelData
                property int sent: 0
                online: modelData.online
              }
            }
          }
        }

        Row {
          id: zoom
          x: 110
          y: strip.y + strip.height + 16
          spacing: 12

          Repeater {
            id: zoomStage
            model: harness.barScenes

            Rectangle {
              required property var modelData
              property int sent: 0
              property alias widget: enlarged
              width: enlarged.width * 4
              height: enlarged.height * 4 + 18
              color: "transparent"

              Rectangle {
                width: parent.width
                height: enlarged.height * 4
                color: Commons.Color.bar.background
              }

              Widget {
                id: enlarged
                transformOrigin: Item.TopLeft
                scale: 4
                online: parent.modelData.online
              }

              Text {
                anchors.bottom: parent.bottom
                anchors.horizontalCenter: parent.horizontalCenter
                textFormat: Text.PlainText
                text: parent.modelData.caption
                color: Commons.Color.foreground
                opacity: 0.5
                font.family: Commons.Style.font.family
                font.pixelSize: Commons.Style.font.bodySmall
              }
            }
          }
        }
      }
    }

    Timer {
      interval: 20
      repeat: true
      running: true
      triggeredOnStart: true
      onTriggered: {
        if (harness.started === 0) {
          harness.started = Date.now()
          harness.probeEarly()
        }
        var elapsed = Date.now() - harness.started
        for (var i = 0; i < stage.count; i++) harness.drive(stage.itemAt(i), stage.itemAt(i).hud, elapsed)
        for (var b = 0; b < barStage.count; b++) harness.drive(barStage.itemAt(b), barStage.itemAt(b), elapsed)
        for (var z = 0; z < zoomStage.count; z++) harness.drive(zoomStage.itemAt(z), zoomStage.itemAt(z).widget, elapsed)
        if (elapsed >= 2900) {
          running = false
          harness.probeLate()
          var opened = 0
          for (var j = 0; j < stage.count; j++) opened += stage.itemAt(j).hud.open ? 1 : 0
          harness.checks.everySceneOpen = opened === stage.count
          harness.checks.barFollowsDaemon = wired.online && wired.phase === "transcribing"
          var offline = barStage.itemAt(0), recording = barStage.itemAt(2)
          harness.checks.barPhases = !offline.online && offline.phase === "idle"
            && barStage.itemAt(1).phase === "idle" && recording.phase === "recording" && recording.level > 0
            && barStage.itemAt(4).phase === "transcribing"
          window.contentItem.grabToImage(function(result) {
            harness.checks.saved = result.saveToFile(harness.output)
            console.log("HUD_RENDER " + JSON.stringify(harness.checks))
            Qt.quit()
          })
        }
      }
    }
  }
}
