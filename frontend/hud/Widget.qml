import QtQuick
import qs.Commons
import qs.Commons as Commons
import qs.Ui
import "Model.js" as Model

// Dictation in the bar: says at a glance whether dictation is available and
// what it is doing, without waiting for the HUD.
//
//   offline       dimmed mark; click starts the daemon
//   idle          the mark at rest; click copies the last result again
//   recording     the bar's attention colour, bars following the voice
//   transcribing  a wave running through the bars
//
// Results and errors belong to the HUD; here they simply return to rest. Like
// the HUD this only reads the daemon's stream. Its two clicks run existing
// commands and never start or stop a recording.
BarWidget {
  id: root
  moduleName: "local.dictation"

  property string phase: "idle"   // "idle" | "recording" | "transcribing"
  property real level: 0
  property bool online: daemon.connected

  implicitWidth: button.implicitWidth
  implicitHeight: button.implicitHeight

  // Feed one line of the daemon's status stream.
  function receive(text) {
    var next = Model.parse(String(text))
    if (!next) return
    if (next.level !== undefined) {
      if (phase === "recording") level = next.level
      return
    }
    phase = Model.isLive(next.phase) ? next.phase : "idle"
    if (phase !== "recording") level = 0
  }

  // An OSD confirms a click, as it does for the bar's other one-shot actions.
  function osd(phaseGlyph, message) {
    return "omarchy-shell osd show "
      + Util.shellQuote(JSON.stringify({ icon: Model.glyph(phaseGlyph), message: message }))
  }

  function press() {
    if (!root.bar) return
    if (!root.online) {
      root.bar.run("systemctl --user start ct2vk-dictate-client.service")
      return
    }
    root.bar.run("\"$HOME/.local/bin/ct2vk-dictate\" copy >/dev/null 2>&1 && "
      + osd("copied", strings.t("bar.copied")) + " || " + osd("error", strings.t("bar.nothing")))
  }

  onOnlineChanged: {
    // The daemon went away: a live phase can no longer be trusted.
    if (!online) receive("{\"state\":\"idle\"}")
  }

  Commons.Translations {
    id: strings
    directory: Qt.resolvedUrl("i18n")
  }

  Link {
    id: daemon
    onLine: function(text) { root.receive(text) }
  }

  BarIconButton {
    id: button
    anchors.fill: parent
    bar: root.bar
    active: root.phase === "recording"
    dimmed: !root.online
    tooltipText: strings.t(!root.online ? "bar.offline" : "bar." + root.phase)
    iconComponent: Component {
      BarIcon {
        phase: root.phase
        level: root.level
        tint: button.active ? button.activeColor : button.foreground
      }
    }
    onPressed: root.press()
  }
}
