import QtQuick
import Quickshell
import Quickshell.Wayland
import qs.Commons
import qs.Ui

// Dictation HUD for the push-to-talk daemon (ct2vk-dictate). The daemon owns the
// microphone, the upload and the paste; this plugin only draws the status lines
// it streams over its control socket. Nothing here can start, stop or alter a
// recording, and the surface never takes focus or input, because the daemon
// pastes into whichever window had focus when the key went down.
Item {
  id: root

  Link {
    id: daemon
    onLine: function(text) { hud.receive(text) }
    onConnectedChanged: if (!connected) hud.connectionLost()
  }

  ShellIpc {
    target: "dictation"
    function state(): string {
      return JSON.stringify({ connected: daemon.connected, phase: hud.open ? hud.phase : "hidden" })
    }
  }

  OverlayWindow {
    shown: hud.wanted
    shownKeyboardFocus: WlrKeyboardFocus.None
    // Hyprland matches Omarchy's layer rules by namespace. Sharing the OSD's
    // gives this card the same treatment (no compositor animation, glassy blur
    // when that toggle is on) without touching the user's Hyprland config.
    WlrLayershell.namespace: "omarchy-osd"
    // Visual only: an empty input region lets every click through.
    mask: Region {}

    Hud {
      id: hud
      anchors.horizontalCenter: parent.horizontalCenter
      anchors.bottom: parent.bottom
      anchors.bottomMargin: Style.space(67)
    }
  }
}
