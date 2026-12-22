import QtQuick
import Quickshell
import Quickshell.Io

// One subscription to the dictation daemon's status stream. Each surface that
// shows dictation state (the HUD, every bar's widget) holds its own: the daemon
// is the single source of truth, so the surfaces need no shared state between
// them and each survives the others being reloaded.
Item {
  id: link

  readonly property bool connected: socket.connected
  // One JSON object per line, exactly as the daemon wrote it.
  signal line(string text)

  Socket {
    id: socket
    path: Quickshell.env("XDG_RUNTIME_DIR") + "/ct2vk-dictate.sock"
    connected: true
    parser: SplitParser {
      onRead: function(text) { link.line(text) }
    }
    onConnectionStateChanged: {
      if (!connected) return
      retry.interval = 1000
      write("subscribe\n")
      flush()
    }
  }

  // The daemon may start after the shell, or restart under it. A failed
  // attempt leaves the socket disconnected without a signal to react to, so
  // poll, backing off to twice a minute while the daemon stays away.
  Timer {
    id: retry
    interval: 1000
    repeat: true
    running: !socket.connected
    onTriggered: {
      interval = Math.min(interval * 2, 30000)
      socket.connected = false
      socket.connected = true
    }
  }
}
