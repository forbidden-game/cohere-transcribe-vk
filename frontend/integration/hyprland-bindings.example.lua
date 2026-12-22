-- Example Hyprland (Omarchy Lua config) hold-to-dictate binding.
-- Pair with integration/asr-keyboard.xkb (maps physical Right Alt -> non-modifier F13)
-- so holding Right Alt never triggers Alt+key shortcuts in the focused app.

hl.unbind("ALT + Alt_R")
hl.unbind("F13")
o.bind_hold("F13",
  "ct2vk-dictate: start recording",
  os.getenv("HOME") .. "/.local/bin/ct2vk-dictate start",
  "ct2vk-dictate: finish and paste transcript",
  os.getenv("HOME") .. "/.local/bin/ct2vk-dictate stop")
