#!/usr/bin/env bash
# Native C push-to-talk dictation frontend (ct2vk-dictate) installer.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
root=$PWD
make test

state_dir="$HOME/.local/state/ct2vk-dictate"
install -d -m 700 "$state_dir"

mkdir -p "$HOME/.local/bin" "$HOME/.config/systemd/user"
install -Dm755 "$root/ct2vk-dictate" "$HOME/.local/bin/ct2vk-dictate"

for name in client clipboard; do
  destination="$HOME/.config/systemd/user/ct2vk-dictate-$name.service"
  if [[ -e $destination ]]; then cp -a "$destination" "$destination.bak.$(date +%s)"; fi
  install -Dm644 "integration/ct2vk-dictate-$name.service" "$destination"
done
systemctl --user daemon-reload

if [[ -f "$state_dir/provider.json" ]]; then
  systemctl --user enable ct2vk-dictate-client.service
  systemctl --user restart ct2vk-dictate-client.service
else
  echo "Copy frontend/examples/ct2vk.example.json to $state_dir/provider.json (and adjust socket path) before starting the service."
fi

# Optional Omarchy / Quickshell plugin (HUD and bar icon). Installed as a copy
# because Omarchy rejects symlinked plugin folders. Reconnects automatically.
if command -v omarchy-shell >/dev/null; then
  plugin="$HOME/.config/omarchy/plugins/local.dictation"
  omarchy plugin validate "$root/hud"
  plugin_changed=0
  if ! diff -rq "$root/hud" "$plugin" >/dev/null 2>&1; then
    plugin_changed=1
    rm -rf -- "$plugin"
    mkdir -p "$(dirname "$plugin")"
    cp -r "$root/hud" "$plugin"
  fi
  omarchy-shell shell rescanPlugins >/dev/null
  for _ in {1..50}; do
    omarchy-shell shell listPlugins | jq -e 'any(.[]; .id == "local.dictation")' >/dev/null && break
    sleep 0.1
  done
  if jq -e '[.bar.layout[]?[]? | (.id? // .)] | index("local.dictation")' \
       "$HOME/.config/omarchy/shell.json" >/dev/null 2>&1; then
    omarchy plugin enable local.dictation
  else
    omarchy plugin enable local.dictation --before omarchy.audio || omarchy plugin enable local.dictation
  fi
  if (( plugin_changed )); then
    omarchy restart shell
  fi
else
  echo "Omarchy shell not found: HUD plugin not installed (fallback desktop notifications enabled)."
fi
echo "ct2vk-dictate installed. See $root/README.md for configuration and keybindings."
