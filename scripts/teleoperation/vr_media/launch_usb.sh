#!/usr/bin/env bash
# Compatibility entry point for USB media and ADB forwarding.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$here/launch_media.sh" usb "$@"
