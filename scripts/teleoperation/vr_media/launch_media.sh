#!/usr/bin/env bash
# Start local media for Wi-Fi or USB, and own only the ADB mappings we create.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
connection="${1:-wifi}"
mode="${2:-camera}"
if [[ "$connection" != usb && "$connection" != wifi ]]; then
    echo "Usage: $0 usb [camera|test] or $0 wifi [camera]" >&2
    exit 2
fi
if [[ "$mode" != camera && "$mode" != test ]]; then
    echo "Usage: $0 usb [camera|test] or $0 wifi [camera]" >&2
    exit 2
fi
python="${XLEVR_MEDIA_PYTHON:-$HOME/.cache/xlevr-media/venv/bin/python}"
transport="${XLEVR_MEDIA_TRANSPORT:-webcodecs}"
encoder="${XLEVR_MEDIA_ENCODER:-auto}"
turn="${XLEVR_TURN_SERVER:-turnserver}"
if [[ "$connection" == wifi && ( "$transport" != webcodecs || "$mode" != camera ) ]]; then
    echo "Wi-Fi uses camera mode with WebCodecs through the XLeVR HTTPS/WSS service" >&2
    exit 2
fi
relay_ip="${XLEVR_RELAY_IP:-}"
if [[ "$transport" == webrtc && -z "$relay_ip" ]]; then
    relay_ip="$(ip -4 -o addr show docker0 2>/dev/null | awk '{split($4,a,"/"); print a[1]; exit}' || true)"
fi
if [[ "$transport" == webrtc && -z "$relay_ip" ]]; then
    echo "Set XLEVR_RELAY_IP to a reachable non-loopback local address" >&2
    exit 1
fi
if [[ "$transport" == webrtc ]]; then command -v "$turn" >/dev/null; fi
"$python" -c 'import aiortc, numpy, av, aiohttp'
if [[ "$connection" == usb ]]; then adb get-state >/dev/null; fi
runtime="$(mktemp -d)"
ports=()
pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    for port in "${ports[@]}"; do adb reverse --remove "tcp:$port" || true; done
    wait || true
    rm -rf "$runtime"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
password="$("$python" -c 'import secrets; print(secrets.token_urlsafe(24))')"
required_ports=()
if [[ "$transport" == webrtc ]]; then required_ports+=(3478); fi
if [[ "$mode" == test ]]; then required_ports+=(8444); else required_ports+=(8443 8442); fi
if [[ "$connection" == usb ]]; then
    for port in "${required_ports[@]}"; do
        if adb reverse --list | awk -v p="tcp:$port" '$2==p && $3==p {found=1} END{exit !found}'; then
            continue
        fi
        adb reverse --no-rebind "tcp:$port" "tcp:$port"
        ports+=("$port")
    done
fi
if [[ "$transport" == webrtc ]]; then
    "$turn" -n --listening-ip=127.0.0.1 --relay-ip="$relay_ip" --listening-port=3478 \
    --min-port=49180 --max-port=49200 --realm=xlevr.local --user="xlevr:$password" \
    --lt-cred-mech --no-tls --no-dtls --no-udp --no-cli --no-tcp-relay \
    --no-multicast-peers --denied-peer-ip=0.0.0.0-255.255.255.255 \
    --allowed-peer-ip="$relay_ip" --pidfile="$runtime/turn.pid" --userdb="$runtime/turn.db" \
    --log-file=stdout --relay-threads=1 &
    pids+=("$!")
fi
flags=()
if [[ "$transport" != webrtc ]]; then flags+=(--no-turn); relay_ip=""; fi
if [[ "$mode" == test ]]; then flags+=(--test); fi
XLEVR_RELAY_IP="$relay_ip" "$python" "$here/server.py" --password "$password" --encoder "$encoder" "${flags[@]}" &
pids+=("$!")
if [[ "$connection" == wifi ]]; then
    echo "Quest URL: https://<host Wi-Fi IP>:8443 (start the XLeVR control service too)"
else
    echo "Quest URL: $([[ "$mode" == test ]] && echo http://localhost:8444 || echo https://localhost:8443)"
fi
wait -n "${pids[@]}"
