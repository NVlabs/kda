#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Run one client window against a local SGLang server. See README.md.
set -euo pipefail
gpu=${1:?GPU}; port=${2:?PORT}; out=${3:?OUTDIR}; pass=${4:?profile|served|eager}; client=${5:?CLIENT_CMD}; shift 5
export PORT="$port"
url="http://127.0.0.1:$port"
mkdir -p -m 700 "$out"
# Check the port before trusting /health. Keep the per-run key out of argv.
admin=$(python - <<'PY'
import os, secrets, socket
with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", int(os.environ["PORT"])))
print(secrets.token_urlsafe(32))
PY
)
window="$out/.window"
case "$pass" in
    profile) mkdir -m 700 "$out/trace" ;;
    served|eager) : "${KCAP_SPEC:?set KCAP_SPEC}"; rm -f "$window" ;;
    *) echo "Expected profile, served or eager" >&2; exit 2 ;;
esac

(
    export CUDA_VISIBLE_DEVICES="$gpu" SGLANG_ADMIN_API_KEY="$admin"
    extra=()
    if [[ $pass == profile ]]; then
        unset KCAP_SPEC
    else
        here=$(cd "$(dirname "$0")" && pwd)
        cap=$(cd "$here/../.." && pwd)
        export PYTHONPATH="$cap:$here${PYTHONPATH:+:$PYTHONPATH}" KCAP_DIR="$out" KCAP_WINDOW="$window" KCAP_DUMP=0
        if [[ $pass == eager ]]; then
            export KCAP_DUMP=1
            read -ra extra <<< "${EAGER_FLAGS:---disable-decode-cuda-graph --disable-prefill-cuda-graph}"
        fi
    fi
    exec setsid python -m sglang.launch_server --host 127.0.0.1 --port "$port" "$@" "${extra[@]}"
) >"$out/server.log" 2>&1 &
pid=$!
stop() {
    trap '' INT TERM HUP
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for _ in {1..60}; do kill -0 -- "-$pid" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    for _ in {1..10}; do kill -0 -- "-$pid" 2>/dev/null || return 0; sleep 1; done
    echo "Server process group $pid did not exit" >&2
    exit 1
}
trap stop EXIT
trap 'exit 130' INT TERM HUP
unset KCAP_SPEC KCAP_DIR KCAP_WINDOW KCAP_DUMP SGLANG_ADMIN_API_KEY
until curl -qfs --noproxy '*' --max-time 5 "$url/health" >/dev/null; do
    kill -0 "$pid" 2>/dev/null || { echo "server died: $out/server.log" >&2; exit 1; }
    (( SECONDS < ${HEALTH_TIMEOUT:-2400} )) || { echo "no /health" >&2; exit 1; }
    sleep 5
done
[[ -z ${WARMUP_CMD:-} ]] || bash -c "$WARMUP_CMD" >"$out/warmup.log" 2>&1

profile() {
    printf 'Authorization: Bearer %s\n' "$admin" |
        curl -qfsS --noproxy '*' --max-time 300 -H @- -H 'Content-Type: application/json' \
            --data "$2" "$url/$1" >/dev/null
}
if [[ $pass == profile ]]; then
    body=$(python - "$(realpath "$out/trace")" <<'PY'
import json, sys
print(json.dumps(dict(output_dir=sys.argv[1], activities=["CPU", "GPU"],
                      detailed_annotations=True, with_stack=False, record_shapes=False)))
PY
)
    profile start_profile "$body"
else
    touch "$window"
fi
w0=$(date +%s.%N)
rc=0
bash -c "$client" >"$out/client.log" 2>&1 || rc=$?
w1=$(date +%s.%N)
if [[ $pass == profile ]]; then
    profile stop_profile '{}'
    compgen -G "$out/trace/*.trace.json*" >/dev/null || { echo "missing GPU trace" >&2; exit 1; }
else
    rm -f "$window"
    sleep 3
fi
printf '{"pass": "%s", "gpu": "%s", "port": %s, "window": [%s, %s], "client_rc": %s}\n' "$pass" "$gpu" "$port" "$w0" "$w1" "$rc" >"$out/point.json"
exit "$rc"
