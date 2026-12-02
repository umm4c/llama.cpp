#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0

server=$1
client=$2
port_a=$((40000 + $$ % 10000))
port_b=$((port_a + 1))
endpoint_a="127.0.0.1:${port_a}"
endpoint_b="127.0.0.1:${port_b}"
test_dir=$(mktemp -d)

cleanup() {
    local status=$?
    kill "${pid_a:-}" "${pid_b:-}" 2>/dev/null || true
    wait "${pid_a:-}" "${pid_b:-}" 2>/dev/null || true
    if (( status != 0 )); then
        cat "$test_dir"/server-*.log
    fi
    rm -rf "$test_dir"
}
trap cleanup EXIT

wait_for_port() {
    local port=$1
    for _ in {1..600}; do
        if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
            exec 3>&-
            exec 3<&-
            return 0
        fi
        sleep 0.05
    done
    return 1
}

GGML_RPC_RESIDENT_WEIGHT_BYTES=1048576 "$server" --device CPU --host 127.0.0.1 --port "$port_a" >"$test_dir/server-a.log" 2>&1 &
pid_a=$!
"$server" --device CPU --host 127.0.0.1 --port "$port_b" >"$test_dir/server-b.log" 2>&1 &
pid_b=$!
wait_for_port "$port_a"
wait_for_port "$port_b"

"$client" "$endpoint_a" "$endpoint_b"

if grep -q "invalid data ptr" "$test_dir/server-b.log"; then
    exit 1
fi

"$client" --resident-dup "$endpoint_a" ordinary
"$client" --resident-dup "$endpoint_a" fill
"$client" --resident-dup "$endpoint_a" hit

if "$client" --resident-dup "$endpoint_a" inplace >"$test_dir/inplace.log" 2>&1; then
    echo 'In-place DUP unexpectedly succeeded'
    exit 1
fi
grep -F 'op DUP node "dup-result", tensor "dup-result": resident output must be read-only' "$test_dir/server-a.log"
"$client" --resident-dup "$endpoint_a" hit
