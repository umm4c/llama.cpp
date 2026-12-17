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

# Inspect actual TCP frames without adding counters to the backend.
python3 - "$client" "$port_b" <<'PY'
import os
import socket
import struct
import subprocess
import sys

client, port = sys.argv[1:]
host = "127.0.0.1"
hello, alloc_size, policy, prefix = 14, 13, 29, 30

def read(sock, size):
    data = bytearray()
    while len(data) < size:
        block = sock.recv(size - len(data))
        if not block:
            raise EOFError
        data.extend(block)
    return data

def probe(minor=8, compact=True, local=True, flags=3, corrupt=None, stress=False):
    with socket.socket() as listener, socket.create_connection((host, int(port)), timeout=10) as worker:
        listener.bind((host, 0))
        listener.listen()
        listener.settimeout(10)
        endpoint = f"{host}:{listener.getsockname()[1]}"
        env = os.environ.copy()
        for name, enabled in (("GGML_RPC_COMPACT_MASK", compact), ("GGML_RPC_LOCAL_ALLOC_SIZE", local)):
            env.pop(name, None)
            if not enabled:
                env[name] = "0"
        proc = subprocess.Popen([client, "--stress" if stress else "--transport", endpoint], env=env)
        commands, types = [], []
        try:
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(10)
                while True:
                    cmd = conn.recv(1)
                    if not cmd:
                        break
                    cmd = cmd[0]
                    commands.append(cmd)
                    size, = struct.unpack("=Q", read(conn, 8))
                    data = read(conn, size)
                    if cmd == hello:
                        data = bytes(size)
                    if cmd == alloc_size:
                        types.append(struct.unpack_from("=I", data, 12)[0])
                    if cmd == prefix:
                        shape = (25600, 766) if stress else (256, 128)
                        header = len(data) - shape[1] * 4
                        assert struct.unpack_from("=II", data, header - 8) == shape
                        if stress:
                            print(f"F32 stress mask: {shape[0] * shape[1] * 4} bytes -> {size} bytes")
                        if corrupt:
                            proc.terminate()
                            corrupt(data, header)
                            worker.sendall(struct.pack("=BQ", cmd, len(data)) + data)
                            assert worker.recv(1) == b""
                            return
                    worker.sendall(struct.pack("=BQ", cmd, size) + data)
                    if cmd in (4, 6, 12, 21, prefix):
                        continue
                    length = read(worker, 8)
                    reply = read(worker, struct.unpack("=Q", length)[0])
                    if cmd == hello:
                        assert reply[:3] == bytes([6, 8, 0])
                        reply[1] = minor
                        reply[4:] = bytes(len(reply) - 4)
                    if cmd == policy:
                        assert struct.unpack("=I", reply) == (3,)
                        reply = struct.pack("=I", flags)
                    conn.sendall(length + reply)
            assert proc.wait(timeout=10) == 0 and not corrupt
            assert commands.count(policy) == int(minor >= 8)
            uploads = [c for c in commands if c in (6, 21, prefix)]
            if stress:
                assert uploads == [prefix]
                return
            assert types == ([1, 2] if minor >= 8 and local and flags & 1 else [0, 1, 2]), types
            valid = prefix if minor >= 8 and compact and flags & 2 else 6
            assert uploads == ([valid, valid] + [6] * 8) * 2, uploads
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()

probe()
probe(compact=False)
probe(local=False)
probe(minor=7)
probe(flags=0)
probe(flags=1)
probe(flags=2)
probe(corrupt=lambda data, h: data.pop())
probe(corrupt=lambda data, h: struct.pack_into("=I", data, h, 257))
probe(corrupt=lambda data, h: struct.pack_into("=I", data, h - 4, 0xffffffff))
probe(corrupt=lambda data, h: struct.pack_into("=I", data, 8, 2))
probe(corrupt=lambda data, h: struct.pack_into("=I", data, 24, 127))
probe(corrupt=lambda data, h: struct.pack_into("=I", data, 40, 1))
probe(stress=True)
PY
