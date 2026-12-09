#!/usr/bin/env python3
"""Push a local file to an ASI box via the daemon /exec terminal injection.

Transfers base64 in ~4KB chunks (append to a remote .b64), then decodes and
extracts on the box. Usage:
    box_put.py ASI1 /root/software/qg2.b64 /tmp/qg2_core.tgz /root/software/quantum-gpt2
"""
import base64
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PORTS = {"ASI1": 20646, "ASI2": 19004, "ASI3": 20653}
CHUNK = 4000


def ports():
    p = dict(DEFAULT_PORTS)
    try:
        with open(os.path.join(HERE, "..", "opts.json")) as f:
            for k, v in json.load(f).get("box_ports", {}).items():
                p[k] = int(v)
    except (OSError, ValueError, KeyError):
        pass
    return p


def exec_cmd(box, command, timeout=300, retries=3):
    port = ports()[box]
    body = json.dumps({"command": command}).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/exec",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    for attempt in range(retries):
        try:
            return urllib.request.urlopen(req, timeout=timeout).read().decode()
        except Exception as e:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            time.sleep(8)


def main(argv):
    if len(argv) < 4:
        print(__doc__)
        return 2
    box, local, remote_b64, extract_dir = argv[1], argv[2], argv[3], argv[4]
    data = base64.b64encode(open(local, "rb").read()).decode()
    chunks = [data[i:i + CHUNK] for i in range(0, len(data), CHUNK)]
    print(f"[put] {local} -> {remote_b64} ({len(chunks)} chunks)")
    for i, ch in enumerate(chunks):
        op = ">" if i == 0 else ">>"
        out = exec_cmd(box, f"printf '%s' '{ch}' {op} {remote_b64}")
        ok = '"commandStatus": 0' in out or '"commandStatus":0' in out or "status=0" in out
        assert ok, f"chunk {i} failed: {out[:300]}"
        if i % 2 == 0:
            print(f"[put] chunk {i + 1}/{len(chunks)}")
    out = exec_cmd(box, f"wc -c {remote_b64}")
    print("[put] remote b64 bytes:\n" + out.strip())
    shell = (
        f"cd / && base64 -d {remote_b64} > /tmp/qg2_core.tgz && "
        f"mkdir -p {extract_dir} && tar xzf /tmp/qg2_core.tgz -C {extract_dir} && "
        f"echo EXTRACT_OK && ls {extract_dir}"
    )
    out = exec_cmd(box, shell, timeout=300)
    print("[put] extract result:\n" + out.strip())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
