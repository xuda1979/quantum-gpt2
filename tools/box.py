#!/usr/bin/env python3
"""Thin client for the Huanxin ASI exec daemon.

Usage:
    box.py ASI1 "command string"          # run on one box
    box.py ASI1 ASI3 -- "cmd"             # same cmd on several boxes

Ports are discovered from the running daemon processes; override with
opts.json next to this file if a box moves.
"""
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OPTS = os.path.join(HERE, "..", "opts.json")

DEFAULT_PORTS = {"ASI1": 20646, "ASI2": 19004, "ASI3": 20653}
TIMEOUT = 600


def ports():
    p = dict(DEFAULT_PORTS)
    try:
        with open(OPTS) as f:
            for k, v in json.load(f).get("box_ports", {}).items():
                p[k] = int(v)
    except (OSError, ValueError, KeyError):
        pass
    return p


def run(box, command, timeout=TIMEOUT, wait_ms=None):
    port = ports()[box]
    body = {"command": command}
    if wait_ms:
        body["waitMs"] = wait_ms
    body = json.dumps(body).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/exec",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    return d.get("output", ""), d.get("commandStatus"), d


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    wait_ms = None
    if "--wait" in argv:
        i = argv.index("--wait")
        wait_ms = int(argv[i + 1])
        del argv[i:i + 2]
    if "--" in argv:
        i = argv.index("--")
        boxes, command = argv[1:i], " ".join(argv[i + 1:])
    else:
        boxes, command = argv[1:2], " ".join(argv[2:])
    rc = 0
    for b in boxes:
        try:
            out, status, raw = run(b, command, wait_ms=wait_ms)
        except Exception as e:  # noqa: BLE001 - report and continue to next box
            print(f"### {b}: TRANSPORT ERROR {e}")
            rc = 1
            continue
        print(f"### {b} status={status}")
        print(out.rstrip())
        if status != 0:
            rc = status or 1
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
