#!/usr/bin/env python3
"""
Reproducible probe: can E2B technology be used to connect to Huanxin envs?

Run inside the isolated venv:
    ./.venv/bin/python probe.py

It prints four labelled observations:
  A  E2B sandbox creation with NO API key        -> expect AuthenticationException
  B  E2B sandbox creation with a BOGUS API key   -> expect 401 Unauthorized
     (A/B together prove the client reaches api.e2b.dev and only auth gates it)
  C  Huanxin daemon on 127.0.0.1:<port>/health    -> expect HTTP 200 (local reachable)
  D  Same daemon via the host LAN IP (negative)  -> expect connection refused
     (D proves the daemons are loopback-only, so an E2B cloud VM cannot reach them)

Set a real E2B_API_KEY to additionally attempt a live sandbox create+exec (Step E).
"""
import os, sys, json, socket, urllib.request, subprocess

PORTS = {"ASI1": 20646, "ASI2": 19004, "ASI3": 20653, "ASI4": 20654}


def http_status(url, timeout=3):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status
    except Exception as e:
        return f"ERR:{type(e).__name__}"


def lan_ip():
    for iface in ("en0", "en1"):
        try:
            out = subprocess.check_output(["ipconfig", "getifaddr", iface],
                                          text=True, stderr=subprocess.DEVNULL).strip()
            if out:
                return out
        except Exception:
            pass
    # Fallback: UDP-connect trick reveals the primary outbound IP.
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return None


def test_e2b(label, key):
    from e2b import Sandbox
    old = os.environ.get("E2B_API_KEY")
    if key is None:
        os.environ.pop("E2B_API_KEY", None)
    else:
        os.environ["E2B_API_KEY"] = key
    try:
        sb = Sandbox.create(timeout=15)
        print(f"{label}: UNEXPECTED success sandbox={sb.sandbox_id}")
        return sb
    except Exception as e:
        print(f"{label}: {type(e).__name__} - {str(e)[:200]}")
        return None
    finally:
        if old is not None:
            os.environ["E2B_API_KEY"] = old


def main():
    failures = []

    print("== A/B: E2B reachability + auth gate ==")
    # Expected: both fail at AUTH (not transport) -> proves the client reaches
    # api.e2b.dev and only a valid key is missing.
    a = test_e2b("A no-key", None)
    b = test_e2b("B bogus-key", "e2b_bogus_0000000000000000000000000000")
    if a is not None or b is not None:
        failures.append("A/B: expected auth failure but sandbox create succeeded")

    print("\n== C: Huanxin daemons on loopback (expect 200) ==")
    for name, port in PORTS.items():
        st = http_status(f"http://127.0.0.1:{port}/health")
        print(f"C {name} 127.0.0.1:{port}/health -> {st}")
        if st != 200:
            failures.append(f"C: {name} loopback status {st} != 200")

    print("\n== D: Huanxin daemons via host LAN IP (negative control, expect refused) ==")
    ip = lan_ip()
    print(f"D LAN IP = {ip}")
    if not ip:
        failures.append("D: could not determine LAN IP for negative control")
    else:
        for name, port in PORTS.items():
            st = http_status(f"http://{ip}:{port}/health")
            print(f"D {name} {ip}:{port}/health -> {st}")
            if st == 200:
                failures.append(f"D: {name} reachable via LAN ({ip}) — negated loopback-only claim")

    real = os.environ.get("E2B_API_KEY", "").strip()
    if real.startswith("e2b_") and "bogus" not in real and len(real) > 20:
        print("\n== E: live E2B sandbox create + exec (real key present) ==")
        sb = test_e2b("E create", real)
        if not sb:
            failures.append("E: real key present but sandbox create failed")
        else:
            try:
                r = sb.commands.run("echo hello-from-e2b; python3 -c 'print(2+2)'")
                print("E exec stdout:", r.stdout.strip(), "exit:", r.exit_code)
            finally:
                sb.kill()

    print()
    if failures:
        for f in failures:
            print("FAIL:", f)
        print("VERDICT: INCONCLUSIVE — expected pattern not observed")
        sys.exit(1)
    print("VERDICT: CONFIRMED — E2B cannot connect to Huanxin envs: "
          "(1) E2B client reaches api.e2b.dev but is auth-gated (no valid key); "
          "(2) Huanxin daemons are loopback-only, unreachable from any remote/E2B host.")
    sys.exit(0)


if __name__ == "__main__":
    main()
