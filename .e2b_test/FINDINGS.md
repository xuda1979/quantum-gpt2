# E2B → Huanxin connectivity test — findings

Date: 2026-12-09. Goal: "test to use E2B technology to connect to huanxin environments".

## Verdict

**As of 2026-12-09, E2B technology CANNOT connect to the Huanxin environments in either
of the two ways one might try — but the reasons are credential/transport, not an absolute
network-architecture impossibility (see the Correction addendum at the end).**

Two independent blockers were verified, either of which alone stops a working connection
today:

### Blocker 1 — No E2B credentials (external dependency)
- E2B SDK installs and runs (e2b 2.67.1, isolated venv at `.e2b_test/.venv`).
- The client reaches `api.e2b.dev` (HTTPS 200) and authenticates there.
- `Sandbox.create()` with **no key** → `AuthenticationException: API key is required`.
- `Sandbox.create()` with a **bogus key** → `401 Unauthorized — Invalid API key`.
  → The transport works end to end; only a valid `E2B_API_KEY` is missing.
- No `E2B_API_KEY` exists in the shell env, `~/.codex/secrets/*`, shell rc files, or
  `~/.future.json`. **Acquiring a key requires the operator (external account action).**

### Blocker 2 — The automation boundary is loopback-only + SSO-gated
- The Huanxin integration boundary is a resident browser daemon on **127.0.0.1:<port>**
  (`mcp-server.ts` / `client.ts` / `envs.ts`; `client.ts` explicitly "Talks ONLY to 127.0.0.1").
- `lsof` confirms all four daemons bind **127.0.0.1 only**:
  ASI1 127.0.0.1:20646, ASI2 127.0.0.1:19004, ASI3 127.0.0.1:20653, ASI4 127.0.0.1:20654.
- Negative control: same ports via host LAN IP `192.168.137.130` → connection refused
  (URLError) for all four; loopback → HTTP 200.
  → An E2B cloud Firecracker microVM cannot dial this host's loopback, so it cannot use
  the existing automation daemon. It could reach the *public* Kunlun web app directly —
  but that path needs the SSO login below.

## Why the two technologies don't compose *today*

E2B is a hosted sandbox service: your code runs inside a microVM **on E2B's cloud**.
This project reaches Huanxin (aihuanxin.cn ASI1–4) by driving a **local** authenticated
browser whose daemon exposes the shell only on this machine's loopback, and that daemon
in turn drives the public Kunlun web app. Two concrete blockers stop an E2B sandbox from
doing the same today:

1. **No E2B API key** — cannot even create the sandbox (verified: auth-gated at api.e2b.dev).
2. **aihuanxin.cn SSO/Keycloak login is required and captcha-gated** — an E2B microVM
   cannot log into the Kunlun platform without valid credentials and past a human CAPTCHA.

See the Correction addendum below: the section title originally said "can't compose"
because the local daemon is loopback-only, but the *platform itself* is public, so the
binding constraint is authentication, not network topology.

## What E2B is actually good for here (alternative framing)

If the intent is a disposable, reproducible compute sandbox for the quantum/training
work, E2B is a good fit for **code execution in an isolated VM** — but it does **not**
host the Qwen2.5-14B weights, the NPU, or the IBM Quantum runtime interpreter the project
depends on. The project's locked execution environment is **ASI4** (loopback daemon). E2B
can only be a *client-side* sandbox, never the Huanxin/Alibaba compute itself.

## Correction addendum (2026-12-09) — the platform is PUBLIC, not loopback-only

A follow-up probe refined the initial conclusion. The *local daemon* is loopback-only
(Blocker 2 above is real), but the **aihuanxin.cn Kunlun platform it drives is on the
public internet**:

- The daemon's `currentUrl` is `https://aihuanxin.cn/kunlun/kl-web?...` for each ASI env.
- `aihuanxin.cn` DNS → **36.212.177.181** (a public IP, not RFC1918).
- `curl https://aihuanxin.cn/` → **HTTP 200** (0.47s, remote_ip 36.212.177.181).

**Implication:** an E2B cloud sandbox is **not network-blocked** from the Kunlun platform.
The earlier "impossible by construction" wording was too strong. The genuine, current
blockers are:
1. **No E2B API key** → cannot create the sandbox at all (Blocker 1).
2. **aihuanxin.cn SSO/Keycloak auth is captcha-gated** → even with a sandbox, it cannot
   log into the platform without operator credentials and a human CAPTCHA.

So the honest verdict: E2B cannot connect **today** for credential/auth reasons, not
because the two are architecturally unreachable. A future path would be: obtain an E2B
key + solve the aihuanxin.cn SSO/captcha in a way the sandbox can reuse — both external
operator actions outside this read-only test's scope.

## Reproduce

```
cd .e2b_test
python3 -m venv .venv && ./.venv/bin/pip install e2b
./.venv/bin/python probe.py            # A/B/C/D checks above
E2B_API_KEY=e2b_... ./.venv/bin/python probe.py   # adds Step E: live create+exec
```
