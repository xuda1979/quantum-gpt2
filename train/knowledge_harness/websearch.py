#!/usr/bin/env python3
"""Websearch -> processed-supplement harness.

Turns a quantum-coding *problem* into a short, highly-relevant knowledge
paragraph that can be prepended to the question so the model answers with more
current API knowledge (Qiskit 1.x -> 2.x removals, signature changes, idioms).

Pipeline (each stage independently testable):

    search   problem -> candidate URLs          (cn.bing HTML, setlang=en)
    fetch    URL     -> raw HTML                (requests, proxy-aware)
    extract  HTML    -> clean main text          (trafilatura, else bs4)
    rank     docs    -> top-k by term relevance  (deterministic, no LLM)
    process  docs    -> one concise paragraph     (term-centred windows, budget)

Design constraints:
  * Deterministic and LLM-free: the same inputs always yield the same paragraph,
    so it is safe to inject during training/eval without sampling noise.
  * Fail-soft: any network/parse error is recorded and skipped; the helper
    returns whatever it could gather (possibly empty) plus a diagnostic, never
    raising into the caller's training loop.
  * Bounded: per-request timeout, total time budget, and a hard word budget on
    the emitted paragraph so prompts stay within context.

Only public documentation is read. Nothing from the frozen IBM benchmark is
used here (the *problem text* comes from the caller, the same text the model
would see anyway), so this stays on the training/knowledge side of §4.

CLI
---
    python3 -m train.knowledge_harness.websearch "Transpile a GHZ circuit ..." \
        --query "qiskit transpile ghz" --n 5 --max-words 180
    python3 -m train.knowledge_harness.websearch --problem-file p.txt --json
"""
from __future__ import annotations

import argparse
import html as _html
import json
import os
import re
import sys
import time

# --------------------------------------------------------------------------
# Optional dependencies: degrade gracefully instead of hard-failing.
# --------------------------------------------------------------------------
try:  # HTTP
    import requests  # type: ignore
except Exception:  # pragma: no cover
    requests = None

try:  # HTML parsing
    from bs4 import BeautifulSoup  # type: ignore
except Exception:  # pragma: no cover
    BeautifulSoup = None

try:  # main-content extraction
    import trafilatura  # type: ignore
except Exception:  # pragma: no cover
    trafilatura = None


UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/122.0 Safari/537.36")
HEADERS = {"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"}
SEARCH_URL = "https://cn.bing.com/search"
ARXIV_API = "https://export.arxiv.org/api/query"

# Hosts whose pages are reachable through the ASI egress proxy (empirically
# verified 2026-12-09). Bing results outside this set are dropped before fetch
# to avoid wasted 403/timeout calls; arxiv results carry their own text and are
# never fetched. If the proxy policy changes, widen this regex.
_FETCHABLE_HOST = re.compile(
    r"(^|\.)("
    r"arxiv\.org|export\.arxiv\.org|pypi\.org|"
    r"github\.io|ocw\.mit\.edu|readthedocs\.io|"
    r"python\.org|numpy\.org"
    r")$")

# Common English + code-noise stopwords; low information for relevance ranking.
_STOP = set("""
a an the of to in on for and or is are be as at by with from that this it its
into than then so such not no can may should would could will do does did than
using use used new old please write a program function code return given following
implement create make how what which when where why i you we they he she them
build create construct two following old use using
""".split())

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{1,}")


def _tokens(text: str) -> list[str]:
    out = []
    for t in _TOKEN_RE.findall(text or ""):
        tl = t.lower().strip("._")
        if len(tl) >= 2 and tl not in _STOP:
            out.append(tl)
    return out


def _keyword_set(text: str) -> set[str]:
    """Ranking vocabulary: code-ish identifiers plus significant words."""
    return set(_tokens(text))


# --------------------------------------------------------------------------
# 1. search
# --------------------------------------------------------------------------
def _http_get(url, *, params=None, timeout=15, max_bytes=3_000_000):
    """GET a URL. Returns (status, final_url, text). Never raises."""
    if requests is not None:
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            txt = r.text[:max_bytes]
            return r.status_code, str(r.url), txt
        except Exception as e:  # noqa: BLE001
            return 0, url, f"__ERR__ {type(e).__name__}: {e}"
    # urllib fallback
    try:
        import urllib.parse
        import urllib.request
        full = url if not params else url + "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(full, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read(max_bytes)
            return r.status, str(r.geturl()), raw.decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001
        return 0, url, f"__ERR__ {type(e).__name__}: {e}"


def _unwrap_bing(url: str) -> str:
    """cn.bing sometimes wraps click URLs in /ck/a?...&u=<base64-ish>."""
    if "bing.com/ck/a" not in url:
        return url
    try:
        import base64
        import urllib.parse
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        u = q.get("u", [""])[0]
        if u.startswith("a1"):
            u = u[2:]
        pad = "=" * (-len(u) % 4)
        dec = base64.urlsafe_b64decode(u + pad).decode("utf-8", "replace")
        if dec.startswith("http"):
            return dec
    except Exception:  # noqa: BLE001
        pass
    return url


def _parse_bing(html: str, n: int) -> list[dict]:
    """Parse a cn.bing results page into [{title,url,snippet}]. bs4 or regex."""
    results: list[dict] = []
    if BeautifulSoup is not None:
        soup = BeautifulSoup(html, "lxml")
        for li in soup.select("li.b_algo"):
            h2 = li.find("h2")
            a = h2.find("a") if h2 else None
            if not a or not a.get("href"):
                continue
            snippet = ""
            cap = li.find(class_=re.compile("b_caption")) or li.find("p")
            if cap:
                snippet = re.sub(r"\s+", " ", cap.get_text(" ", strip=True))
            results.append({"title": h2.get_text(" ", strip=True),
                            "url": _unwrap_bing(a["href"]),
                            "snippet": snippet[:400]})
    else:  # regex fallback (no bs4): grab b_algo blocks
        for block in re.split(r'<li class="b_algo"', html)[1:]:
            m = re.search(r'<h2[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                          block, re.S)
            if not m:
                continue
            title = _html.unescape(re.sub(r"<[^>]+>", "", m.group(2))).strip()
            results.append({"title": title, "url": m.group(1), "snippet": ""})
    return results[:n]


def search(query: str, n: int = 6, *, timeout: int = 15) -> list[dict]:
    """Return up to ``n`` web results for ``query`` (fail-soft -> [])."""
    status, _url, text = _http_get(SEARCH_URL,
                                   params={"q": query, "setlang": "en",
                                           "count": str(max(n * 2, 10))},
                                   timeout=timeout)
    if status != 200 or not text or text.startswith("__ERR__"):
        return []
    return _parse_bing(text, n)


# --------------------------------------------------------------------------
# 1b. arxiv backend (abstracts are already concise, ideal supplement text)
# --------------------------------------------------------------------------
def _host(url: str) -> str:
    try:
        import urllib.parse
        return urllib.parse.urlparse(url).hostname or ""
    except Exception:  # noqa: BLE001
        return ""


def _fetchable(url: str) -> bool:
    h = _host(url)
    return bool(h and _FETCHABLE_HOST.search(h))


def arxiv_search(query: str, n: int = 5, *, timeout: int = 20) -> list[dict]:
    """Query the arxiv exporting API. ``query`` is a full arxiv ``search_query``
    expression (e.g. ``abs:"GHZ state"``). Each hit carries its abstract as
    'text' so no page fetch is needed. Fail-soft -> []."""
    import xml.etree.ElementTree as ET
    status, _url, text = _http_get(
        ARXIV_API,
        params={"search_query": query, "start": 0,
                "max_results": str(max(n, 1)), "sortBy": "relevance"},
        timeout=timeout)
    if status != 200 or not text or text.startswith("__ERR__"):
        return []
    try:
        root = ET.fromstring(text)
    except Exception:  # noqa: BLE001
        return []
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in root.findall("a:entry", ns)[:n]:
        try:
            title = " ".join(e.find("a:title", ns).text.split())
            summary = " ".join(e.find("a:summary", ns).text.split())
            link = e.find("a:id", ns).text.strip()
        except AttributeError:
            continue
        out.append({"title": title, "url": link, "snippet": summary[:300],
                    "text": f"{title}. {summary}", "kind": "arxiv"})
    return out


# --------------------------------------------------------------------------
# 2/3. fetch + extract
# --------------------------------------------------------------------------
def fetch(url: str, *, timeout: int = 15) -> dict:
    """Fetch a URL -> {url,status,html,error}."""
    status, final, text = _http_get(url, timeout=timeout)
    ok = status == 200 and text and not text.startswith("__ERR__")
    return {"url": final, "status": status,
            "html": text if ok else "", "error": "" if ok else text[:200]}


def extract(html: str) -> str:
    """HTML -> clean readable main text (trafilatura preferred)."""
    if not html:
        return ""
    if trafilatura is not None:
        try:
            got = trafilatura.extract(html, include_comments=False,
                                      include_tables=False, favor_recall=True)
            if got:
                return got
        except Exception:  # noqa: BLE001
            pass
    if BeautifulSoup is not None:
        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "nav", "header", "footer",
                         "aside", "form", "noscript"]):
            tag.decompose()
        main = soup.find("main") or soup.find("article") or soup.body or soup
        return re.sub(r"\n{3,}", "\n\n", main.get_text("\n", strip=True))
    return re.sub(r"<[^>]+>", " ", html)


# --------------------------------------------------------------------------
# 4. rank  (deterministic term-relevance)
# --------------------------------------------------------------------------
_DF_TOK = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


def _df_tokens(text: str) -> list[str]:
    return [t.lower() for t in _DF_TOK.findall(text or "") if t.lower() not in _STOP]


def _idf(docs: list[dict]) -> dict[str, float]:
    """Inverse document frequency over the candidate set: terms that appear in
    every abstract (e.g. "qiskit", "quantum") get ~0, so the ranking is driven
    by the *specific* concept words (ghz, fourier, teleportation, ...)."""
    import math
    df: dict[str, int] = {}
    for d in docs:
        for w in set(_df_tokens(d.get("text", ""))):
            df[w] = df.get(w, 0) + 1
    n = max(len(docs), 1)
    return {w: math.log((n + 1) / (c + 0.5)) for w, c in df.items()}


def _score(doc: str, keywords: set[str], idf: dict[str, float]) -> float:
    """IDF-weighted keyword coverage, length-normalised. Deterministic."""
    if not doc or not keywords:
        return 0.0
    toks = _df_tokens(doc)
    if not toks:
        return 0.0
    weight = sum(idf.get(w, 0.7) for w in set(toks) & keywords)
    # length normalisation prevents long abstracts from dominating purely by size
    return weight / (len(toks) ** 0.5)


def rank(docs: list[dict], keywords: set[str], k: int) -> list[dict]:
    idf = _idf(docs)
    scored = []
    for d in docs:
        s = _score(d.get("text", ""), keywords, idf)
        if s > 0:
            scored.append({**d, "score": round(s, 4)})
    scored.sort(key=lambda d: d["score"], reverse=True)
    return scored[:k]


# --------------------------------------------------------------------------
# 5. process -> one concise paragraph
# --------------------------------------------------------------------------
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def _sentences(text: str) -> list[str]:
    out = []
    for s in _SENT_SPLIT.split(text or ""):
        s = re.sub(r"\s+", " ", s).strip()
        if 30 <= len(s) <= 400:
            out.append(s)
    return out


def _sentence_score(sent: str, keywords: set[str]) -> float:
    toks = _tokens(sent)
    if not toks:
        return 0.0
    hits = sum(1 for t in toks if t in keywords)
    return hits / (len(toks) ** 0.5)


def process(ranked: list[dict], keywords: set[str],
            max_words: int = 180, max_sources: int = 4) -> dict:
    """Select the most query-relevant sentences across top sources into one
    compact paragraph, within ``max_words``. Deterministic, deduplicated."""
    picked: list[tuple[float, str, str]] = []  # (score, sentence, source_url)
    seen: set[str] = set()
    for d in ranked[:max_sources]:
        sents = _sentences(d.get("text", ""))
        # keep the best few sentences per source, preserving reading order later
        for idx, s in enumerate(sents):
            key = re.sub(r"[^a-z0-9]", "", s.lower())[:80]
            if not key or key in seen:
                continue
            sc = _sentence_score(s, keywords)
            if sc <= 0:
                continue
            seen.add(key)
            # small positional prior: earlier sentences in a doc are often
            # more definitional; keeps output from being pure keyword soup.
            sc += 0.05 * (1.0 - idx / max(len(sents), 1))
            picked.append((sc, s, d.get("url", "")))

    picked.sort(key=lambda x: x[0], reverse=True)
    para_words: list[str] = []
    used_sources: list[str] = []
    for _sc, s, url in picked:
        w = s.split()
        if len(para_words) + len(w) > max_words:
            room = max_words - len(para_words)
            if room < 12:  # too little room for a coherent addition
                break
            w = w[:room]
            s = " ".join(w).rstrip(",.;:") + "."
        para_words.extend(s.split())
        if url and url not in used_sources:
            used_sources.append(url)
        if len(para_words) >= max_words:
            break
    paragraph = " ".join(para_words).strip()
    return {"paragraph": paragraph, "n_words": len(paragraph.split()),
            "sources": used_sources}


# --------------------------------------------------------------------------
# End-to-end
# --------------------------------------------------------------------------
def build_query(problem: str, hint: str | None = None) -> str:
    """Derive a search query from the problem text (+ optional hint).

    Preference order: explicit hint > API-like identifiers (CamelCase, dotted,
    or known qiskit/circuit terms) > significant content words. Instruction
    verbs are already stopworded, so "Write ... build ..." does not leak in.
    """
    if hint:
        return hint.strip()
    api_terms = [t for t in _TOKEN_RE.findall(problem)
                 if re.search(r"[A-Z_]", t) or "." in t]
    circuit_terms = [t for t in _tokens(problem)
                     if t in _CIRCUIT_VOCAB]
    seen, uniq = set(), []
    for t in api_terms + circuit_terms + _tokens(problem):
        tl = t.lower()
        if tl in seen or tl in _STOP:
            continue
        seen.add(tl)
        uniq.append(t)
        if len(uniq) >= 10:
            break
    core = " ".join(uniq)
    return (core + " qiskit").strip() if core else "qiskit quantum circuit"


# Domain terms that are highly informative for a search query even when not
# CamelCase (helps surface the right arxiv abstracts / docs).
_CIRCUIT_VOCAB = {
    "ghz", "bell", "entangle", "entanglement", "superposition", "hadamard",
    "cnot", "cx", "pauli", "fourier", "qft", "oracle", "deutsch", "jozsa",
    "grover", "teleport", "teleportation", "measure", "measurement", "unitary",
    "synthesis", "swap", "rotation", "amplitude", "estimation", "vqe", "qaoa",
    "decompose", "decomposition", "coupling", "backend", "transpile", "sampler",
    "estimator", "primitive", "primitive", "noise", "mitigation",
}

# Concept router: (arxiv search_query, trigger keywords). A problem whose text
# contains a trigger gets the corresponding on-topic field query, which is far
# more precise than dumping "qiskit" into a general search (that returns generic
# SDK pages whose abstracts say nothing about the actual task).
_CONCEPTS: list[tuple[str, tuple[str, ...]]] = [
    ('abs:"GHZ state" AND abs:"circuit"', ("ghz",)),
    ('abs:"Bell state" AND abs:"circuit"', ("bell", "epr")),
    ('abs:"quantum Fourier transform" AND abs:"circuit"', ("fourier", "qft")),
    ('abs:"quantum teleportation"', ("teleport",)),
    ('abs:"Deutsch-Jozsa algorithm"', ("deutsch", "jozsa")),
    ('abs:"Grover" AND abs:"oracle" AND abs:"circuit"', ("grover",)),
    ('abs:"SWAP gate" AND abs:"CNOT"', ("swap",)),
    ('abs:"controlled-NOT" AND abs:"superposition"', ("cnot", "cx", "hadamard")),
    ('abs:"unitary synthesis" OR abs:"circuit decomposition"',
     ("unitary", "decompose", "decomposition", "synthesis")),
    ('abs:"variational quantum eigensolver"', ("vqe", "eigensolver")),
    ('abs:"quantum approximate optimization"', ("qaoa",)),
    ('abs:"amplitude estimation"', ("estimation", "amplitude")),
    ('abs:"quantum error mitigation"', ("mitigation", "noise")),
    ('abs:"measurement basis" AND abs:"qubit"', ("measure", "measurement", "basis")),
]


def pick_queries(problem: str, max_q: int = 3) -> list[str]:
    """Map a problem to up to ``max_q`` targeted arxiv field queries."""
    p = problem.lower()
    qs = [q for q, keys in _CONCEPTS if any(k in p for k in keys)]
    if qs:
        return qs[:max_q]
    # fallback: anchor on the problem's two most specific content words
    words = [w for w in _tokens(problem)][:2]
    anchor = " ".join(words) if words else "quantum circuit"
    return [f'abs:"{anchor}"', 'abs:"quantum circuit"']


def supplement(problem: str, *, query: str | None = None, n: int = 6,
               top_k: int = 4, max_words: int = 180, time_budget: float = 40.0,
               per_fetch_timeout: int = 12, use_arxiv: bool = True) -> dict:
    """Search -> fetch -> extract -> rank -> process for ``problem``.

    Merges two backends:
      * arxiv API hits (abstract text carried inline, no fetch needed), and
      * cn.bing web hits, filtered to hosts reachable through the ASI proxy.
    Both feed the same deterministic rank+process stage.

    Returns {paragraph, query, sources, n_words, stats} and never raises for
    network reasons (missing docs just yield an empty paragraph).
    """
    t0 = time.time()
    # queries drive both backends: concept-targeted arxiv field queries, plus a
    # single general query for reachable web docs.
    queries = [query] if query else pick_queries(problem)
    web_query = build_query(problem)

    docs: list[dict] = []
    fetches: list[dict] = []

    # arxiv first: concise, concept-targeted, and always reachable.
    if use_arxiv:
        per_q = max(n // max(len(queries), 1), 3)
        for aq in queries:
            for a in arxiv_search(aq, n=per_q):
                docs.append({"url": a["url"], "title": a["title"],
                             "text": a.get("text", a["snippet"])})
                fetches.append({"url": a["url"], "status": "arxiv",
                                "chars": len(a.get("text", ""))})

    # web results: drop hosts the proxy cannot reach before spending a fetch.
    hits = search(web_query, n=max(n * 2, 8))
    for h in hits:
        if len(docs) >= n + len(queries) * 3:
            break
        if time.time() - t0 > time_budget:
            break
        if not _fetchable(h["url"]):
            fetches.append({"url": h["url"], "status": "skipped_host",
                            "chars": 0})
            continue
        f = fetch(h["url"], timeout=per_fetch_timeout)
        text = extract(f["html"]) if f["status"] == 200 else ""
        fetches.append({"url": h["url"], "status": f["status"],
                        "chars": len(text)})
        if text:
            docs.append({"url": h["url"], "title": h.get("title", ""),
                         "text": text})

    # keyword vocabulary: problem terms + the concept words themselves, so the
    # paragraph is built from sentences about the actual task.
    keywords = _keyword_set(problem)
    for qq in queries:
        for w in re.findall(r"[A-Za-z][A-Za-z-]+", qq):
            if w.lower() not in _STOP:
                keywords.add(w.lower())
    ranked = rank(docs, keywords, top_k)
    out = process(ranked, keywords, max_words=max_words, max_sources=top_k)
    out["query"] = " || ".join(queries)
    out["stats"] = {"n_queries": len(queries), "n_docs": len(docs),
                    "n_used": len(ranked),
                    "elapsed_s": round(time.time() - t0, 1), "fetches": fetches}
    return out


def format_supplement(problem: str, *, query: str | None = None,
                      max_words: int = 180, **kw) -> str:
    """Convenience: return a ready-to-inject block, or "" if nothing found."""
    res = supplement(problem, query=query, max_words=max_words, **kw)
    if not res["paragraph"]:
        return ""
    return ("Relevant reference notes (from public documentation; use them to "
            "produce a correct, current API answer):\n" + res["paragraph"])


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="websearch -> supplement harness")
    p.add_argument("problem", nargs="?", help="problem text")
    p.add_argument("--problem-file", help="read problem text from a file")
    p.add_argument("--query", help="override the auto-derived search query")
    p.add_argument("--n", type=int, default=6, help="search results to fetch")
    p.add_argument("--top-k", type=int, default=4, help="sources to use")
    p.add_argument("--max-words", type=int, default=180)
    p.add_argument("--json", action="store_true", help="emit full JSON result")
    args = p.parse_args(argv)

    problem = args.problem or ""
    if args.problem_file:
        problem = open(args.problem_file).read()
    if not problem.strip():
        p.error("provide a problem argument or --problem-file")

    res = supplement(problem, query=args.query, n=args.n,
                     top_k=args.top_k, max_words=args.max_words)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        block = format_supplement(problem, query=args.query,
                                  max_words=args.max_words,
                                  n=args.n, top_k=args.top_k)
        print(block if block else "[[no relevant documentation found]]")
    return 0 if res["paragraph"] else 2


if __name__ == "__main__":
    sys.exit(main())
