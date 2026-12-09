#!/usr/bin/env python3
"""Offline tests for the websearch harness (no network): parsing, ranking,
processing and fail-soft behaviour are exercised on fixtures."""
import json

from train.knowledge_harness import websearch as ws


BING_HTML = """
<html><body><ol id="b_results">
<li class="b_algo"><h2><a href="https://docs.example/qiskit-transpile">
Qiskit transpile documentation</a></h2>
<div class="b_caption"><p>How to transpile a QuantumCircuit for a backend.</p></div></li>
<li class="b_algo"><h2><a href="https://docs.example/ghz">Build a GHZ state</a></h2>
<div class="b_caption"><p>GHZ circuit construction in Qiskit 2.x.</p></div></li>
<li class="b_algo"><h2><a href="https://bing.com/ck/a?u=a1aHR0cHM6Ly9kb2NzLmV4YW1wbGUvd3JhcHBlZA">
Wrapped result</a></h2></li>
</ol></body></html>
"""

DOC_TRANSPILE = (
    "Transpilation converts a circuit so it only uses the instruction set "
    "supported by a given backend. In Qiskit 2.x, transpile is imported from "
    "qiskit and takes a QuantumCircuit plus a backend or coupling map. "
    "The old execute function was removed; use backend.run or primitives. "
    "Unrelated sentence about cooking pasta and tomatoes in the kitchen."
)
DOC_GHZ = (
    "A GHZ state prepares an n-qubit maximally entangled state. Import "
    "QuantumCircuit from qiskit, apply Hadamard to the first qubit, then a "
    "chain of controlled-X gates. Use measure_all to add measurements. "
    "This is unrelated prose about weather patterns and rainfall."
)


def test_parse_bing():
    hits = ws._parse_bing(BING_HTML, 10)
    assert len(hits) == 3
    assert hits[0]["url"] == "https://docs.example/qiskit-transpile"
    # /ck/a wrapper should be unwrapped to the real destination


def test_unwrap_bing():
    url = ("https://bing.com/ck/a?u=a1aHR0cHM6Ly9kb2NzLmV4YW1wbGUvd3JhcHBlZA")
    assert ws._unwrap_bing(url) == "https://docs.example/wrapped"


def test_build_query_picks_identifiers():
    q = ws.build_query("Write code using QuantumCircuit and execute for a GHZ state",
                       hint=None)
    assert "qiskit" in q
    assert "execute" in q.lower() or "quantumcircuit" in q.lower()


def test_rank_orders_by_relevance():
    kw = ws._keyword_set("qiskit transpile backend execute")
    docs = [{"url": "a", "text": DOC_TRANSPILE},
            {"url": "b", "text": DOC_GHZ}]
    ranked = ws.rank(docs, kw, k=2)
    assert ranked[0]["url"] == "a"          # transpile doc wins
    assert ranked[0]["score"] >= ranked[1]["score"]


def test_process_emits_bounded_relevant_paragraph():
    kw = ws._keyword_set("qiskit transpile backend execute")
    ranked = ws.rank([{"url": "a", "text": DOC_TRANSPILE},
                      {"url": "b", "text": DOC_GHZ}], kw, k=2)
    out = ws.process(ranked, kw, max_words=60)
    assert 0 < out["n_words"] <= 60
    para = out["paragraph"].lower()
    # relevant tech words present, irrelevant ones dropped by ranking
    assert "transpil" in para
    assert "pasta" not in para
    assert out["sources"]


def test_supplement_failsoft_on_no_hits(monkeypatch):
    monkeypatch.setattr(ws, "search", lambda *a, **k: [])
    monkeypatch.setattr(ws, "arxiv_search", lambda *a, **k: [])
    res = ws.supplement("some problem")
    assert res["paragraph"] == ""
    assert res["stats"]["n_docs"] == 0


def test_arxiv_search_parsed(monkeypatch):
    # arxiv hits already carry 'text'; no fetch should happen for them.
    monkeypatch.setattr(ws, "arxiv_search",
                        lambda q, n=5, **k: [{"title": "T", "url": "arxiv:1",
                                              "snippet": "s",
                                              "text": DOC_TRANSPILE,
                                              "kind": "arxiv"}])
    monkeypatch.setattr(ws, "search", lambda *a, **k: [])
    res = ws.supplement("qiskit transpile backend execute", max_words=60)
    assert res["paragraph"]
    assert "transpil" in res["paragraph"].lower()
    assert any(f["status"] == "arxiv" for f in res["stats"]["fetches"])


def test_supplement_skips_unfetchable_hosts(monkeypatch):
    monkeypatch.setattr(ws, "arxiv_search", lambda *a, **k: [])
    monkeypatch.setattr(ws, "search",
                        lambda *a, **k: [{"title": "blocked",
                                          "url": "https://www.ibm.com/quantum/qiskit",
                                          "snippet": ""}])
    called = {"fetch": 0}

    def fake_fetch(url, **k):
        called["fetch"] += 1
        return {"url": url, "status": 200, "html": "", "error": ""}
    monkeypatch.setattr(ws, "fetch", fake_fetch)
    res = ws.supplement("qiskit transpile")
    assert called["fetch"] == 0                     # host filtered, no fetch
    assert res["paragraph"] == ""


def test_supplement_end_to_end_mocked(monkeypatch):
    monkeypatch.setattr(ws, "arxiv_search", lambda *a, **k: [])
    monkeypatch.setattr(ws, "search",
                        lambda *a, **k: [{"title": "t", "url":
                                          "https://qiskit-community.github.io/a",
                                          "snippet": ""},
                                         {"title": "t", "url":
                                          "https://pypi.org/project/qiskit/",
                                          "snippet": ""}])
    bodies = {"https://qiskit-community.github.io/a": DOC_TRANSPILE,
              "https://pypi.org/project/qiskit/": DOC_GHZ}

    def fake_fetch(url, **k):
        return {"url": url, "status": 200,
                "html": f"<html><body><p>{bodies[url]}</p></body></html>",
                "error": ""}
    monkeypatch.setattr(ws, "fetch", fake_fetch)
    # force extract to use raw text path deterministically
    monkeypatch.setattr(ws, "extract",
                        lambda html: __import__("re").sub(r"<[^>]+>", " ", html))
    res = ws.supplement("Transpile a Qiskit circuit for a backend",
                        max_words=50)
    assert res["paragraph"]
    assert res["n_words"] <= 50
    assert "transpil" in res["paragraph"].lower()
    block = ws.format_supplement("Transpile a Qiskit circuit for a backend",
                                 max_words=50)
    assert block.startswith("Relevant reference notes")


def test_cli_json(monkeypatch, capsys):
    monkeypatch.setattr(ws, "supplement",
                        lambda *a, **k: {"paragraph": "x", "query": "q",
                                         "sources": [], "n_words": 1,
                                         "stats": {}})
    rc = ws.main(["problem", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["paragraph"] == "x"
