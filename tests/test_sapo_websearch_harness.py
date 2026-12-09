"""Offline tests for the parallel websearch-RAG SAPO harness (no NPU, no net)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.sapo_websearch_harness import (  # noqa: E402
    dense_reward, group_advantages, build_messages, Supplementer)


def test_dense_reward_levels():
    assert dense_reward({"passed": True}) == 1.0
    # ran but assertion failed
    assert dense_reward({"passed": False, "returncode": 0,
                         "stdout_tail": "", "stderr_tail": "AssertionError"}) == 0.3
    # crashed on API surface
    assert dense_reward({"passed": False, "returncode": 1,
                         "stderr_tail": "ImportError: cannot import name execute"}) == 0.1
    # timeout / empty
    assert dense_reward({"passed": False, "returncode": None,
                         "stderr_tail": "EXEC_TIMEOUT"}) == 0.0


def test_group_advantages_spread():
    a = group_advantages([1.0, 0.1, 0.1, 1.0])
    assert abs(sum(a)) < 1e-6            # zero-mean
    assert a[0] > 0 and a[1] < 0         # winners positive, losers negative


def test_group_advantages_all_equal_is_zero():
    assert group_advantages([0.3, 0.3, 0.3]) == [0.0, 0.0, 0.0]


def test_group_advantages_single():
    assert group_advantages([1.0]) == [0.0]


def test_group_advantages_clipped():
    a = group_advantages([100.0, 0.0, 0.0], a_max=5.0)
    assert max(a) <= 5.0 and min(a) >= -5.0


class _R:  # fake grader module with the two needed helpers
    SYS_PROMPT = "SYS"

    @staticmethod
    def build_user_prompt(row, style):
        return "PROBLEM:" + row["prompt"]


def test_build_messages_with_and_without_block():
    row = {"prompt": "build ghz"}
    m0 = build_messages(_R, row, "hard_instruction", "")
    assert m0[0] == {"role": "system", "content": "SYS"}
    assert m0[1]["content"] == "PROBLEM:build ghz"
    m1 = build_messages(_R, row, "hard_instruction", "NOTES")
    assert m1[1]["content"] == "NOTES\n\nPROBLEM:build ghz"


def test_supplementer_failsoft(monkeypatch):
    s = Supplementer()

    def boom(*a, **k):
        raise RuntimeError("net down")
    s._fmt = boom
    assert s.block("x") == ""             # no raise, empty block
    assert s.block("x") == ""             # cached
