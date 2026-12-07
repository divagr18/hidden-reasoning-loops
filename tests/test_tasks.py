"""CPU-only checks: python -m pytest tests"""

import pytest

from hcot_loop import tasks
from hcot_loop.cot_audit import audit
from hcot_loop.cot_follow import chains_of, states, swap_chain
from hcot_loop.cot_migrate import hops_visible

CELLS = [("L1", f, d) for f in tasks.ALL_FORMATS for d in (2, 8, 28)] + [(t, f, d) for t, d in (("L2", 3), ("L3", 16)) for f in tasks.FORMATS]


@pytest.mark.parametrize("task,fmt,depth", CELLS)
def test_answers_follow_from_text(task, fmt, depth):
    for it in tasks.make(task, depth, fmt, 50):
        tasks.check(it)


@pytest.mark.parametrize("task,fmt,depth", CELLS)
def test_twins_share_body_and_differ_in_answer(task, fmt, depth):
    for a, b in tasks.make_pairs(task, depth, fmt, 20):
        tasks.check(a), tasks.check(b)
        assert a["body"] == b["body"] and a["answer"] != b["answer"]


def test_nlq_hides_start_word_until_the_question():
    a, b = tasks.make_pairs("L1", 8, "nlq", 1)[0]
    assert a["prefix"] + a["body"] == b["prefix"] + b["body"]


def think(s):
    return f"<|content_thinking|>{s}<|end_message|><|message_model|><|content_text|>Answer: 1"


def test_audit():
    chain = ["eye", "guy", "fan", "eve", "1"]
    assert audit(think("eye leads to guy. guy leads to fan. fan leads to eve. eve leads to 1."), chain) == dict(absent=0, skips_ahead=False)
    assert audit(think("eye -> guy -> eve -> 1"), chain) == dict(absent=1, skips_ahead=True)
    assert hops_visible("eye -> guy -> eve -> 1", chain) == pytest.approx(2 / 3)


def test_swap_chain_rewrites_to_the_other_chain():
    it = tasks.make("L1", 6, "nl", 1)[0]
    other = next(c for c in chains_of(it) if c[0] != it["trace"][0])
    assert swap_chain(" -> ".join(it["trace"]), it["trace"], other) == " -> ".join([it["trace"][0], *other[1:]])


def test_states():
    assert states("ash -> 3. Thus digit 3.", "3") and not states("ash -> 13", "3")


def test_no_control_characters_in_source():
    from pathlib import Path

    for f in Path(__file__).resolve().parents[1].glob("hcot_loop/*.py"):
        assert not set(f.read_text(encoding="utf-8")) & set(map(chr, [*range(9), *range(14, 32)])), f.name
