"""bench/tool_check.py: what counts as a right call."""

import json

import pytest
from test_tools import Scripted, serving

from bench.tool_check import CASES, TOOLS, run, summary
from bench.tool_check import score as score_case

BY_ID = {case.id: case for case in CASES}


@pytest.mark.parametrize(
    "case, calls, expected",
    [
        ("timer", [("set_timer", {"seconds": 720})], (True, True)),
        ("timer", [("set_timer", {"seconds": 720.0})], (True, True)),
        ("timer", [("set_timer", {"seconds": 12})], (True, False)),
        ("timer", [("set_timer", {"seconds": 720, "label": "tea"})], (True, False)),  # nobody asked for a label
        ("timer", [], (False, False)),
        ("timer", [("set_timer", {"seconds": 720})] * 2, (False, False)),
        ("weather", [("get_weather", {"city": "Lisbon, Portugal", "unit": "celsius"})], (True, True)),
        ("light-off", [("set_light", {"room": "living_room", "on": False})], (True, True)),
        ("light-off", [("set_light", {"room": "living_room", "on": 0})], (True, False)),
        ("two-cities", [("get_weather", {"city": "Madrid"}), ("get_weather", {"city": "Oslo"})], (True, True)),
        ("two-cities", [("get_weather", {"city": "Oslo"}), ("get_weather", {"city": "Oslo"})], (True, False)),
        ("fact", [], (True, True)),
        ("fact", [("get_weather", {"city": "Canberra"})], (False, False)),
    ],
)
def test_score(case, calls, expected):
    assert score_case(BY_ID[case], calls) == expected


def test_every_prompt_can_be_passed_and_only_uses_tools_it_is_given():
    for case in CASES:
        offered = case.tools.split()
        assert set(offered) <= set(TOOLS) and len(offered) > 1
        for call in case.expect:
            schema = TOOLS[call.name]["function"]["parameters"]
            assert call.name in offered
            assert set(schema["required"]) <= set(call.args) <= set(schema["properties"])


def test_run_scores_what_the_server_answers():
    reply = f"[{json.dumps({'name': 'set_timer', 'arguments': {'seconds': 720}})}]"
    with serving(Scripted(reply)) as client:
        records = [run(client, "mock", BY_ID[case], 0.0, 1) for case in ("timer", "timer-label", "fact")]
    assert [(r["tool"], r["arguments"]) for r in records] == [(True, True), (True, False), (True, True)]
    assert "| **all** | 3/3 | 2/3 |" in summary(records)
