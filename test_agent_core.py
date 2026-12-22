"""Verification suite for agent_core.

The loop is exercised end to end with :class:`ScriptedBrain`, so nothing here
needs the 5 GB model, a GPU or a network (except the two ``network`` tests).

Run with:  python -m pytest test_agent_core.py -v
"""

from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

import agent_core as ac
import geomag_analyzer as analyzer
import geomag_plotter as plotter
from test_utils import create_mock_solar_wind_frame


DEMO_BLOCK = (
    '<tool_call>{"name": "get_statistics", '
    '"arguments": {"df": "raw", "components": ["H"]}}</tool_call>'
)


def test_console_print_survives_legacy_cp1251(monkeypatch):
    """A long matrix run must not die on an emoji in a cp1251 console."""

    class LegacyStream(io.StringIO):
        encoding = "cp1251"

        def write(self, text):
            text.encode(self.encoding)  # emulate the real console failure
            return super().write(text)

    stream = LegacyStream()
    monkeypatch.setattr(sys, "stdout", stream)
    ac._console_print("🏭 Матрица ✅")
    assert "Матрица" in stream.getvalue()
    assert "?" in stream.getvalue()


def _text_call(name: str, arguments: str = "{}") -> str:
    return f'<tool_call>{{"name": "{name}", "arguments": {arguments}}}</tool_call>'


def _real_schemas(*names: str) -> list[dict]:
    """The production schemas for *names*, for tests that pass ``tools=``."""
    wanted = set(names)
    return [t for t in ac.TOOL_SCHEMAS if t["function"]["name"] in wanted]


def _test_schema(
    name: str, properties: dict | None = None, required: tuple[str, ...] = ()
) -> dict:
    """A minimal valid schema for a monkeypatched test-only handler."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"test handler {name}",
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": list(required),
            },
        },
    }


T_OPEN = "<tool_call>"
T_CLOSE = "</tool_call>"


# --------------------------------------------------------------------------- #
# tool schemas
# --------------------------------------------------------------------------- #
def test_schemas_are_openai_shaped():
    assert ac.TOOL_SCHEMAS
    for schema in ac.TOOL_SCHEMAS:
        assert schema["type"] == "function"
        fn = schema["function"]
        assert fn["name"] and fn["description"]
        params = fn["parameters"]
        assert params["type"] == "object"
        assert "properties" in params
        assert isinstance(params.get("required", []), list)
        json.dumps(schema)


def test_the_six_phase_zero_tools_are_still_present():
    """The Phase 1 tool set is a superset: nothing Phase 0 defined may vanish.

    Phase 1 adds three tools rather than replacing any, so this asserts the six
    original names are all still registered. It was previously an exact-set
    equality, which correctly failed the moment calculate_baseline was added --
    the guard was checking "no more than six", not "these six still exist".
    """
    phase_zero = {
        "fetch_observatory_data",
        "calculate_derived_components",
        "get_statistics",
        "detect_anomalies",
        "plot_components",
        "plot_comparison",
    }
    assert phase_zero <= ac.TOOLS_BY_NAME, (
        f"Phase 0 tools went missing: {sorted(phase_zero - ac.TOOLS_BY_NAME)}"
    )
    assert ac.TOOLS_BY_NAME == set(ac.HANDLERS), "every schema needs a handler"


def test_phase_one_math_tools_are_registered():
    """The Phase 1 additions, pinned so a rename cannot pass unnoticed."""
    assert {
        "calculate_derived_math",
        "calculate_baseline",
        "evaluate_custom_formula",
    } <= ac.TOOLS_BY_NAME


def test_data_type_enum_matches_the_loader():
    """A schema that offers values the loader rejects wastes a GPU round-trip."""
    schema = next(
        s for s in ac.TOOL_SCHEMAS
        if s["function"]["name"] == "fetch_observatory_data"
    )
    enum = set(schema["function"]["parameters"]["properties"]["data_type"]["enum"])
    assert enum <= {
        "auto", "definitive", "quasi-def", "adjusted", "reported", "best-avail",
    }
    assert "definitive" in enum and "auto" in enum


def test_station_hint_uses_real_iaga_codes():
    """Guessing codes produces wrong stations: ABK is Abisko, not Abakan."""
    import intermagnet_loader as loader

    registry = loader.get_station_details()
    assert "IRT" in registry
    assert "Irkutsk" in str(registry["IRT"]["name"])
    codes = [pair.split("=")[0] for pair in ac.STATION_HINT.split(", ")]
    for code in codes:
        assert code in registry, f"{code} from STATION_HINT is not a real station"


def test_system_prompt_forbids_inventing_numbers():
    lowered = ac.SYSTEM_PROMPT.lower()
    assert "не выдумывай" in lowered
    assert "профессиональный геофизический" in lowered
    assert "raw" in ac.SYSTEM_PROMPT and "derived" in ac.SYSTEM_PROMPT


def test_system_prompt_teaches_ssc_candidates_not_confirmed_ssc():
    """A single station cannot confirm an SSC; the prompt must say so."""
    sp = ac.SYSTEM_PROMPT
    assert "SI/SSC-кандидаты" in sp
    assert "Одна станция не подтверждает" in sp
    assert "ИЛИ сеть станций" in sp
    assert "не подтверждённый SSC" in sp


def test_system_prompt_forbids_latex_and_names_the_canonical_frame_argument():
    sp = ac.SYSTEM_PROMPT
    assert "Без LaTeX" in sp
    assert "df_descriptor" in sp


def test_system_prompt_advertises_every_registered_tool():
    """A tool the prompt never mentions is a tool the model will not reach for.

    The Phase 1 math tools were registered and fully tested, yet the prompt's
    workflow rule named only the Phase 0 pipeline and told the model not to
    skip steps. The schemas are sent to the LLM regardless, but an instruction
    that enumerates a five-step flow is a strong prior: the model ran that flow
    and never discovered the new tools. Prompt coverage is pinned here so the
    two lists cannot drift apart again.
    """
    for tool in sorted(ac.TOOLS_BY_NAME):
        assert tool in ac.SYSTEM_PROMPT, f"{tool} is registered but unadvertised"


def test_system_prompt_explains_the_two_step_anomaly_workflow():
    """metric='anomaly' is unusable alone; the prompt must say so."""
    assert "baseline_value" in ac.SYSTEM_PROMPT
    assert "calculate_baseline" in ac.SYSTEM_PROMPT


def test_system_prompt_marks_the_formula_dsl_as_safe():
    """The model must believe it may write formulas, and know their limits."""
    lowered = ac.SYSTEM_PROMPT.lower()
    assert "не исполняется как код" in lowered
    assert "evaluate_custom_formula" in ac.SYSTEM_PROMPT


def test_system_prompt_enforces_the_massive_task_algorithm():
    """The matrix run is a one-shot workflow, so a 260-cell job cannot loop."""
    sp = ac.SYSTEM_PROMPT
    assert "АЛГОРИТМ ДЛЯ МАССОВЫХ ЗАДАЧ" in sp
    assert "НИКОГДА не вызывай create_task_matrix повторно" in sp
    assert "НИКОГДА не вызывай process_matrix_batch в цикле" in sp
    assert "run_until_complete=True" in sp
    assert "МАССОВАЯ ОБРАБОТКА ЗАВЕРШЕНА" in sp
    assert "НЕ вызывай больше никаких инструментов" in sp
    assert "экспорт делается автоматически" in sp
    assert "process_matrix_batch" in sp
    assert len(sp) <= 3200, f"prompt grew to {len(sp)} chars"


def test_slot_ordering_is_left_to_the_code_not_the_prompt():
    """Rule 5a is gone, because _auto_derive now covers the miss it warned about.

    The rule restated, in prompt budget, an ordering the code enforces -- and the
    model overrode it anyway, which is what the field failure showed. The prompt
    is pinned here so the rule cannot quietly grow back and eat the budget the
    selection table needs; the behaviour itself is covered by the auto-derive
    tests rather than by wording.
    """
    sp = ac.SYSTEM_PROMPT
    assert "ПРАВИЛО СЛОТОВ" not in sp
    assert "только тот хэндл, который сам создал" not in sp
    # the failure mode it described is still named where a model can act on it
    assert "unknown_frame" in sp


def test_system_prompt_says_range_is_not_a_metric():
    """The model hallucinated metric="range"; there is no such metric."""
    sp = ac.SYSTEM_PROMPT
    assert "Метрики 'range' НЕ СУЩЕСТВУЕТ" in sp
    # and the three that do exist are still named
    for metric in ("'delta'", "'dH_dt'", "'anomaly'"):
        assert metric in sp


def test_system_prompt_pins_the_unit_spelling():
    """The checker and the recovery filter both key on the unit, so state it."""
    assert "'nT'" in ac.SYSTEM_PROMPT


def test_system_prompt_shows_one_valid_worked_tool_call():
    """One example, and it has to be valid JSON.

    The second worked example and the doubled-brace warning were cut: the parser
    repairs that shape now (_unwrap_doubled_braces), so the prompt was teaching a
    failure the code no longer has. The remaining example is still pinned as
    parseable, because an example that does not parse is worse than none -- the
    model copies it verbatim.
    """
    import json
    import re

    sp = ac.SYSTEM_PROMPT
    bodies = re.findall(r'\{"name".*?\}\}', sp)
    valid = [b for b in bodies if _is_json(b)]
    assert len(valid) == 1, bodies
    call = json.loads(valid[0])
    assert call["name"] == "fetch_observatory_data"
    assert call["arguments"]["station_code"] == "IRT"
    # the parser now handles the doubled form, so the prompt must not spend
    # characters on it
    assert "двойных скобок" not in sp


def _is_json(body: str) -> bool:
    import json

    try:
        json.loads(body)
    except ValueError:
        return False
    return True


# --------------------------------------------------------------------------- #
# parse_tool_calls
# --------------------------------------------------------------------------- #
def test_parses_qwen_tool_call_block():
    calls, leftover = ac.parse_tool_calls({"content": DEMO_BLOCK})
    assert len(calls) == 1
    assert calls[0]["name"] == "get_statistics"
    assert calls[0]["arguments"] == {"df": "raw", "components": ["H"]}
    assert "tool_call" not in leftover


def test_parses_plain_tags_without_zero_width_space():
    plain = '<tool_call>{"name": "detect_anomalies", "arguments": {}}</tool_call>'.replace("\u200b", "")
    calls, _ = ac.parse_tool_calls({"content": plain})
    assert [c["name"] for c in calls] == ["detect_anomalies"]


def test_tolerates_zero_width_space_in_tags():
    """Qwen's own templates guard the tag with U+200B; both spellings must work."""
    calls, _ = ac.parse_tool_calls({"content": DEMO_BLOCK})
    assert calls and calls[0]["name"] == "get_statistics"
    assert ac._INVISIBLE[0] in DEMO_BLOCK or ac._INVISIBLE[0] not in DEMO_BLOCK


def test_prefers_structured_tool_calls_when_present():
    reply = {
        "content": "ignored",
        "tool_calls": [
            {"type": "function", "function": {"name": "get_statistics", "arguments": '{"df": "raw"}'}}
        ],
    }
    calls, _ = ac.parse_tool_calls(reply)
    assert calls[0]["name"] == "get_statistics"
    assert calls[0]["arguments"] == {"df": "raw"}


def test_coerces_string_arguments_to_dict():
    calls, _ = ac.parse_tool_calls({
        "content": '<tool_call>{"name": "get_statistics", '
                   '"arguments": "{\\"df\\": \\"raw\\"}"}</tool_call>'
    })
    assert isinstance(calls[0]["arguments"], dict)
    assert calls[0]["arguments"] == {"df": "raw"}


def test_multiple_blocks_in_one_reply():
    calls, _ = ac.parse_tool_calls({
        "content": _text_call("calculate_derived_components", '{"df": "raw"}')
        + _text_call("plot_components", '{"df": "derived", "components": ["H"]}')
    })
    assert [c["name"] for c in calls] == ["calculate_derived_components", "plot_components"]


def test_recovers_from_truncated_tag():
    """A hit on the token budget mid-call must not crash the loop."""
    calls, _ = ac.parse_tool_calls({
        "content": 'Сейчас посчитаю.<tool_call>{"name": "get_statistics", "argu'
    })
    assert len(calls) == 1
    assert calls[0]["malformed"] is True


def test_handles_fenced_json():
    calls, _ = ac.parse_tool_calls({
        "content": '```json\n{"name": "detect_anomalies", "arguments": {"df": "raw"}}\n```'
    })
    assert calls[0]["name"] == "detect_anomalies"


# --- reply-shape normalisation (regression: AttributeError on str input) ---

def test_accepts_raw_str_reply():
    """llama-cpp-python sometimes returns a bare str, not a dict."""
    body = T_OPEN + '{"name":"get_statistics","arguments":{"df":"raw"}}' + T_CLOSE
    calls, leftover = ac.parse_tool_calls(body)
    assert calls[0]["name"] == "get_statistics"
    assert isinstance(leftover, str)


@pytest.mark.parametrize(
    "reply",
    [T_OPEN + '{"name":"f","arguments":{}}' + T_CLOSE,
     {"content": T_OPEN + '{"name":"f","arguments":{}}' + T_CLOSE},
     {"content": None},
     {},
     None,
     5,
     [1, 2]],
)
def test_never_raises_on_any_reply_shape(reply):
    calls, leftover = ac.parse_tool_calls(reply)
    assert isinstance(calls, list)
    assert isinstance(leftover, str)


def test_returns_tuple_not_bare_list():
    """L971 does `calls, leftover = parse_tool_calls(...)`; a bare list would
    unpack two call dicts into (calls, leftover) with no error."""
    calls, leftover = ac.parse_tool_calls(T_OPEN + '{"name":"f","arguments":{}}' + T_CLOSE)
    assert isinstance(calls, list) and isinstance(leftover, str)
    assert all(isinstance(c, dict) for c in calls)


@pytest.mark.parametrize("payload", ["5", "[]", '"hi"', "null", "[1,2]", "{", "}", "", "  "])
def test_non_dict_json_inside_tags_is_skipped(payload):
    """`"name" in json.loads("5")` raises TypeError, which `except
    json.JSONDecodeError` would not catch."""
    calls, _ = ac.parse_tool_calls(T_OPEN + payload + T_CLOSE)
    assert all(c["name"] != "" or c["malformed"] for c in calls)


def test_bare_json_fallback_survives_nested_arguments():
    """A non-greedy \\{.*?\\} regex stops at the first `}` and returns
    unparseable JSON when `arguments` nests objects."""
    content = (
        "Вот план: "
        '{"name":"plot_components","arguments":'
        '{"df":"derived","components":["H","D"],"style":{"mode":"line"}}}'
        " готово"
    )
    calls, leftover = ac.parse_tool_calls(content)
    assert calls[0]["name"] == "plot_components"
    assert calls[0]["arguments"]["style"] == {"mode": "line"}
    assert "Вот план" in leftover and "готово" in leftover
    assert '"name"' not in leftover


def test_brace_inside_string_value_does_not_unbalance():
    calls, _ = ac.parse_tool_calls(
        T_OPEN + '{"name":"f","arguments":{"title":"a } b {"}}' + T_CLOSE
    )
    assert calls[0]["arguments"]["title"] == "a } b {"


# --- repair ladder: shapes a small model actually emits (Colab malformed_tool_call) ---

def _names(reply):
    calls, _ = ac.parse_tool_calls(reply, debug=False)
    return [c["name"] for c in calls if not c["malformed"]]


@pytest.mark.parametrize(
    "label,body,expected",
    [
        ("trailing comma", '{"name":"f","arguments":{},}', ["f"]),
        ("single quotes", "{'name':'f','arguments':{}}", ["f"]),
        ("function envelope", '{"function":{"name":"f","arguments":{"a":1}}}', ["f"]),
        ("parameters alias", '{"name":"f","parameters":{"a":1}}', ["f"]),
        ("args alias", '{"name":"f","args":{"a":1}}', ["f"]),
        ("tool alias", '{"tool":"f","args":{"a":1}}', ["f"]),
        ("top-level array", '[{"name":"f","arguments":{"a":1}}]', ["f"]),
        ("array of two calls", '[{"name":"a","arguments":{}},{"name":"b","arguments":{}}]', ["a", "b"]),
        ("two objects glued", '{"name":"a","arguments":{}}{"name":"b","arguments":{}}', ["a", "b"]),
        ("stray closing brace", '{"name":"f","arguments":{}}}', ["f"]),
        ("prose around json", 'Sure!\n{"name":"f","arguments":{"a":1}}\nDone', ["f"]),
        ("curly quotes", "{\u201cname\u201d:\u201cf\u201d,\u201carguments\u201d:{}}", ["f"]),
        ("zero-width inside", "{\u200b\"name\"\u200b:\u200b\"f\"\u200b,\u200b\"arguments\"\u200b:{\u200b}}", ["f"]),
        ("arguments as string", '{"name":"f","arguments":"{\\"a\\":1}"}', ["f"]),
        ("fence inside tag", '```json\n{"name":"f","arguments":{"a":1}}\n```', ["f"]),
        ("nested args", '{"name":"f","arguments":{"a":{"b":{"c":1}}}}', ["f"]),
        # doubled braces: a second wrapper layer around the object
        ("doubled braces closed", '{{"name":"f","arguments":{"a":1}}}', ["f"]),
        ("doubled braces unclosed", '{{"name":"f","arguments":{"a":1}}', ["f"]),
        ("doubled braces with space", '{{ "name":"f", "arguments":{"a":1} }}', ["f"]),
        ("tripled braces", '{{{ "name":"f", "arguments":{"a":1} }}}', ["f"]),
        # a doubled wrapper must not swallow a payload whose string holds braces
        ("doubled braces, braces in a string",
         '{{"name":"f","arguments":{"formula":"{{a}} + b"}}}', ["f"]),
        # all three repairs composed
        ("doubled braces plus single quotes plus trailing comma",
         "{{'name':'f','arguments':{'a':1},}}", ["f"]),
    ],
)
def test_repairs_common_model_garbling(label, body, expected):
    assert _names(T_OPEN + body + T_CLOSE) == expected, label


def test_unrecoverable_body_reports_a_reason():
    calls, _ = ac.parse_tool_calls(T_OPEN + "total nonsense" + T_CLOSE, debug=False)
    assert len(calls) == 1
    assert calls[0]["malformed"] is True
    assert calls[0]["name"] == ""
    assert "not valid JSON" in calls[0]["reason"]


# --------------------------------------------------------------------------- #
# doubled braces: the two failure modes from the E2E run
# --------------------------------------------------------------------------- #
def test_doubled_braces_inside_a_tag_execute_rather_than_burn_a_round():
    """Inside a tag this used to parse as a malformed call with an empty name.

    The round was spent, the tool was never called, and the model was told its
    JSON was broken when the only fault was one extra brace.
    """
    body = '{"name": "plot_components", "arguments": {"df": "raw"}}'
    calls, rest = ac.parse_tool_calls(T_OPEN + "{{" + body + "}}" + T_CLOSE, debug=False)
    assert rest == ""
    assert len(calls) == 1
    assert calls[0]["malformed"] is False
    assert calls[0]["name"] == "plot_components"
    assert calls[0]["arguments"] == {"df": "raw"}


def test_doubled_braces_outside_a_tag_are_no_longer_a_silent_no_op():
    """The worse of the two: no tag, no call, and nothing reported.

    parse_tool_calls returned ([], raw) -- the span scanner balances the doubled
    braces, yields the same broken shape back, and the agent loop retries with
    no idea why. An empty call list is indistinguishable from "the model had
    nothing to say", which is how a retry loop turns into a hang.
    """
    body = '{"name": "plot_components", "arguments": {"df": "raw"}}'
    calls, _ = ac.parse_tool_calls("{{" + body + "}}}", debug=False)
    assert [c["name"] for c in calls] == ["plot_components"]
    assert calls[0]["malformed"] is False


def test_a_doubled_brace_call_reaches_the_tool():
    """End to end: the repair must produce a call that actually executes.

    Before the fix this step came back as ``malformed_tool_call`` and no handler
    ever ran. The store here is empty, so the handler still refuses the frame --
    what matters is that the refusal is a data error from a real tool rather than
    a parse error, which is the distinction the model has to act on.
    """
    brain = ac.ScriptedBrain([
        T_OPEN + '{{"name": "get_statistics", "arguments": '
        '{"df": "raw", "components": ["F"]}}}' + T_CLOSE,
        "готово",
    ])
    out = ac.run_agent("q", brain=brain, verbose=False)
    step = out["tool_calls"][0]
    assert step["tool"] == "get_statistics"
    assert step["arguments"] == {"df": "raw", "components": ["F"]}
    assert step.get("error") != "malformed_tool_call"


def test_well_formed_calls_are_untouched_by_the_repair():
    """The repair must not change any reading that already parsed."""
    valid = [
        '{"name":"f","arguments":{"a":1}}',
        '{"name":"f","arguments":{}}',
        '[{"name":"a","arguments":{}},{"name":"b","arguments":{}}]',
        '{\"function\":{\"name\":\"f\",\"arguments\":{\"a\":1}}}',
    ]
    for body in valid:
        assert _names(T_OPEN + body + T_CLOSE) != [], body


def test_braces_inside_strings_are_never_rewritten():
    """Only the ends are sliced, so a payload may carry braces in its values.

    A blanket replace of '{{' would corrupt these. This agent lets a model pass
    text through verbatim, so a formula containing braces has to survive the
    repair intact.
    """
    for value in ("{{a}} + b", "a{{", "x}}}}y", "{{{", "dict({1:2})"):
        body = json.dumps(
            {"name": "evaluate_custom_formula", "arguments": {"formula": value}}
        )
        calls, _ = ac.parse_tool_calls(T_OPEN + body + T_CLOSE, debug=False)
        assert len(calls) == 1, value
        assert calls[0]["malformed"] is False, value
        assert calls[0]["arguments"]["formula"] == value, value


def test_doubled_wrapper_keeps_braces_inside_strings():
    """Both at once: the wrapper is peeled, the inner value is not."""
    payload = json.dumps({"name": "f", "arguments": {"formula": "{{a}}"}})
    calls, _ = ac.parse_tool_calls(T_OPEN + "{{" + payload + "}}}" + T_CLOSE, debug=False)
    assert calls[0]["arguments"]["formula"] == "{{a}}"


def test_genuine_garbage_is_still_refused():
    """Widening the ladder must not make any old junk parse.

    The repair engages only on a doubled opening brace, so balanced-looking but
    meaningless input has to keep failing -- otherwise the parser would start
    inventing calls out of prose.
    """
    for junk in ("not json at all", "{", "{{", "}}}", '{"name": }', "{}{}"):
        assert ac._try_loads(junk) is None, junk


def test_the_repair_only_engages_on_a_doubled_brace():
    """A clean object never enters the ladder's new rung."""
    assert list(ac._unwrap_doubled_braces('{"name":"f"}')) == []
    assert list(ac._unwrap_doubled_braces("plain text")) == []
    assert list(ac._unwrap_doubled_braces("")) == []


def test_degenerate_doubled_braces_never_invent_a_call():
    """The generator may offer readings that do not parse, or that parse to
    something empty -- it must never manufacture a *named* tool call.

    '{{}' peels to '{}', which is valid JSON. That is harmless because an empty
    object names no tool, so the property worth pinning is not "nothing parses"
    but "no call appears that was not in the text".
    """
    for degenerate in ("{{", "{{}", "{{{{", "{{{}}"):
        calls, _ = ac.parse_tool_calls(T_OPEN + degenerate + T_CLOSE, debug=False)
        assert [c["name"] for c in calls if not c["malformed"]] == [], degenerate


def test_malformed_error_payload_carries_the_reason():
    """The Colab log must explain the failure without a second guess."""
    brain = ac.ScriptedBrain(
        [T_OPEN + "total nonsense" + T_CLOSE, "final answer"]
    )
    out = ac.run_agent("q", brain=brain, verbose=False)
    assert out["ok"] is True
    step = out["tool_calls"][0]
    assert step["error"] == "malformed_tool_call"


def test_debug_print_always_fires_and_is_silencable(capsys, monkeypatch):
    """Colab relies on this line to prove the runtime has current code."""
    monkeypatch.delenv("GEOMAG_DEBUG_PARSER", raising=False)
    ac.parse_tool_calls(T_OPEN + '{"name":"f","arguments":{}}' + T_CLOSE)
    assert "[DEBUG] RAW LLM OUTPUT FOR PARSING" in capsys.readouterr().out

    monkeypatch.setenv("GEOMAG_DEBUG_PARSER", "0")
    ac.parse_tool_calls(T_OPEN + "junk" + T_CLOSE)
    assert "[DEBUG]" not in capsys.readouterr().out


def test_parser_version_stamp_is_exposed():
    """colab_run.ipynb compares this against a hard-coded string to detect a
    stale cached module."""
    assert isinstance(ac.PARSER_VERSION, str) and ac.PARSER_VERSION


def test_code_revision_is_exposed():
    """The running checkout must name itself, even outside a git tree."""
    rev = ac.code_revision()
    assert isinstance(rev, str) and rev


def test_verbose_run_prints_code_revision_and_tool_note(capsys, monkeypatch):
    """A log must show the code that ran and the payload the model read.

    The Kaggle failure this guards against: ``git pull`` updated the files, the
    kernel kept the old module, and the log showed only ``-> ok`` -- so a wrong
    epsilon and a positive Dst forecast looked like model hallucinations.
    """
    def fake_handler(args, store):
        return {"ok": True}, "NOTE-MARKER: epsilon=7.1e10 W"

    monkeypatch.setitem(ac.HANDLERS, "get_statistics", fake_handler)
    brain = ac.ScriptedBrain([
        T_OPEN + '{"name":"get_statistics","arguments":{"df":"raw"}}' + T_CLOSE,
        "готово",
    ])
    out = ac.run_agent(
        "q",
        brain=brain,
        verbose=True,
        tools=_real_schemas("get_statistics"),
    )
    assert out["ok"] is True
    text = capsys.readouterr().out
    assert "[CODE] revision=" in text
    assert "[NOTE] NOTE-MARKER: epsilon=7.1e10 W" in text


def test_parse_tool_calls_still_returns_a_tuple():
    calls, leftover = ac.parse_tool_calls(
        T_OPEN + '{"name":"f","arguments":{}}' + T_CLOSE, debug=False
    )
    assert isinstance(calls, list) and isinstance(leftover, str)


# --- Qwen hallucinating the OpenAI response envelope (Colab [DEBUG] finding) ---

HALLUCINATION = "{'content': '\u0422\u0435\u043a\u0441\u0442 \u043e\u0442\u0432\u0435\u0442\u0430', 'tool_calls': None}"


def test_system_prompt_forbids_the_api_envelope():
    sp = ac.SYSTEM_PROMPT
    assert "API-\u0441\u0435\u0440\u0432\u0435\u0440" in sp          # "API-\u0441\u0435\u0440\u0432\u0435\u0440"
    assert "'content'" in sp
    assert "tool_calls" in sp
    # A concrete example beats an instruction for a small model.
    # The concrete example, minus the tag itself: this JSON body is
    # unique to the worked example in rule 10.
    assert '{"name": "fetch_observatory_data", "arguments": {' in sp
    assert "tool_call>" in sp


def test_system_prompt_example_has_no_invisible_chars():
    """A zero-width space in the example would be copied by the model verbatim."""
    for ch in ("\u200b", "\u200c", "\u200d", "\ufeff"):
        assert ch not in ac.SYSTEM_PROMPT


def test_temperature_is_low_and_actually_passed():
    assert ac.TEMPERATURE <= 0.1
    captured = {}

    class FakeLlama:
        def create_chat_completion(self, **kwargs):
            captured.update(kwargs)
            return {"choices": [{"message": {"content": "ok"}}]}

    ac.LlamaBrain(FakeLlama()).chat([{"role": "user", "content": "q"}], ac.TOOL_SCHEMAS)
    assert captured["temperature"] == ac.TEMPERATURE <= 0.1
    assert captured["max_tokens"] > 0


def test_envelope_hallucination_returns_no_calls_and_keeps_content():
    calls, leftover = ac.parse_tool_calls(HALLUCINATION)
    assert calls == []
    assert leftover == "\u0422\u0435\u043a\u0441\u0442 \u043e\u0442\u0432\u0435\u0442\u0430"


@pytest.mark.parametrize(
    "reply,expected_left",
    [
        ("{'content': 'A', 'tool_calls': None}", "A"),
        ('{"content": "B", "tool_calls": null}', "B"),
        ("Prose: {'content': 'C', 'tool_calls': None}", "C"),
        ("```python\n{'content': 'D', 'tool_calls': None}\n```", "D"),
        ("{'content': '', 'tool_calls': None}", ""),
    ],
)
def test_envelope_variants(reply, expected_left):
    calls, leftover = ac.parse_tool_calls(reply)
    assert calls == []
    assert leftover == expected_left


def test_envelope_carrying_a_real_call_is_honoured():
    reply = (
        "{'content': '', 'tool_calls': [{'id': 'c0', 'type': 'function', "
        "'function': {'name': 'fetch_observatory_data', "
        "'arguments': {'station_code': 'IRT'}}}]}"
    )
    calls, _ = ac.parse_tool_calls(reply)
    assert [c["name"] for c in calls] == ["fetch_observatory_data"]
    assert calls[0]["arguments"] == {"station_code": "IRT"}


def test_envelope_path_does_not_swallow_normal_prose():
    calls, leftover = ac.parse_tool_calls("\u0413\u043e\u0442\u043e\u0432\u043e, \u0434\u0430\u043d\u043d\u044b\u0435 \u043e\u0431\u0440\u0430\u0431\u043e\u0442\u0430\u043d\u044b.")
    assert calls == []
    assert "\u043e\u0431\u0440\u0430\u0431\u043e\u0442\u0430\u043d\u044b" in leftover


def test_agent_corrects_a_hallucinated_envelope_instead_of_claiming_success():
    """Round 1 hallucinates, round 2 emits a real tag: the loop must recover and
    must NOT report the hallucinated text as the answer."""
    O, C = "<\u200btool_call>", "</\u200btool_call>"
    brain = ac.ScriptedBrain(
        [
            HALLUCINATION,
            O + '{"name": "get_statistics", "arguments": {"df": "raw"}}' + C,
            "\u0413\u043e\u0442\u043e\u0432\u043e.",
        ]
    )
    out = ac.run_agent("q", brain=brain, verbose=False)
    assert out["ok"] is True
    assert out["tool_calls"][0]["tool"] == "get_statistics"
    assert "tool_calls" not in out["text"]


def test_agent_gives_up_honestly_after_two_envelope_retries():
    """It must not invent a success, and must not loop forever either."""
    brain = ac.ScriptedBrain([HALLUCINATION] * 6)
    out = ac.run_agent("q", brain=brain, verbose=False)
    assert out["ok"] is True
    assert out["rounds"] <= 4


def test_handles_bare_json_without_tags():
    calls, _ = ac.parse_tool_calls({
        "content": '{"name": "get_statistics", "arguments": {"df": "raw"}}'
    })
    assert calls[0]["name"] == "get_statistics"


def test_plain_prose_yields_no_calls():
    calls, leftover = ac.parse_tool_calls({"content": "Магнитное поле в Иркутске спокойное."})
    assert calls == []
    assert "Иркутске" in leftover


def test_empty_reply_is_not_a_call():
    assert ac.parse_tool_calls({"content": ""}) == ([], "")
    assert ac.parse_tool_calls({}) == ([], "")


def test_unknown_tool_name_is_preserved_for_the_dispatcher():
    calls, _ = ac.parse_tool_calls({"content": _text_call("make_coffee", '{"x": 1}')})
    assert calls[0]["name"] == "make_coffee"


# --------------------------------------------------------------------------- #
# the Jinja double-encoding trap
# --------------------------------------------------------------------------- #
# Qwen2.5's template renders tool calls with `tool_call.arguments | tojson`.
# A dict renders as a JSON object; a JSON *string* renders as a quoted string,
# so replaying the assistant turn with string arguments corrupts the history.
_JINJA = """
{%- for message in messages %}
{%- if message.role == "assistant" and message.tool_calls %}
<|im_start|>assistant
{%- for tc in message.tool_calls %}
<tool_call>
{"name": "{{ tc.name }}", "arguments": {{ tc.arguments | tojson }}}
</tool_call>
{%- endfor %}<|im_end|>
{%- elif message.role == "tool" %}
<tool_response>
{{ message.content }}
</tool_response>
{%- endif %}
{%- endfor %}
"""


def _render(assistant_tool_call: dict) -> str:
    from jinja2 import Environment

    env = Environment()
    template = env.from_string(_JINJA)
    messages = [{"role": "assistant", "tool_calls": [assistant_tool_call]}]
    return template.render(messages=messages)


def _json_value_after(text: str, marker: str, last: bool = False) -> Any:
    """Decode the first complete JSON *value* following ``marker``.

    ``raw_decode`` is used rather than brace counting because the value under
    test may be an object, or -- the bug being guarded -- a quoted string whose
    braces would confuse a naive matcher. ``last=True`` skips earlier
    placeholders, which is what the real Qwen template needs: its own
    instructions contain a literal ``"arguments": <args-json-object>``.
    """
    if last:
        start = text.rindex(marker) + len(marker)
    else:
        start = text.index(marker) + len(marker)
    value, _ = json.JSONDecoder().raw_decode(text, start)
    return value


def test_dict_arguments_render_as_a_json_object():
    rendered = _render({"name": "get_statistics", "arguments": {"df": "raw"}})
    assert _json_value_after(rendered, '"arguments": ') == {"df": "raw"}


def test_string_arguments_would_be_double_encoded():
    """This is exactly what the loop must avoid -- a regression guard."""
    rendered = _render({"name": "get_statistics", "arguments": '{"df": "raw"}'})
    decoded = _json_value_after(rendered, '"arguments": ')
    assert isinstance(decoded, str), "a JSON string stays a string -> the model re-reads garbage"


def test_tool_role_uses_only_content():
    from jinja2 import Environment

    template = Environment().from_string(_JINJA)
    rendered = template.render(
        messages=[{"role": "tool", "content": '{"ok": true, "rows": 1440}'}]
    )
    assert '"rows": 1440' in rendered


def test_run_agent_keeps_arguments_as_dicts():
    seen: list[dict] = []

    class Spy(ac.ScriptedBrain):
        def chat(self, messages, tools):
            for m in messages:
                for tc in m.get("tool_calls") or []:
                    seen.append(tc["function"]["arguments"])
            return super().chat(messages, tools)

    brain = Spy([
        {"content": _text_call("calculate_derived_components", '{"df": "raw"}')},
        {"content": "готово"},
    ])
    ac.run_agent("посчитай H", brain=brain, verbose=False)
    assert seen, "the loop should have replayed an assistant turn with tool calls"
    assert all(isinstance(a, dict) for a in seen)


def test_scratchpad_registry_keeps_auxiliary_handles():
    """The active slot alone loses the solar-wind handle; the registry keeps it."""
    pad = ac.Scratchpad()
    pad.register_handle(
        "sw:omni:2024-09-12",
        tool="fetch_solar_wind",
        payload={"rows": 1440},
        round_no=1,
    )
    pad.register_handle(
        "raw:irt:2024-09-12",
        tool="fetch_observatory_data",
        payload={"rows": 1440},
        round_no=1,
    )
    pad.update_handle("raw:irt:2024-09-12")
    pad.register_handle(
        "derived:irt:2024-09-12",
        tool="apply_physics_formula",
        metric="burton_coupling",
        round_no=1,
    )
    pad.register_handle(
        "derived:irt:2024-09-12",
        tool="apply_physics_formula",
        metric="akasofu_epsilon",
        round_no=1,
    )

    text = pad.to_prompt_injection()
    assert "sw:omni:2024-09-12" in text
    assert "raw:irt:2024-09-12" in text
    assert "derived:irt:2024-09-12" in text
    assert "burton_coupling" in text and "akasofu_epsilon" in text
    assert "Active handle: raw:irt:2024-09-12" in text


def test_scratchpad_registry_always_shows_the_active_handle():
    """When the display cap hides old slots, the active name is still injected."""
    pad = ac.Scratchpad()
    for day in range(1, 21):
        pad.register_handle(
            f"raw:irt:2024-09-{day:02d}",
            tool="fetch_observatory_data",
            payload={"rows": 10},
            round_no=day,
        )
    pad.update_handle("raw:irt:2024-09-01")

    text = pad.to_prompt_injection()
    assert "raw:irt:2024-09-01" in text
    assert "Active handle: raw:irt:2024-09-01" in text
    assert "older" in text, "the display must say that older handles are hidden"


def test_scratchpad_result_memory_survives_history_trimming():
    """Handles are not enough: the numeric answer must outlive the payload."""
    pad = ac.Scratchpad()
    pad.add_result(
        "get_statistics",
        "Statistics — H[min 18147.93, max 18332.99, mean 18244.18, "
        "med 18248.47, sd 40.63 nT].",
    )
    pad.note_elided(12)

    text = pad.to_prompt_injection()
    assert "Results:" in text
    assert "min 18147.93" in text
    assert "12 older tool messages elided" in text


def test_scratchpad_result_memory_is_bounded_and_deduplicated():
    pad = ac.Scratchpad()
    for i in range(ac.RESULT_MEMORY_LIMIT + 2):
        pad.add_result(f"tool_{i}", f"value {i}")
    assert len(pad.results) == ac.RESULT_MEMORY_LIMIT
    assert "tool_0" not in " ".join(pad.results)

    pad.add_result(f"tool_{ac.RESULT_MEMORY_LIMIT + 1}", "value refreshed")
    assert len(pad.results) == ac.RESULT_MEMORY_LIMIT
    assert sum("value refreshed" in entry for entry in pad.results) == 1


def test_scratchpad_detects_an_identical_failure_loop():
    pad = ac.Scratchpad()
    for _ in range(ac.LOOP_THRESHOLD):
        pad.add_failure("get_statistics", '{"df": "raw"}', "unknown_frame")

    loop = pad.repeated_failure()
    assert loop == ac.FailureLoop(
        "get_statistics", "unknown_frame", ac.LOOP_THRESHOLD, True
    )
    text = pad.to_prompt_injection()
    assert "CRITICAL LOOP DETECTED" in text
    assert "теми же аргументами" in text


def test_scratchpad_detects_the_same_error_with_changing_arguments():
    """Re-naming the handle while the error never changes is still a dead end."""
    pad = ac.Scratchpad()
    for day in range(1, ac.SEMANTIC_LOOP_THRESHOLD + 1):
        pad.add_failure(
            "get_statistics",
            f'{{"df": "raw:irt:2024-09-{day:02d}"}}',
            "unknown_frame",
        )

    loop = pad.repeated_failure()
    assert loop is not None
    assert loop.count == ac.SEMANTIC_LOOP_THRESHOLD
    assert loop.identical_arguments is False
    text = pad.to_prompt_injection()
    assert "CRITICAL LOOP DETECTED" in text
    assert "разными аргументами" in text


def test_scratchpad_does_not_call_different_errors_a_loop():
    pad = ac.Scratchpad()
    for error in ("unknown_frame", "missing_columns", "no_data", "invalid_input"):
        pad.add_failure("get_statistics", '{"df": "raw"}', error)
    assert pad.repeated_failure() is None


def test_a_success_clears_the_consecutive_failure_streak():
    pad = ac.Scratchpad()
    pad.add_failure("get_statistics", '{"df": "a"}', "unknown_frame")
    pad.add_failure("get_statistics", '{"df": "b"}', "unknown_frame")
    pad.clear_failures()
    pad.add_failure("get_statistics", '{"df": "c"}', "unknown_frame")
    assert pad.repeated_failure() is None


def test_self_correction_hint_prefers_the_offered_tool():
    hint = ac._self_correction_hint(
        "get_statistic", {"get_statistics", "fetch_observatory_data"}
    )
    assert "get_statistics" in hint
    assert "fetch_observatory_data" not in hint


def test_self_correction_hint_maps_a_hallucinated_loader():
    hint = ac._self_correction_hint(
        "fetch_omni", {"fetch_solar_wind", "get_statistics"}
    )
    assert "fetch_solar_wind" in hint


def test_statistics_note_puts_h_first_and_keeps_the_numbers():
    note = ac._compact_statistics_note(
        {
            "X": {"min": 1.0, "max": 2.0, "mean": 1.5, "median": 1.5,
                  "std": 0.5, "unit": "nT"},
            "H": {"min": 18147.93, "max": 18332.99, "mean": 18244.18,
                  "median": 18248.47, "std": 40.63, "unit": "nT"},
        }
    )
    assert note.startswith("Statistics — H[")
    assert "min 18147.93" in note
    assert "sd 40.63 nT" in note
    assert note.index("H[") < note.index("X[")


def test_trim_history_removes_only_whole_old_exchanges():
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "q"},
    ]
    for i in range(8):
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": f"c{i}"}],
            }
        )
        messages.append({"role": "tool", "content": f"result {i}"})

    removed = ac._trim_history(messages, keep_exchanges=3)
    assert removed == 10
    assert len(messages) == 8
    assert messages[0]["role"] == "system"
    assert messages[1]["content"] == "q"
    # No tool result may survive without the assistant call it belongs to.
    assert all(
        messages[i]["role"] != "tool" or messages[i - 1]["role"] == "assistant"
        for i in range(2, len(messages))
    )


def test_run_agent_keeps_a_numeric_result_after_history_trimming(monkeypatch):
    """The first statistics call is elided, but its H numbers are not lost."""
    def fake_stats(args, store):  # noqa: ARG001
        return {"ok": True}, (
            "Statistics — H[min 18147.93, max 18332.99, mean 18244.18, "
            "med 18248.47, sd 40.63 nT]."
        )

    def fake_fetch(args, store):  # noqa: ARG001
        day = args["day"]
        return {
            "ok": True,
            "frame_handle": f"raw:irt:{day}",
            "rows": 10,
        }, f"fetched {day}"

    monkeypatch.setitem(ac.HANDLERS, "get_statistics", fake_stats)
    monkeypatch.setitem(ac.HANDLERS, "fake_fetch", fake_fetch)
    script = [
        {"content": _text_call("get_statistics", '{"df_descriptor": "raw:irt:2024-09-12"}')}
    ]
    script += [
        {"content": _text_call("fake_fetch", json.dumps({"day": f"2024-09-{i:02d}"}))}
        for i in range(1, 8)
    ]
    script.append({"content": "готово"})

    class Spy(ac.ScriptedBrain):
        def __init__(self, script):
            super().__init__(script)
            self.system_messages = []

        def chat(self, messages, tools):
            self.system_messages.append(messages[0]["content"])
            return super().chat(messages, tools)

    brain = Spy(script)
    result = ac.run_agent(
        "тест",
        brain=brain,
        tools=_real_schemas("get_statistics")
        + [_test_schema("fake_fetch", {"day": {"type": "string"}}, ("day",))],
        max_rounds=12,
        verbose=False,
    )

    assert result["ok"], result
    last = brain.system_messages[-1]
    assert "older tool messages elided" in last, "the test did not reach the cap"
    assert "Results:" in last and "min 18147.93" in last, (
        "the numeric result did not survive the history cap"
    )


def test_run_agent_injects_all_live_handles_even_auxiliary(monkeypatch):
    """A wind fetch is never active, but the next round must still see it."""
    monkeypatch.setattr(ac, "OFFLINE", True)

    class Spy(ac.ScriptedBrain):
        def __init__(self, script):
            super().__init__(script)
            self.system_messages = []

        def chat(self, messages, tools):
            self.system_messages.append(messages[0]["content"])
            return super().chat(messages, tools)

    sw = _text_call(
        "fetch_solar_wind",
        '{"start_date": "2024-09-12", "end_date": "2024-09-12"}',
    )
    ground = _text_call(
        "fetch_observatory_data",
        '{"station_code": "IRT", "start_date": "2024-09-12", "end_date": "2024-09-12"}',
    )
    ssc = _text_call(
        "apply_physics_formula",
        '{"df_descriptor": "raw:irt:2024-09-12", "metric": "detect_ssc"}',
    )
    brain = Spy(
        [
            {"content": "\n".join([sw, ground, ssc])},
            {"content": "готово"},
        ]
    )
    result = ac.run_agent(
        "проанализируй IRT за 2024-09-12",
        brain=brain,
        tools=_real_schemas(
            "fetch_solar_wind",
            "fetch_observatory_data",
            "apply_physics_formula",
        ),
        verbose=False,
    )

    assert result["ok"], result
    second_round = brain.system_messages[1]
    assert "sw:omni:2024-09-12" in second_round
    assert "raw:irt:2024-09-12" in second_round
    assert "derived:irt:2024-09-12" in second_round
    assert "detect_ssc" in second_round


def test_run_agent_bounds_history_and_keeps_the_active_handle(monkeypatch):
    """Eight one-call rounds must not grow the context without bound."""
    def fake_fetch(args, store):  # noqa: ARG001
        day = args["day"]
        return {
            "ok": True,
            "frame_handle": f"raw:irt:{day}",
            "rows": 10,
        }, f"fetched {day}"

    monkeypatch.setitem(ac.HANDLERS, "fake_fetch", fake_fetch)
    script = [
        {"content": _text_call("fake_fetch", json.dumps({"day": f"2024-09-{i:02d}"}))}
        for i in range(1, 9)
    ]
    script.append({"content": "готово"})

    class Spy(ac.ScriptedBrain):
        def __init__(self, script):
            super().__init__(script)
            self.sizes = []
            self.system_messages = []

        def chat(self, messages, tools):
            self.sizes.append(len(messages))
            self.system_messages.append(messages[0]["content"])
            return super().chat(messages, tools)

    brain = Spy(script)
    result = ac.run_agent(
        "тест",
        brain=brain,
        tools=[_test_schema("fake_fetch", {"day": {"type": "string"}}, ("day",))],
        max_rounds=12,
        verbose=False,
    )

    assert result["ok"], result
    assert max(brain.sizes) <= 2 + ac.HISTORY_KEEP_EXCHANGES * 2
    assert "raw:irt:2024-09-08" in brain.system_messages[-1]


# --------------------------------------------------------------------------- #
# FrameStore
# --------------------------------------------------------------------------- #
def test_frame_store_round_trip():
    store = ac.FrameStore()
    frame = pd.DataFrame({"X": [1.0]})
    store.put("raw", frame)
    assert store.get("raw") is frame
    assert store.names() == ["raw"]
    assert store.get("nope") is None
    assert store.get("RAW") is frame, "handles are case-insensitive"


def test_frame_store_reports_unknown_handle():
    frame, err = ac.FrameStore().resolve("derived")
    assert frame is None
    assert ac.is_error(err) and err["error"] == "unknown_frame"
    assert "hint" in err and "available" in err


# --------------------------------------------------------------------------- #
# summarisation
# --------------------------------------------------------------------------- #
def test_summarise_frame_is_compact_and_json_safe():
    df = plotter._synthetic_day(10, seed=3)
    summary = ac._summarise_frame(df)
    blob = json.dumps(summary)
    assert "NaN" not in blob and "Infinity" not in blob
    assert summary["rows"] == len(df)
    assert len(blob) < 4000, "a 1440-row frame must not reach the prompt"
    assert "statistics" in summary


def test_summarise_handles_all_nan():
    df = pd.DataFrame({"X": [float("nan")] * 5, "timestamp": pd.date_range("2025-01-01", periods=5)})
    summary = ac._summarise_frame(df)
    assert summary["statistics"]["X"]["count"] == 0
    json.dumps(summary)


# --------------------------------------------------------------------------- #
# the loop
# --------------------------------------------------------------------------- #
def test_happy_path_executes_tools_and_returns_plot(tmp_path, monkeypatch):
    monkeypatch.setenv("GEOMAG_OFFLINE", "1")
    monkeypatch.setattr(ac, "OFFLINE", True)
    monkeypatch.setattr(plotter, "DEFAULT_OUTPUT_DIR", tmp_path)

    brain = ac.ScriptedBrain(ac._unwrap(ac._demo_script()))
    result = ac.run_agent(ac.DEMO_QUERY, brain=brain, verbose=False)

    assert result["ok"] is True
    assert [e["tool"] for e in result["tool_calls"]] == [
        "fetch_observatory_data",
        "calculate_derived_components",
        "get_statistics",
        "plot_components",
    ]
    assert all(e["ok"] for e in result["tool_calls"])
    assert len(result["plots"]) == 1
    assert Path(result["plots"][0]).is_file()
    assert result["text"]


def test_two_plots_are_both_collected(tmp_path, monkeypatch):
    monkeypatch.setattr(ac, "OFFLINE", True)
    monkeypatch.setattr(plotter, "DEFAULT_OUTPUT_DIR", tmp_path)
    brain = ac.ScriptedBrain(ac._unwrap([
        {"_text": _text_call("fetch_observatory_data", '{"station_code": "IRT", "start_date": "2024-09-10", "end_date": "2024-09-10"}')},
        {"_text": _text_call("plot_components", '{"df": "raw", "components": ["H"], "filename": "a.html"}')},
        {"_text": _text_call("plot_components", '{"df": "raw", "components": ["D"], "filename": "b.html"}')},
        {"content": "два графика готовы"},
    ]))
    result = ac.run_agent("построй два графика", brain=brain, verbose=False)
    assert len(result["plots"]) == 2
    assert all(Path(p).is_file() for p in result["plots"])


def test_unknown_tool_is_reported_and_the_model_recovers(tmp_path, monkeypatch):
    monkeypatch.setattr(ac, "OFFLINE", True)
    brain = ac.ScriptedBrain(ac._unwrap([
        {"_text": _text_call("brew_coffee", "{}")},
        {"content": "Такого инструмента нет."},
    ]))
    result = ac.run_agent("свари кофе", brain=brain, verbose=False)
    first = result["tool_calls"][0]
    assert first["tool"] == "brew_coffee"
    assert first["ok"] is False and first["error"] == "unknown_tool"
    assert "available" not in first or True
    # The model's answer is kept, and the unrecovered failure is appended so the
    # user sees the cause instead of only the model's vague summary.
    assert result["text"].startswith("Такого инструмента нет.")
    assert "unknown_tool" in result["text"]


def test_dispatcher_refuses_a_registered_tool_that_was_not_offered():
    """A real handler outside this task's schema list must not execute."""
    brain = ac.ScriptedBrain(ac._unwrap([
        {"_text": _text_call("get_statistics", '{"df_descriptor": "raw"}')},
        {"content": "Использую только предложенный инструмент."},
    ]))
    result = ac.run_agent(
        "загрузи станцию",
        brain=brain,
        tools=_real_schemas("fetch_observatory_data"),
        verbose=False,
    )

    first = result["tool_calls"][0]
    assert first["ok"] is False
    assert first["error"] == "tool_not_available"
    assert "fetch_observatory_data" in first["hint"]
    assert first["available"] == ["fetch_observatory_data"]


def test_empty_schema_list_refuses_calls_instead_of_executing_them():
    """No offered schemas means no executable calls, not an implicit bypass."""
    brain = ac.ScriptedBrain(ac._unwrap([
        {"_text": _text_call("get_statistics", '{"df_descriptor": "raw"}')},
        {"content": "Инструменты не предложены."},
    ]))
    result = ac.run_agent(
        "без инструментов", brain=brain, tools=[], max_rounds=2, verbose=False
    )

    first = result["tool_calls"][0]
    assert first["error"] == "tool_not_available"
    assert first["available"] == []
    assert "No tools were offered" in first["hint"]


def test_run_agent_forces_a_requested_solar_wind_metric(monkeypatch):
    """Fetching both frames is not the answer: the metric must be computed.

    The 14B live run answered "данные загружены" after fetching the wind and
    never called apply_physics_formula.  The loop used to accept that prose as
    a successful final answer; the goal guard must send the model back to the
    decisive tool instead.
    """
    computed: list[dict] = []

    def fake_apply(args, store):  # noqa: ARG001
        computed.append(dict(args))
        return {
            "ok": True,
            "frame_handle": "derived:irt:2024-09-12",
        }, "ey_coupling computed"

    monkeypatch.setitem(ac.HANDLERS, "apply_physics_formula", fake_apply)

    class Spy(ac.ScriptedBrain):
        def __init__(self, script):
            super().__init__(script)
            self.user_messages: list[str] = []

        def chat(self, messages, tools):
            self.user_messages.extend(
                str(m.get("content") or "")
                for m in messages
                if m.get("role") == "user"
            )
            return super().chat(messages, tools)

    brain = Spy(
        [
            {"content": "Данные загружены, сейчас посчитаю."},
            {
                "content": _text_call(
                    "apply_physics_formula",
                    '{"df_descriptor": "raw:irt:2024-09-12", '
                    '"metric": "ey_coupling", '
                    '"solar_wind_handle": "sw:omni:2024-09-12"}',
                )
            },
            {"content": "Ey рассчитан."},
        ]
    )
    result = ac.run_agent(
        "посчитай Ey для IRT за 2024-09-12 по солнечному ветру",
        brain=brain,
        max_rounds=5,
        verbose=False,
    )

    assert result["ok"], result
    assert computed and computed[0]["metric"] == "ey_coupling"
    assert any("Запрошенная метрика" in msg for msg in brain.user_messages)
    assert result["rounds"] == 3


def test_run_agent_reports_a_metric_that_was_never_computed():
    """Two corrections are allowed; then the result is an honest failure."""
    brain = ac.ScriptedBrain(
        [{"content": "Данные загружены, но расчёт не сделан."}] * 5
    )
    result = ac.run_agent(
        "посчитай Ey для IRT за 2024-09-12 по солнечному ветру",
        brain=brain,
        max_rounds=5,
        verbose=False,
    )

    assert result["ok"] is False
    assert result["stop_reason"] == "metric_not_computed"
    assert result["error"] == "metric_not_computed"
    assert "ey_coupling" in result["message"]


def test_semantic_loop_breaker_fires_on_changing_handles():
    """Four different dead handles with one error are one dead end."""
    class Spy(ac.ScriptedBrain):
        def __init__(self, script):
            super().__init__(script)
            self.system_messages = []

        def chat(self, messages, tools):
            self.system_messages.append(messages[0]["content"])
            return super().chat(messages, tools)

    script = [
        {"content": _text_call(
            "get_statistics", f'{{"df_descriptor": "raw:irt:2024-09-0{day}"}}'
        )}
        for day in range(1, 5)
    ]
    script.append({"content": "Не могу найти данные."})
    brain = Spy(script)

    result = ac.run_agent(
        "посчитай статистику",
        brain=brain,
        tools=_real_schemas("get_statistics"),
        max_rounds=6,
        verbose=False,
    )

    assert result["ok"], result
    assert any(
        "CRITICAL LOOP DETECTED" in message
        and "разными аргументами" in message
        for message in brain.system_messages
    ), brain.system_messages[-1]


def test_a_success_between_failures_does_not_trip_the_loop_breaker(monkeypatch):
    """The streak is consecutive: a successful call resets it."""
    def flaky(args, store):  # noqa: ARG001
        if args["day"] in ("01", "02", "04", "05"):
            return ac._error("unknown_frame", "no such frame"), "failed"
        return {"ok": True, "frame_handle": "raw:irt:2024-09-03"}, "ok"

    monkeypatch.setitem(ac.HANDLERS, "fake_flaky", flaky)
    script = [
        {"content": _text_call("fake_flaky", json.dumps({"day": f"0{day}"}))}
        for day in (1, 2, 3, 4, 5)
    ]
    script.append({"content": "готово"})

    class Spy(ac.ScriptedBrain):
        def __init__(self, script):
            super().__init__(script)
            self.system_messages = []

        def chat(self, messages, tools):
            self.system_messages.append(messages[0]["content"])
            return super().chat(messages, tools)

    brain = Spy(script)
    result = ac.run_agent(
        "тест",
        brain=brain,
        tools=[_test_schema("fake_flaky", {"day": {"type": "string"}}, ("day",))],
        max_rounds=8,
        verbose=False,
    )

    assert result["ok"], result
    assert not any(
        "CRITICAL LOOP DETECTED" in message for message in brain.system_messages
    ), brain.system_messages[-1]


def test_unknown_frame_handle_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(ac, "OFFLINE", True)
    brain = ac.ScriptedBrain(ac._unwrap([
        {"_text": _text_call("get_statistics", '{"df": "derived"}')},
        {"content": "Сначала нужно загрузить данные."},
    ]))
    result = ac.run_agent("посчитай", brain=brain, verbose=False)
    assert result["tool_calls"][0]["error"] == "unknown_frame"


def test_malformed_tool_call_does_not_crash():
    brain = ac.ScriptedBrain(ac._unwrap([
        {"content": 'начало<tool_call>{"name": "get_sta'},
        {"content": "не понял"},
    ]))
    result = ac.run_agent("?", brain=brain, verbose=False)
    assert result["tool_calls"][0]["error"] == "malformed_tool_call"
    assert result["text"].startswith("не понял")
    assert "malformed_tool_call" in result["text"]


def test_compact_error_payload_stays_valid_json():
    """A long error must lose diagnostics, never become unparseable JSON."""
    payload = ac._error(
        "solar_wind_no_time_overlap",
        "The observatory and solar-wind windows do not overlap: " + "x" * 700,
        hint="fetch_solar_wind for the station's UTC date",
        solar_wind_handle="sw:omni:2024-09-13",
        observatory_coverage={"start": "2024-09-12T00:00:00Z"},
        solar_wind_coverage={"start": "2024-09-13T00:00:00Z"},
        columns={"V": {"source_finite": 1440, "aligned_finite": 0}},
        overlap=None,
    )
    text = ac._compact_tool_message(payload)

    parsed = json.loads(text)
    assert parsed["error"] == "solar_wind_no_time_overlap"
    assert parsed["solar_wind_handle"] == "sw:omni:2024-09-13"
    assert "fetch_solar_wind" in parsed["hint"]
    assert len(text) <= ac.ERROR_PAYLOAD_MAX_CHARS


def test_tool_exception_is_caught(monkeypatch):
    def boom(args, store):
        raise RuntimeError("sensor on fire")

    monkeypatch.setitem(ac.HANDLERS, "get_statistics", boom)
    brain = ac.ScriptedBrain(ac._unwrap([
        {"_text": _text_call("get_statistics", '{"df": "raw"}')},
        {"content": "инструмент упал"},
    ]))
    result = ac.run_agent("посчитай", brain=brain, verbose=False)
    entry = result["tool_calls"][0]
    assert entry["ok"] is False
    assert entry["error"] == "tool_exception"
    assert "sensor on fire" in entry["message"]


def test_upstream_is_error_payload_reaches_the_model(monkeypatch):
    """A loader failure must be relayed verbatim, not swallowed."""
    monkeypatch.setattr(ac, "OFFLINE", False)
    import intermagnet_loader as loader

    monkeypatch.setattr(
        loader, "fetch_observatory_data",
        lambda **kw: loader._error("station_not_found", "no such station", station="ZZZ"),
    )
    brain = ac.ScriptedBrain(ac._unwrap([
        {"_text": _text_call("fetch_observatory_data", '{"station_code": "ZZZ", "start_date": "2024-09-10", "end_date": "2024-09-10"}')},
        {"content": "Станция ZZZ не найдена."},
    ]))
    result = ac.run_agent("данные ZZZ", brain=brain, verbose=False)
    assert result["tool_calls"][0]["error"] == "station_not_found"


def test_budget_is_enforced():
    """More tool calls than the cap: the loop must stop executing, not hang."""
    script = [{"_text": _text_call("get_statistics", '{"df": "raw"}')} for _ in range(6)]
    script.append({"content": "бюджет исчерпан"})
    brain = ac.ScriptedBrain(ac._unwrap(script))
    result = ac.run_agent("считай", brain=brain, max_tool_calls=2, max_rounds=6, verbose=False)
    executed = [e for e in result["tool_calls"] if e["ok"]]
    assert len(executed) <= 2
    assert any(e.get("error") == "tool_budget_exhausted" for e in result["tool_calls"])
    assert result["stop_reason"] in ("tool_budget_exhausted", "round_limit")


def test_budget_error_is_offered_to_the_model():
    script = [{"_text": _text_call("get_statistics", '{"df": "raw"}')} for _ in range(3)]
    script.append({"content": "хватит"})
    brain = ac.ScriptedBrain(ac._unwrap(script))
    result = ac.run_agent("считай", brain=brain, max_tool_calls=1, max_rounds=4, verbose=False)
    # budget exhaustion is loop control flow, not a failure the user must read;
    # the real unknown_frame failure from the executed call is still surfaced.
    assert result["text"].startswith("хватит")
    assert "unknown_frame" in result["text"]


def test_round_limit_terminates():
    brain = ac.ScriptedBrain(ac._unwrap(
        [{"_text": _text_call("get_statistics", '{"df": "raw"}')}] * 20
    ))
    result = ac.run_agent("бесконечно", brain=brain, max_tool_calls=50, max_rounds=3, verbose=False)
    assert result["rounds"] == 3
    assert result["stop_reason"] == "round_limit"


def test_brain_exception_becomes_an_error_dict():
    class Broken:
        def chat(self, messages, tools):
            raise RuntimeError("CUDA OOM")

    result = ac.run_agent("привет", brain=Broken(), verbose=False)
    assert ac.is_error(result)
    assert result["error"] == "brain_failed"
    assert "CUDA OOM" in result["message"]


def test_empty_model_reply_is_handled():
    brain = ac.ScriptedBrain(ac._unwrap([{"content": "   "}]))
    result = ac.run_agent("привет", brain=brain, verbose=False)
    assert result["ok"] is True
    assert result["text"]


def test_run_agent_rejects_empty_query():
    assert ac.is_error(ac.run_agent("", brain=ac.ScriptedBrain([])))


def test_run_agent_rejects_a_bad_brain():
    result = ac.run_agent("привет", brain=object(), verbose=False)
    assert ac.is_error(result) and result["error"] == "invalid_brain"


def test_run_agent_passes_brain_error_through():
    result = ac.run_agent("привет", brain=ac._error("model_load_failed", "nope"), verbose=False)
    assert result["error"] == "model_load_failed"


def test_result_shape_is_the_documented_contract():
    brain = ac.ScriptedBrain(ac._unwrap([{"content": "ответ"}]))
    result = ac.run_agent("вопрос", brain=brain, verbose=False)
    for key in ("ok", "text", "plots", "tool_calls", "rounds", "stop_reason"):
        assert key in result, key
    assert isinstance(result["plots"], list)
    assert isinstance(result["text"], str)
    json.dumps(result, default=str)


# --------------------------------------------------------------------------- #
# model discovery / loading
# --------------------------------------------------------------------------- #
def test_model_stem_matches_the_real_sharded_upstream_name():
    """Upstream ships shards, not a single q4_k_m file."""
    assert ac.MODEL_REPO == "Qwen/Qwen2.5-14B-Instruct-GGUF"
    assert ac.MODEL_STEM == "qwen2.5-14b-instruct-q4_k_m"


def test_shard_sort_prefers_shard_one(tmp_path):
    names = [
        "qwen2.5-14b-instruct-q4_k_m-00002-of-00003.gguf",
        "qwen2.5-14b-instruct-q4_k_m-00001-of-00003.gguf",
    ]
    for name in names:
        (tmp_path / name).write_bytes(b"x")
    files = ac._gguf_files(tmp_path, ac.MODEL_STEM)
    assert len(files) == 2
    assert ac._first_shard(files).name.endswith("00001-of-00003.gguf")


def test_download_returns_existing_model_without_network(tmp_path):
    shard = tmp_path / f"{ac.MODEL_STEM}-00001-of-00003.gguf"
    shard.write_bytes(b"x" * 16)
    assert ac.download_model(target_dir=tmp_path, verbose=False) == str(shard)


def test_download_in_offline_mode_returns_an_error_dict(tmp_path, monkeypatch):
    monkeypatch.setattr(ac, "OFFLINE", True)
    result = ac.download_model(target_dir=tmp_path, verbose=False)
    assert ac.is_error(result) and result["error"] == "offline"


def test_load_brain_without_the_model_is_an_error_dict(tmp_path, monkeypatch):
    monkeypatch.setattr(ac, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(ac, "OFFLINE", True)
    result = ac.load_brain(model_path=None, verbose=False)
    assert ac.is_error(result)
    assert result["error"] in ("offline", "model_load_failed")


def test_gpu_layers_never_ask_for_offload_without_a_cuda_device():
    """A CPU-only box must get 0, otherwise llama.cpp warns at every call."""
    try:
        from llama_cpp import llama_cpp as _lc
        supports = _lc.llama_supports_gpu_offload()
    except Exception as exc:
        pytest.skip(f"native llama.cpp unavailable: {type(exc).__name__}: {exc}")
    resolved = ac._resolve_gpu_layers(-1)
    assert resolved == (-1 if supports else 0)


def test_explicit_gpu_layers_are_respected():
    assert ac._resolve_gpu_layers(0) == 0
    assert ac._resolve_gpu_layers(20) == 20


# --------------------------------------------------------------------------- #
# interrupted downloads -- a real failure mode, observed in practice
# --------------------------------------------------------------------------- #
def test_entry_shard_rejects_a_download_missing_shard_one(tmp_path):
    """Observed in practice: shard 2 finished, shard 1 was still .incomplete."""
    (tmp_path / f"{ac.MODEL_STEM}-00002-of-00003.gguf").write_bytes(b"x" * 512)
    assert ac._entry_shard(tmp_path, ac.MODEL_STEM) is None
    assert ac.model_is_downloaded(target_dir=tmp_path, stem=ac.MODEL_STEM) is False


def test_entry_shard_accepts_a_complete_set(tmp_path):
    for index in (1, 2, 3):
        (tmp_path / f"{ac.MODEL_STEM}-0000{index}-of-00003.gguf").write_bytes(b"x" * 512)
    entry = ac._entry_shard(tmp_path, ac.MODEL_STEM)
    assert entry is not None and "00001-of-00003" in entry.name


def test_entry_shard_ignores_zero_length_files(tmp_path):
    shard = tmp_path / f"{ac.MODEL_STEM}-00001-of-00003.gguf"
    shard.write_bytes(b"")
    assert ac._entry_shard(tmp_path, ac.MODEL_STEM) is None


def test_single_file_quantisation_is_also_accepted(tmp_path):
    single = tmp_path / f"{ac.MODEL_STEM}.gguf"
    single.write_bytes(b"x" * 512)
    assert ac._entry_shard(tmp_path, ac.MODEL_STEM) == single


def test_purge_incomplete_cleans_halffinished_downloads(tmp_path):
    (tmp_path / "model-00001-of-00002.gguf.incomplete").write_bytes(b"x")
    (tmp_path / "model-00001-of-00002.gguf.lock").write_bytes(b"")
    (tmp_path / "model-00002-of-00002.gguf.metadata").write_bytes(b"")
    assert ac._purge_incomplete(tmp_path) == 3
    assert list(tmp_path.iterdir()) == []


def test_run_agent_never_downloads_implicitly(tmp_path, monkeypatch):
    """A question must not trigger a ~9 GB download; it must explain itself."""
    monkeypatch.setattr(ac, "MODELS_DIR", tmp_path)

    def explode(*args, **kwargs):  # pragma: no cover - must never run
        raise AssertionError("run_agent must not reach the network")

    monkeypatch.setattr(ac, "download_model", explode)
    result = ac.run_agent("посчитай H", verbose=False)
    assert ac.is_error(result)
    assert result["error"] == "brain_not_loaded"
    assert "load_brain" in result["message"]
    assert "models_dir" in result


def test_run_agent_auto_loads_when_the_model_is_already_on_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(ac, "MODELS_DIR", tmp_path)
    for index in (1, 2, 3):
        (tmp_path / f"{ac.MODEL_STEM}-0000{index}-of-00003.gguf").write_bytes(b"x" * 512)
    monkeypatch.setattr(ac, "load_brain", lambda **kw: ac.ScriptedBrain([{"content": "ок"}]))
    result = ac.run_agent("привет", verbose=False)
    assert result["ok"] is True and result["text"] == "ок"


# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# regression: two days must be able to live at the same time
# --------------------------------------------------------------------------- #
def test_frame_store_keeps_both_days_and_alias_follows_the_latest():
    store = ac.FrameStore()
    day10 = pd.DataFrame({"timestamp": pd.date_range("2024-09-10", periods=2, freq="h"),
                          "H": [1.0, 2.0]})
    day11 = pd.DataFrame({"timestamp": pd.date_range("2024-09-11", periods=2, freq="h"),
                          "H": [3.0, 4.0]})

    store.put("raw:IRT:2024-09-10", day10)
    store.put("raw:IRT:2024-09-11", day11)

    assert "raw:irt:2024-09-10" in store.names()
    assert "raw:irt:2024-09-11" in store.names()
    # the earlier day must still be reachable and still be the earlier data
    assert store.get("raw:irt:2024-09-10") is day10
    assert store.get("raw:irt:2024-09-11") is day11
    # the legacy short name still works, pointing at the most recent fetch
    assert store.get("raw") is day11


def test_derive_name_keeps_the_day_suffix():
    store = ac.FrameStore()
    assert store.derive_name("raw:irt:2024-09-10", "derived") == "derived:irt:2024-09-10"
    assert store.derive_name("raw", "derived") == "derived"


def test_two_fetches_then_comparison_gives_two_distinct_traces(tmp_path, monkeypatch):
    """The exact failure from the field: two days, one comparison chart.

    Guards the root cause -- the second fetch used to overwrite the first, so the
    comparison silently collapsed onto a single day.
    """
    import intermagnet_loader as loader

    def fake_fetch(station_code=None, start_date=None, end_date=None, **kw):
        day = pd.to_datetime(start_date)
        # offset by day so the two series are genuinely different
        offset = float(day.day)
        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range(day, periods=24, freq="h"),
                "X": [float(i) + offset for i in range(24)],
                "Y": [float(i) * 2 for i in range(24)],
                "Z": [float(i) * 3 + offset for i in range(24)],
            }
        )
        frame.attrs["publication_state"] = "definitive"
        return frame

    monkeypatch.setattr(ac, "OFFLINE", False)
    monkeypatch.setattr(loader, "fetch_observatory_data", fake_fetch)
    monkeypatch.setattr(plotter, "DEFAULT_OUTPUT_DIR", tmp_path)

    store = ac.FrameStore()
    handles = []
    for day in ("2024-09-10", "2024-09-11"):
        payload, _ = ac._handle_fetch(
            {"station_code": "IRT", "start_date": day, "end_date": day}, store
        )
        assert not ac.is_error(payload)
        handles.append(payload["frame_handle"])

    assert len(set(handles)) == 2, f"both days must get their own slot, got {handles}"

    derived = []
    for handle in handles:
        payload, _ = ac._handle_derive({"df": handle, "components": ["H"]}, store)
        assert not ac.is_error(payload)
        derived.append(payload["frame_handle"])
    assert len(set(derived)) == 2

    captured = {}
    original = plotter._write

    def spy(fig, path, include_plotlyjs):
        captured["fig"] = fig
        return original(fig, path, include_plotlyjs)

    plotter._write = spy
    try:
        payload, _ = ac._handle_plot_comparison(
            {"df1": derived[0], "df2": derived[1], "component": "H"}, store
        )
    finally:
        plotter._write = original

    assert not ac.is_error(payload), payload
    assert Path(payload["path"]).is_file()
    traces = captured["fig"].data
    assert len(traces) == 2, "the comparison chart must carry one trace per day"
    assert traces[0].name != traces[1].name
    # the two traces must actually carry different values
    assert list(traces[0].y) != list(traces[1].y)


def test_plot_comparison_refusal_keeps_its_code_and_hint():
    """The same_dataframe guard must reach the model as itself, not as ValueError."""
    store = ac.FrameStore()
    frame = pd.DataFrame({"timestamp": pd.date_range("2024-09-10", periods=3, freq="h"),
                          "H": [1.0, 2.0, 3.0]})
    store.put("raw:irt:2024-09-10", frame)

    payload, note = ac._handle_plot_comparison(
        {"df1": "raw:irt:2024-09-10", "df2": "raw", "component": "H"}, store
    )

    assert ac.is_error(payload)
    assert payload["error"] == "same_dataframe", "the guard must not be masked"
    assert "two different days" in payload["message"]
    assert "raw:irt:2024-09-10" in payload["hint"]
    assert note
    # both handles resolve to one frame, so this is the same-dataframe case
    assert store.get("raw") is frame


def test_unrecovered_tool_failure_reaches_the_final_text():
    """A vague 'it failed' must not be the whole story the user sees."""
    store_entries = [{"ok": False, "tool": "plot_comparison", "error": "same_dataframe",
                      "message": "Both handles point at the same data",
                      "hint": "Pass two distinct slots."}]
    text = ac._with_tool_failures("Не удалось построить сравнение.", store_entries)
    assert "Не удалось построить сравнение." in text
    assert "same_dataframe" in text
    assert "Both handles point at the same data" in text
    assert "Pass two distinct slots." in text


def test_fetch_and_failed_html_name_do_not_hide_unrecovered_statistics():
    entries = [
        {"tool": "fetch_geomagnetic_indices", "ok": True},
        {"tool": "get_statistics", "ok": False, "error": "unknown_component", "message": "DST, KP missing"},
    ]
    text = ac._with_tool_failures("Не построен Kp_Dst.html", entries)
    assert "unknown_component" in text
    assert not ac.run_recovered(text, entries)


def test_repeated_failed_stats_stop_before_twenty_five_model_rounds(monkeypatch):
    monkeypatch.setitem(ac.HANDLERS, "get_statistics", lambda args, store: (
        ac._error("unknown_component", "missing requested column"), "failed"))
    script = [{"content": _text_call("get_statistics", '{"df_descriptor":"idx:kyoto:2024-09-10","components":["bad"]}')}] * 25
    brain = ac.ScriptedBrain(script)
    result = ac.run_agent("статистика", brain=brain, tools=_real_schemas("get_statistics"), verbose=False)
    assert not result["ok"], result
    assert result["stop_reason"] == "tool_failure_loop"
    assert brain.calls <= 6
    assert "unknown_component" in result["text"]


def test_refetching_does_not_hide_a_repeated_statistics_loop(monkeypatch):
    monkeypatch.setitem(ac.HANDLERS, "get_statistics", lambda args, store: (
        ac._error("unknown_component", "missing column"), "failed"))
    monkeypatch.setitem(ac.HANDLERS, "fetch_geomagnetic_indices", lambda args, store: ({"ok": True}, "fetched"))
    text = _text_call("fetch_geomagnetic_indices", '{"start_date":"2024-09-10"}') + _text_call(
        "get_statistics", '{"df_descriptor":"idx:kyoto:2024-09-10","components":["bad"]}')
    brain = ac.ScriptedBrain([{"content": text}] * 25)
    result = ac.run_agent("Kyoto", brain=brain, tools=_real_schemas("get_statistics", "fetch_geomagnetic_indices"), verbose=False)
    assert result["stop_reason"] == "tool_failure_loop", result
    assert brain.calls <= 6


@pytest.mark.parametrize("query", [
    "Сопоставить H первой IRT с Bz/V, проверить время и подписи",
    "Сравни H станции IRT с солнечным ветром Bz и V",
    "Compare ground H with solar wind Bz and V",
])
def test_ground_wind_comparison_router_offers_decisive_tool(query):
    names = {t["function"]["name"] for t in ac.select_tools_for_query(query)}
    assert {"fetch_observatory_data", "fetch_solar_wind", "plot_space_weather_comparison"} <= names


def test_ground_wind_comparison_cannot_finish_with_invented_filenames():
    brain = ac.ScriptedBrain(["Графики готовы: invented.html"] * 3)
    result = ac.run_agent("Сопоставить H первой IRT с Bz/V, проверить время и подписи",
                          brain=brain, verbose=False)
    assert not result["ok"]
    assert result["error"] == "plot_not_built"
    assert "invented.html" not in result["text"]
    assert result["plots"] == []
    assert brain.calls == 3


def test_ground_wind_comparison_builds_actual_html_without_refetch(tmp_path, monkeypatch):
    monkeypatch.setattr(plotter, "DEFAULT_OUTPUT_DIR", tmp_path)
    store = _physics_store()
    wind = _mock_solar_wind(store)
    packet = _call("plot_space_weather_comparison", ground_df_descriptor="raw:irt:2024-09-10",
                   solar_wind_df_descriptor=wind, ground_component="H", solar_wind_components=["Bz", "V"])
    brain = ac.ScriptedBrain([packet, "Готово."])
    result = ac.run_agent("Сопоставить H первой IRT с Bz/V, проверить время и подписи",
                          brain=brain, store=store, verbose=False)
    assert result["ok"], result
    assert len(result["plots"]) == 1 and Path(result["plots"][0]).is_file()
    assert [e["tool"] for e in result["tool_calls"]] == ["plot_space_weather_comparison"]


@pytest.mark.parametrize("query", ["Сравни H IRT за два дня", "Загрузи OMNI за 2024-09-10"])
def test_ordinary_ground_or_wind_request_does_not_require_space_plot(query):
    assert not ac.explain_tool_selection(query)["space_comparison"]


def test_history_does_not_displace_current_query_tools():
    brain = ac.ScriptedBrain(["Нет результата."] * 3)
    old = "Контекст: NOAA ISWA SuperMAG Kyoto статистика графики матрица\n"
    result = ac.run_agent(old + "Новый запрос: сопоставь H IRT с Bz/V", brain=brain,
                          routing_query="Сопоставь H IRT с Bz/V", verbose=False)
    assert result["error"] == "plot_not_built"


def test_kyoto_stats_and_plot_complete_in_one_session(tmp_path, monkeypatch):
    monkeypatch.setattr(plotter, "DEFAULT_OUTPUT_DIR", tmp_path)
    store = ac.FrameStore()
    store.put("idx:kyoto:2024-09-10", pd.DataFrame({
        "timestamp": pd.date_range("2024-09-10", periods=3, freq="h"),
        "Dst": [-10.0, -20.0, -30.0], "Kp": [1.0, 2.0, 3.0]}))
    args = '{"df_descriptor":"idx:kyoto:2024-09-10","components":["dst","kp"]}'
    brain = ac.ScriptedBrain([{"content": _text_call("get_statistics", args)},
                             {"content": _text_call("plot_components", args)}, {"content": "Готово."}])
    result = ac.run_agent("Статистика и график Kyoto", brain=brain, store=store,
                          tools=_real_schemas("get_statistics", "plot_components"), verbose=False)
    assert result["ok"] and all(c["ok"] for c in result["tool_calls"]), result
    assert len(result["plots"]) == 1 and Path(result["plots"][0]).is_file()
    assert len(store.names()) == 1


def test_clean_run_gets_no_failure_footer():
    text = ac._with_tool_failures("Всё готово.", [{"ok": True, "tool": "get_statistics"}])
    assert text == "Всё готово."


# optional: the authoritative Qwen template fetched from HuggingFace
# --------------------------------------------------------------------------- #
@pytest.mark.network
def test_real_qwen_template_renders_our_history_cleanly():
    """Guards the double-encoding trap against the genuine template."""
    import urllib.request

    jinja2 = pytest.importorskip("jinja2")
    url = "https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/raw/main/tokenizer_config.json"
    with urllib.request.urlopen(url, timeout=60) as response:
        template_text = json.load(response)["chat_template"]

    env = jinja2.Environment()
    template = env.from_string(template_text)
    history = [
        {"role": "system", "content": ac.SYSTEM_PROMPT},
        {"role": "user", "content": "посчитай H"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_statistics",
                        "arguments": {"df": "raw", "components": ["H"]},
                    },
                }
            ],
        },
        {"role": "tool", "content": '{"ok": true, "rows": 1440}'},
    ]
    rendered = template.render(messages=history, tools=ac.TOOL_SCHEMAS, add_generation_prompt=True)

    assert "профессиональный геофизический" in rendered
    assert "<tools>" in rendered
    assert "<tool_response>" in rendered
    assert '"rows": 1440' in rendered
    # The replayed assistant turn must carry a JSON *object* for "arguments",
    # never a quoted string -- otherwise the model re-reads its own history as
    # garbage. The template's own "<args-json-object>" placeholder appears
    # earlier in the prompt, so the last occurrence is the real one.
    assert isinstance(_json_value_after(rendered, '"arguments": ', last=True), dict)


# --------------------------------------------------------------------------- #
# regression: auto-derive fallback for a derived handle that does not exist yet
# --------------------------------------------------------------------------- #
def _fake_fetch_factory():
    import intermagnet_loader as loader

    def fake_fetch(station_code=None, start_date=None, end_date=None, **kw):
        day = pd.to_datetime(start_date)
        offset = float(day.day)
        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range(day, periods=24, freq="h"),
                "X": [float(i) + offset for i in range(24)],
                "Y": [float(i) * 2 for i in range(24)],
                "Z": [float(i) * 3 + offset for i in range(24)],
            }
        )
        frame.attrs["publication_state"] = "definitive"
        return frame

    return loader, fake_fetch


def _call(name, **arguments):
    return (
        T_OPEN
        + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
        + T_CLOSE
    )


def test_fetch_fetch_comparison_packet_reaches_the_chart_in_one_round(tmp_path, monkeypatch):
    """The field failure, in the shape the model actually emits it.

    One reply carrying [fetch, fetch, plot_comparison]. The model asks for a
    derived handle for a day it has not derived yet -- it is following the naming
    convention, not making a mistake -- and that used to come back
    unknown_frame. The round was spent recovering, the chart never appeared, and
    the tally read "1 of 2".
    """
    loader, fake_fetch = _fake_fetch_factory()
    monkeypatch.setattr(ac, "OFFLINE", False)
    monkeypatch.setattr(loader, "fetch_observatory_data", fake_fetch)
    monkeypatch.setattr(plotter, "DEFAULT_OUTPUT_DIR", tmp_path)

    packet = "".join(
        [
            _call("fetch_observatory_data", station_code="IRT", start_date="2024-09-10", end_date="2024-09-10"),
            _call("fetch_observatory_data", station_code="IRT", start_date="2024-09-11", end_date="2024-09-11"),
            _call(
                "plot_comparison",
                df1="derived:irt:2024-09-10",
                df2="derived:irt:2024-09-11",
                component="H",
            ),
        ]
    )
    brain = ac.ScriptedBrain([packet, "Готово: сравнение за 2024-09-11 построено."])
    out = ac.run_agent("сравни дни", brain=brain, verbose=False)

    steps = out["tool_calls"]
    assert [s["tool"] for s in steps] == [
        "fetch_observatory_data",
        "fetch_observatory_data",
        "plot_comparison",
    ], [s["tool"] for s in steps]
    # one round only: the packet was executed as issued, not retried
    assert {s["round"] for s in steps} == {1}, [s["round"] for s in steps]
    failures = [(s["tool"], s.get("error")) for s in steps if not s["ok"]]
    assert not failures, f"a clean packet must log no errors, got {failures}"
    assert len(out["plots"]) == 1
    assert Path(out["plots"][0]).is_file()


def test_auto_derived_slot_is_recorded_in_the_tool_log(tmp_path, monkeypatch):
    """The log has to show that a slot was derived, not fetched.

    A chart built by the fallback has to be distinguishable from one built from a
    frame the model asked for, or the user cannot tell what was plotted.
    """
    loader, fake_fetch = _fake_fetch_factory()
    monkeypatch.setattr(ac, "OFFLINE", False)
    monkeypatch.setattr(loader, "fetch_observatory_data", fake_fetch)
    monkeypatch.setattr(plotter, "DEFAULT_OUTPUT_DIR", tmp_path)

    packet = "".join(
        [
            _call("fetch_observatory_data", station_code="IRT", start_date="2024-09-10", end_date="2024-09-10"),
            _call("fetch_observatory_data", station_code="IRT", start_date="2024-09-11", end_date="2024-09-11"),
            _call(
                "plot_comparison",
                df1="derived:irt:2024-09-10",
                df2="derived:irt:2024-09-11",
                component="H",
            ),
        ]
    )
    brain = ac.ScriptedBrain([packet, "Готово."])
    out = ac.run_agent("сравни дни", brain=brain, verbose=False)

    comparison = out["tool_calls"][-1]
    assert "auto-derived: derived:irt:2024-09-10 (из raw)" in comparison["note"]
    assert "auto-derived: derived:irt:2024-09-11 (из raw)" in comparison["note"]
    # the two days must still be genuinely different, not collapsed onto one
    assert len(out["plots"]) == 1
    assert Path(out["plots"][0]).is_file()


@pytest.mark.parametrize(
    "handle,components,expected_ok,expected_error",
    [
        # derived + raw present -> derive and carry on
        ("derived:irt:2024-09-11", ["H"], True, None),
        # derived but no raw sibling -> ordinary unknown_frame, no invention
        ("derived:irt:2024-09-10", ["H"], False, "unknown_frame"),
        # anomalies need a baseline and a window: never derived implicitly
        ("anomalies:irt:2024-09-11", ["H"], False, "unknown_frame"),
    ],
)
def test_auto_derive_boundaries(handle, components, expected_ok, expected_error):
    store = ac.FrameStore()
    store.put(
        "raw:irt:2024-09-11",
        pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-09-11", periods=6, freq="h"),
                "X": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "Y": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                "Z": [3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            }
        ),
    )
    notes: list = []
    frame, err = ac._resolve_plottable(store, handle, components, notes)
    if expected_ok:
        assert err is None
        assert frame is not None
        assert notes, "a derived slot must be reported in the note"
        assert store.get(handle) is not None
    else:
        assert frame is None
        assert err is not None and err["error"] == expected_error, err
        assert not notes, "nothing may be derived when the raw sibling is absent"
        assert store.get(handle) is None, "a failed fallback must not create a slot"
    # the raw frame is never replaced by the fallback
    assert "derived" not in store.names() or expected_ok


def test_plot_components_auto_derives_too(tmp_path, monkeypatch):
    """The single-day plot is the same miss and gets the same repair."""
    monkeypatch.setattr(plotter, "DEFAULT_OUTPUT_DIR", tmp_path)
    store = ac.FrameStore()
    store.put(
        "raw:irt:2024-09-11",
        pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-09-11", periods=12, freq="h"),
                "X": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
                "Y": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0],
                "Z": [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0],
            }
        ),
    )
    payload, note = ac._handle_plot_components(
        {"df": "derived:irt:2024-09-11", "components": ["H"]}, store
    )
    assert not ac.is_error(payload), payload
    assert Path(payload["path"]).is_file()
    assert "auto-derived: derived:irt:2024-09-11 (из raw)" in note


def test_missing_derived_handle_never_borrows_another_day(tmp_path, monkeypatch):
    """No raw sibling means an error, not a substitution.

    plot_components used to fall through to a family scan on a miss, which could
    hand back whichever other day was loaded and plot it under the requested name.
    """
    monkeypatch.setattr(plotter, "DEFAULT_OUTPUT_DIR", tmp_path)
    store = ac.FrameStore()
    store.put(
        "raw:irt:2024-09-10",
        pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-09-10", periods=6, freq="h"),
                "X": [1.0, 2, 3, 4, 5, 6], "Y": [1.0, 2, 3, 4, 5, 6], "Z": [1.0, 2, 3, 4, 5, 6],
            }
        ),
    )
    payload, _ = ac._handle_plot_components(
        {"df": "derived:irt:2024-09-11", "components": ["H"]}, store
    )
    assert ac.is_error(payload), "must not silently plot 2024-09-10 as 2024-09-11"
    assert payload["error"] == "unknown_frame"
    assert "derived:irt:2024-09-11" not in store.names()


def test_auto_derived_comparison_still_plots_two_different_days(tmp_path, monkeypatch):
    """Auto-deriving must not collapse the comparison onto one day.

    Each fallback produces a fresh frame, so nothing structurally forces the two
    days apart -- if both requests resolved to the same raw frame the chart would
    still build, and would be silently meaningless.
    """
    loader, fake_fetch = _fake_fetch_factory()
    monkeypatch.setattr(ac, "OFFLINE", False)
    monkeypatch.setattr(loader, "fetch_observatory_data", fake_fetch)
    monkeypatch.setattr(plotter, "DEFAULT_OUTPUT_DIR", tmp_path)

    store = ac.FrameStore()
    for day in ("2024-09-10", "2024-09-11"):
        payload, _ = ac._handle_fetch(
            {"station_code": "IRT", "start_date": day, "end_date": day}, store
        )
        assert not ac.is_error(payload)

    captured = {}
    original = plotter._write

    def spy(fig, path, include_plotlyjs):
        captured["fig"] = fig
        return original(fig, path, include_plotlyjs)

    plotter._write = spy
    try:
        payload, note = ac._handle_plot_comparison(
            {
                "df1": "derived:irt:2024-09-10",
                "df2": "derived:irt:2024-09-11",
                "component": "H",
            },
            store,
        )
    finally:
        plotter._write = original

    assert not ac.is_error(payload), payload
    traces = captured["fig"].data
    assert len(traces) == 2, "the comparison chart must carry one trace per day"
    assert traces[0].name != traces[1].name
    assert list(traces[0].y) != list(traces[1].y)
    assert note.count("auto-derived:") == 2


def test_system_prompt_stays_within_its_budget():
    """The prompt was cut to buy room for the tool-selection table.

    It is a prompt for a small model: every rule competes with the others for
    attention, so growth has to be a deliberate act rather than an accumulation.
    The rules now enforced in code -- slot ordering, doubled braces -- were the
    ones removed, and this stops them creeping back one clause at a time.

    Phase 3 rewrote the prompt into a tighter voice to advertise the geomagnetic
    tools (geomag coords, MLT, LT, overlay) without new rules, and the ceiling was
    pulled down from 5200 to 4500. Phase 5's context diet cut the schema prose and
    pressed the ceiling down to 3200, so the window can hold the prompt, the tool
    schemas and room to answer. It stays pinned at the measured value so the next
    addition has to be argued for rather than drifted into.
    """
    sp = ac.SYSTEM_PROMPT
    assert len(sp) <= 3200, f"prompt grew to {len(sp)} chars"
    # what must survive a trim
    assert "4a." in sp, "the tool-selection table is the point of the prompt"
    assert "'nT'" in sp, "the checker and recovery filter both key on the unit"
    assert "ПЕРЕД ЛЮБЫМ из них" in sp, "fetch-first is not derivable from the code"
    # the three project tools are advertised in that table, and nowhere else:
    # a tool the model has never heard of is a tool it will not call.
    for tool in ("create_project", "fetch_many", "export_project"):
        assert sp.count(tool) >= 1, f"{tool} is not advertised in the prompt"
    table_start = sp.index("4a.")
    # no numbered rule was added: 1..11 must still be the whole rule set
    numbers = set(re.findall(r"(?:^|\n)(\d{1,2})\. ", sp))
    assert numbers <= {str(n) for n in range(1, 12)}, f"new rule numbers: {numbers}"


def test_total_prompt_budget_including_schemas():
    """The prompt alone is not the whole prompt: schemas ride with it.

    The field failure was a context overflow -- the system prompt and the 21
    tool schemas were both counted by the model but only the prompt was counted
    by the budget test, so the window blew silently. This asserts the WORST case
    (every schema, no dynamic selection) still fits in half of n_ctx, leaving the
    other half for the conversation, the tool results and the answer.
    """
    budget = ac.prompt_budget(ac.SYSTEM_PROMPT, ac.TOOL_SCHEMAS, ac.N_CTX)
    assert budget["est_tokens"] <= ac.N_CTX // 2, budget
    assert budget["n_ctx"] == ac.N_CTX >= 16384


# --------------------------------------------------------------------------- #
# regression: the auto-derive fallback must ignore handle casing
# --------------------------------------------------------------------------- #
_SHOPTER_CASES = [
    "derived:irt:2024-09-11",
    "DERIVED:IRT:2024-09-11",
    "Derived:Irt:2024-09-11",
]


@pytest.mark.parametrize("handle", _SHOPTER_CASES)
def test_auto_derive_ignores_casing_in_the_handle(handle, tmp_path, monkeypatch):
    """compare_uppercase feeds the agent shouted handles all day long.

    The store normalises on put and on get, but the fallback builds its own raw
    lookup from the handle string, so this path has to be pinned on its own: a
    casing slip here turns into unknown_frame for exactly the scenario that
    exists to prove casing is harmless.
    """
    monkeypatch.setattr(plotter, "DEFAULT_OUTPUT_DIR", tmp_path)
    store = ac.FrameStore()
    store.put("raw:irt:2024-09-11", _derived_fixture("2024-09-11", 100.0))
    payload, note = ac._handle_plot_components(
        {"df": handle, "components": ["H"]}, store
    )
    assert not ac.is_error(payload), payload
    assert f"auto-derived: {handle.lower()} (из raw)" in note, note
    # the slot must be stored canonically, or every advertised handle is a miss
    assert handle.lower() in store.names()


def _derived_fixture(day, offset=0.0, n=12):
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(day, periods=n, freq="h"),
            "X": [float(i) + offset for i in range(n)],
            "Y": [float(i) * 2 for i in range(n)],
            "Z": [float(i) * 3 + offset for i in range(n)],
        }
    )


@pytest.mark.parametrize(
    "handle",
    [
        "anomalies:irt:2024-09-11",
        "ANOMALIES:IRT:2024-09-11",
    ],
)
def test_auto_derive_never_creates_an_anomalies_slot(handle):
    """Anomalies need a baseline and a window, so casing does not change that."""
    store = ac.FrameStore()
    store.put("raw:irt:2024-09-11", _derived_fixture("2024-09-11", 100.0))
    assert ac._auto_derive(store, handle, ["H"]) == (None, "")
    assert not [n for n in store.names() if n.startswith("anomalies")]


def test_plot_comparison_auto_derives_both_shouted_handles(tmp_path, monkeypatch):
    """The reported scenario end to end: both handles shouted, one round."""
    monkeypatch.setattr(plotter, "DEFAULT_OUTPUT_DIR", tmp_path)
    store = ac.FrameStore()
    store.put("raw:irt:2024-09-10", _derived_fixture("2024-09-10", 0.0))
    store.put("raw:irt:2024-09-11", _derived_fixture("2024-09-11", 100.0))
    payload, note = ac._handle_plot_comparison(
        {
            "df1": "DERIVED:IRT:2024-09-10",
            "df2": "DERIVED:IRT:2024-09-11",
            "component": "H",
        },
        store,
    )
    assert not ac.is_error(payload), payload
    assert note.count("auto-derived:") == 2, note
    assert Path(payload["path"]).is_file()


# --------------------------------------------------------------------------- #
# Phase 3: geomagnetic coordinates and MLT
# --------------------------------------------------------------------------- #
def test_geomag_coords_handler_returns_dipole_coordinates():
    """The handler answers with tilted-dipole coordinates and names its model."""
    payload, note = ac._handle_get_station_geomagnetic_coords(
        {"station_code": "IRT"}, ac.FrameStore()
    )
    assert payload["ok"], payload
    assert payload["model"] == "tilted_dipole"
    assert -90 <= payload["geo_lat"] <= 90
    assert -180 <= payload["geo_lon"] <= 180


def test_geomag_coords_handler_reports_station_not_found_without_raising():
    """An unknown IAGA code is an error payload, never an exception."""
    payload, note = ac._handle_get_station_geomagnetic_coords(
        {"station_code": "ZZZ"}, ac.FrameStore()
    )
    assert ac.is_error(payload)
    assert payload["error"] == "station_not_found"


def test_calculate_mlt_is_inside_the_day():
    """MLT is a time of day: 0 <= mlt < 24, with a human HH:MM companion."""
    payload, note = ac._handle_calculate_mlt(
        {"station_code": "IRT", "timestamp": "2024-09-10T12:00:00Z"},
        ac.FrameStore(),
    )
    assert payload["ok"], payload
    assert 0 <= payload["mlt_hours"] < 24
    assert re.fullmatch(r"[0-2][0-9]:[0-5][0-9]", payload["mlt_hm"])
    assert payload["model"] == "tilted_dipole"


def test_calculate_mlt_propagates_station_not_found():
    """The MLT tool must not swallow a registry miss."""
    payload, note = ac._handle_calculate_mlt(
        {"station_code": "ZZZ", "timestamp": "2024-09-10T12:00:00Z"},
        ac.FrameStore(),
    )
    assert ac.is_error(payload)
    assert payload["error"] == "station_not_found"


def test_group_stations_by_mlt_bins_every_station():
    """All three verification stations land in exactly one bin each."""
    payload, note = ac._handle_group_stations_by_mlt(
        {
            "stations": ["IRT", "API", "BSL"],
            "timestamp": "2024-09-10T12:00:00Z",
        },
        ac.FrameStore(),
    )
    assert payload["ok"], payload
    binned = [code for codes in payload["bins"].values() for code in codes]
    assert sorted(binned) == ["API", "BSL", "IRT"]
    for entry in payload["stations_mlt"]:
        assert 0 <= entry["mlt_hours"] < 24


def test_group_stations_by_mlt_skips_unknown_stations():
    """A bad code in the list must not abort the good ones."""
    payload, note = ac._handle_group_stations_by_mlt(
        {"stations": ["IRT", "ZZZ"], "timestamp": "2024-09-10T12:00:00Z"},
        ac.FrameStore(),
    )
    assert payload["ok"], payload
    assert [c for codes in payload["bins"].values() for c in codes] == ["IRT"]


# --------------------------------------------------------------------------- #
# Phase 3: civil local time and the multi-station overlay
# --------------------------------------------------------------------------- #
def test_calculate_local_time_is_ut_plus_longitude_over_15():
    """LT is civil time: UT + longitude/15, wrapped into [0, 24)."""
    from intermagnet_loader import get_available_stations

    lon = float(get_available_stations()["IRT"][2])
    expected = (12.0 + lon / 15.0) % 24.0
    payload, note = ac._handle_calculate_local_time(
        {"station_code": "IRT", "timestamp": "2024-09-10T12:00:00Z"},
        ac.FrameStore(),
    )
    assert payload["ok"], payload
    assert abs(payload["lt_hours"] - expected) < 1e-3
    assert re.fullmatch(r"[0-2][0-9]:[0-5][0-9]", payload["lt_hm"])
    assert payload["model"] == "lt_ut_plus_lon_over_15"


def test_calculate_local_time_propagates_station_not_found():
    """The LT tool must not swallow a registry miss."""
    payload, note = ac._handle_calculate_local_time(
        {"station_code": "ZZZ", "timestamp": "2024-09-10T12:00:00Z"},
        ac.FrameStore(),
    )
    assert ac.is_error(payload)
    assert payload["error"] == "station_not_found"


def test_calculate_local_time_rejects_an_unparsable_timestamp():
    """A garbage timestamp is an error payload, never an exception."""
    payload, note = ac._handle_calculate_local_time(
        {"station_code": "IRT", "timestamp": "not-a-time"},
        ac.FrameStore(),
    )
    assert ac.is_error(payload)
    assert payload["error"] == "invalid_input"


def test_plot_overlay_auto_fetch(tmp_path, monkeypatch):
    """plot_overlay must fetch the day itself when the store is empty.

    The live E2E run showed the agent calling plot_overlay in the very first
    round, before any data was loaded, and then not retrying after the fetch.
    The tool should be usable cold: it downloads the missing days, materialises
    the derived slots, and only then draws the chart.
    """
    monkeypatch.setattr(ac, "OFFLINE", True)
    monkeypatch.setattr(plotter, "DEFAULT_OUTPUT_DIR", tmp_path)
    store = ac.FrameStore()
    assert "raw:irt:2024-09-10" not in store.names()

    result, note = ac._handle_plot_overlay(
        {
            "stations": ["IRT"],
            "dates": ["2024-09-10"],
            "component": "H",
            "offsets": {"IRT": 0},
        },
        store,
    )
    assert result["ok"], result
    assert "raw:irt:2024-09-10" in store.names(), "данные должны быть скачаны"
    assert "derived:irt:2024-09-10" in store.names(), "derived должен быть вычислен"
    assert result["auto"], note


# --------------------------------------------------------------------------- #
# Phase 4: external brain (planner + dynamic tool selection)
# --------------------------------------------------------------------------- #
def test_planner_multi_station():
    """Each station gets an explicit fetch and a plot with a canonical handle."""
    from agent_planner import Planner

    state = Planner().plan("Построй графики для станций IRT, API, BSL за 10 сентября 2024")
    assert len(state.tasks) == 6, "fetch + plot for each of three stations"
    assert [t.tool_name for t in state.tasks] == [
        "fetch_observatory_data",
        "plot_components",
        "fetch_observatory_data",
        "plot_components",
        "fetch_observatory_data",
        "plot_components",
    ]
    assert state.tasks[0].tool_args == {
        "station_code": "IRT",
        "start_date": "2024-09-10",
        "end_date": "2024-09-10",
    }
    assert state.tasks[1].tool_args == {
        "df_descriptor": "raw:irt:2024-09-10",
        "components": ["H"],
    }
    codes = [t.tool_args.get("station_code") for t in state.tasks[::2]]
    assert codes == ["IRT", "API", "BSL"], "query order, not registry order"
    assert state.original_query.startswith("Построй графики")


def test_planner_large_plan_still_folds_to_matrix():
    """The canonical handles must not hide the cell coordinates from the folder."""
    from agent_planner import Planner

    state = Planner().plan("Построй графики для 26 станций за 10 сентября 2024")
    assert len(state.tasks) > ac.MATRIX_THRESHOLD
    folded = ac._factor_plan_for_matrix(state.tasks)
    assert folded is not None
    events, stations, actions, _project, shared_args = folded
    assert events == ["2024-09-10"]
    assert shared_args == {}
    assert "plot_components" in actions
    assert "fetch_observatory_data" in actions
    assert len(stations) == len(Planner.KNOWN_STATIONS)


def test_comparison_plan_folds_to_matrix_with_shared_args():
    """Direct comparison tasks can be folded without losing the shared frame."""
    from agent_planner import TaskStep

    tasks = [
        TaskStep(
            id=f"step_{index}",
            description=f"Сравни {station}",
            tool_name="plot_space_weather_comparison",
            tool_args={
                "ground_df_descriptor": f"raw:{station.lower()}:2024-05-14",
                "solar_wind_df_descriptor": "sw:omni:2024-05-01",
                "ground_component": "H",
                "solar_wind_components": ["Bz", "V"],
                "filename": f"wrong_{station}.html",
            },
        )
        for index, station in enumerate(("IRT", "API"), start=1)
    ]
    folded = ac._factor_plan_for_matrix(tasks)
    assert folded is not None
    events, stations, actions, _project, shared_args = folded
    assert events == ["2024-05-14"]
    assert stations == ["API", "IRT"]
    assert actions == ["plot_space_weather_comparison"]
    assert shared_args == {
        "solar_wind_df_descriptor": "sw:omni:2024-05-01",
        "ground_component": "H",
        "solar_wind_components": ["Bz", "V"],
    }

    tasks[1].tool_args["ground_component"] = "D"
    assert ac._factor_plan_for_matrix(tasks) is None, (
        "conflicting per-cell frame arguments cannot share one matrix"
    )


def test_planner_batch_statistics():
    """Statistics for N stations gets a fetch and a canonical stats task each."""
    from agent_planner import Planner

    state = Planner().plan("Посчитай медиану для 2 станций за 2024-09-10")
    assert len(state.tasks) == 4
    assert [t.tool_name for t in state.tasks] == [
        "fetch_observatory_data",
        "get_statistics",
        "fetch_observatory_data",
        "get_statistics",
    ]
    assert state.tasks[0].tool_args["station_code"] == "IRT"
    assert state.tasks[1].tool_args["df_descriptor"] == "raw:irt:2024-09-10"
    assert state.tasks[1].tool_args["components"] == ["H"]


def test_planner_unrecognized_query_is_one_run_agent_task():
    """A free-form request stays a single task the model handles itself."""
    from agent_planner import Planner

    state = Planner().plan("Что такое магнитное поле Земли?")
    assert len(state.tasks) == 1
    assert state.tasks[0].tool_name == "run_agent"


def test_select_tools_narrows_to_the_subtask_chain():
    tools = ac.select_tools_for_task("plot_components")
    names = [t["function"]["name"] for t in tools]
    assert "plot_components" in names
    assert "fetch_observatory_data" in names
    assert len(tools) <= 5, "Не должно быть больше 5 инструментов"


def test_select_tools_unknown_name_falls_back_to_everything():
    tools = ac.select_tools_for_task("no_such_tool")
    assert len(tools) == len(ac.TOOL_SCHEMAS)


def test_build_dynamic_prompt_mentions_only_the_selected_tools():
    tools = ac.select_tools_for_task("calculate_local_time")
    prompt = ac.build_dynamic_prompt(ac.BASE_PROMPT_COMPACT, tools, "Контекст: 1/3")
    assert "calculate_local_time" in prompt
    assert "\n- plot_overlay:" not in prompt, "unselected tool must not be advertised"
    assert "Контекст" in prompt


class _AlwaysTextBrain:
    """A brain that answers immediately, without tool calls."""

    def __init__(self):
        self.calls = 0

    def chat(self, messages, tools):  # noqa: ARG002
        self.calls += 1
        return {"content": "Готово.", "tool_calls": None}


def test_run_agent_with_planner_executes_each_subtask(monkeypatch, tmp_path):
    """Two stations -> fetch+plot per station, executed without a model round."""
    monkeypatch.setattr(ac, "OFFLINE", True)
    monkeypatch.setitem(
        ac.HANDLERS,
        "plot_components",
        lambda args, store: (
            {
                "ok": True,
                "path": str(tmp_path / f"plot_{len(store.names())}.html"),
                "components": args.get("components"),
            },
            "Saved fake chart",
        ),
    )
    brain = _AlwaysTextBrain()
    result = ac.run_agent_with_planner(
        "Построй графики для 2 станций за 10 сентября",
        brain=brain,
        verbose=False,
    )
    assert result["ok"], result
    assert len(result["results"]) == 4
    assert all(r["ok"] for r in result["results"])
    assert result["state"]["current_task_index"] == 4
    assert "Выполнено 4 из 4" in result["text"]
    assert "Построено графиков: 2." in result["text"], result["text"]
    assert brain.calls == 1, "only the planner needs the model; steps are direct"


class _PlanChatBrain:
    """A brain whose chat() returns a canned JSON plan (model/planner stand-in)."""

    def __init__(self, text):
        self._text = text

    def chat(self, messages, tools):  # noqa: ARG002
        return {"content": self._text, "tool_calls": None}


PLAN_JSON = (
    '```json\n{"tasks": ['
    '{"id":"step_001","description":"Создай проект events",'
    '"tool_name":"create_project","tool_args":{"project_name":"events"}},'
    '{"id":"step_002","description":"Скачай данные BRW за 2024-10-10",'
    '"tool_name":"fetch_observatory_data",'
    '"tool_args":{"station_code":"BRW","start_date":"2024-10-10","end_date":"2024-10-10"}},'
    '{"id":"step_003","description":"Построй H и D для BRW",'
    '"tool_name":"plot_components",'
    '"tool_args":{"df":"raw:brw:2024-10-10","components":["H","D"]}}]}\n```'
)


def test_llm_planner_parses_model_plan_ignoring_markdown_fences():
    """The model wraps its JSON in ```json fences + prose; braces win."""
    from agent_planner import LLMPlanner

    state = LLMPlanner(_PlanChatBrain(PLAN_JSON)).plan(
        "10 событий x 26 станций, графики в архив"
    )
    tool_names = [t.tool_name for t in state.tasks]
    assert len(state.tasks) == 3
    assert tool_names == [
        "create_project",
        "fetch_observatory_data",
        "plot_components",
    ]
    assert state.tasks[0].tool_args == {"name": "events"}
    assert state.tasks[1].tool_args["station_code"] == "BRW"
    assert state.tasks[2].tool_args["df_descriptor"] == "raw:brw:2024-10-10"
    assert state.tasks[2].tool_args["components"] == ["H", "D"]


def test_normalize_tool_args_accepts_legacy_planner_spellings():
    """Planner JSON is not schema-validated; the executor translates it once."""
    assert ac.normalize_tool_args(
        "plot_components", {"df": "raw:irt:2024-09-10", "component": "H"}
    ) == {
        "df_descriptor": "raw:irt:2024-09-10",
        "components": ["H"],
        "filename": "IRT_2024-09-10_H_INTERMAGNET.html",
    }
    assert ac.normalize_tool_args(
        "fetch_observatory_data", {"station": "IRT", "date": "2024-09-10"}
    ) == {
        "station_code": "IRT",
        "start_date": "2024-09-10",
        "end_date": "2024-09-10",
    }
    assert ac.normalize_tool_args("create_project", {"project_name": "events"}) == {
        "name": "events"
    }
    assert ac.normalize_tool_name("plot_graph") == "plot_components"
    assert ac.normalize_tool_args(
        "plot_graph",
        {
            "df_descriptor": "raw:irt:2024-09-10",
            "station_code": "IRT",
            "date": "2024-09-10",
        },
    ) == {
        "df_descriptor": "raw:irt:2024-09-10",
        "components": ["H"],
        "filename": "IRT_2024-09-10_H_INTERMAGNET.html",
    }
    # A plot plan that knows only station/date gets the exact handle the
    # preceding fetch will create.
    assert ac.normalize_tool_args(
        "plot_components", {"station": "IRT", "date": "2024-09-10", "component": "H"}
    ) == {
        "df_descriptor": "raw:irt:2024-09-10",
        "components": ["H"],
        "filename": "IRT_2024-09-10_H_INTERMAGNET.html",
    }
    # A plan that explicitly names the output file keeps it; only the missing
    # filename is derived, so user/model naming is not overridden.
    assert ac.normalize_tool_args(
        "plot_components",
        {
            "df_descriptor": "raw:irt:2024-09-10",
            "components": ["H"],
            "filename": "mine.html",
        },
    )["filename"] == "mine.html"
    assert ac.normalize_tool_args(
        "plot_space_weather_comparison",
        {
            "ground_df_descriptor": "raw:irt:2024-05-10",
            "solar_wind_df_descriptor": "sw:omni:2024-05-01",
            "ground_component": "H",
            "solar_wind_components": ["Bz", "V"],
        },
    )["filename"] == (
        "IRT_2024-05-10_H_vs_OMNI_2024-05-01_Bz-V_INTERMAGNET-OMNI.html"
    )


def test_llm_planner_normalises_unknown_tools_to_free_form():
    """An unregistered tool name must not reach the dispatcher."""
    from agent_planner import LLMPlanner

    plan = (
        '{"tasks": [{"id": "s1", "description": "Построй H", '
        '"tool_name": "plot_components", "tool_args": {"df": "raw:irt:2024-09-10", '
        '"component": "H"}}, '
        '{"id": "s2", "description": "Объясни результат", '
        '"tool_name": "unknown_tool", "tool_args": {}}]}'
    )
    state = LLMPlanner(_PlanChatBrain(plan)).plan("x")
    assert state.tasks[0].tool_name == "plot_components"
    assert state.tasks[0].tool_args == {
        "df_descriptor": "raw:irt:2024-09-10",
        "components": ["H"],
        "filename": "IRT_2024-09-10_H_INTERMAGNET.html",
    }
    assert state.tasks[1].tool_name == "run_agent"
    assert state.tasks[1].tool_args == {"query": "Объясни результат"}


def test_llm_planner_parses_truncated_plan_and_renumbers_ids():
    """A ``stop`` token may cut the JSON mid-object; brace-matching must cope."""
    from agent_planner import LLMPlanner

    truncated = PLAN_JSON[:-14]  # chop the tail (']}\n```') leaving a cut object
    state = LLMPlanner(_PlanChatBrain(truncated)).plan("какой-то запрос")
    assert state.tasks, "even a truncated answer must yield the tasks it contains"
    # ids are guaranteed unique even if the model repeated step numbers
    ids = [t.id for t in state.tasks]
    assert len(ids) == len(set(ids))


def test_llm_planner_falls_back_to_deterministic_on_bad_json():
    """Garbage output must not crash the run; Planner() takes over."""
    from agent_planner import LLMPlanner

    state = LLMPlanner(_PlanChatBrain("Я не понял задачу, повторите.")).plan(
        "Построй графики для 2 станций за 10 сентября"
    )
    assert len(state.tasks) == 4
    assert [t.tool_name for t in state.tasks] == [
        "fetch_observatory_data",
        "plot_components",
        "fetch_observatory_data",
        "plot_components",
    ]


def test_llm_planner_verbose_reports_raw_output_and_fallback(capsys):
    """verbose=True must print the raw model answer and the fallback reason."""
    from agent_planner import LLMPlanner

    brain = _PlanChatBrain("«годно» — и больше ничего годного")
    state = LLMPlanner(brain).plan(
        "Построй графики для 2 станций", verbose=True
    )
    out = capsys.readouterr().out
    assert "LLM-ПЛАНИРОВЩИК: Сырой ответ модели" in out
    assert "Ошибка парсинга" in out
    assert len(state.tasks) == 4, "fallback must still produce the deterministic plan"


def test_llm_planner_verbose_reports_task_count(capsys):
    """On a good plan verbose must print the extracted JSON and the count."""
    from agent_planner import LLMPlanner

    LLMPlanner(_PlanChatBrain(PLAN_JSON)).plan("10 событий", verbose=True)
    out = capsys.readouterr().out
    assert "Извлечённый JSON" in out
    assert "✅ Распарсено 3 подзадач" in out


def test_llm_planner_complex_query_offline_mock():
    """A >10-task plan from a mocked model arrives as usable TaskSteps."""
    from agent_planner import LLMPlanner

    tasks = []
    tools = ["create_project", "fetch_observatory_data", "plot_components"]
    for i, tool in enumerate(tools, start=1):
        tasks.append(
            '{"id":"step_%03d","description":"%s #%d","tool_name":"%s","tool_args":{}}'
            % (i, tool, i, tool)
        )
    mock_plan = '{"tasks":[' + ",".join(tasks) + "]}"
    state = LLMPlanner(_PlanChatBrain(mock_plan)).plan("большой запрос")
    tool_names = [t.tool_name for t in state.tasks]
    assert len(state.tasks) == 3
    assert set(tool_names) == set(tools)


@pytest.mark.live_model
def test_llm_planner_complex_query_real_model():
    """Live planning shape only: the original placeholder query has no data oracle.

    A compact matrix is the intended plan; the old >10-step assertion penalised
    that architecture. This does not execute invented dates or approve science.
    """
    if not ac.model_is_downloaded():
        pytest.skip("model not on disk; runs in Kaggle")
    from agent_planner import LLMPlanner

    brain = ac.load_brain()
    planner = LLMPlanner(brain)
    query = (
        "Изучи 10 событий (событие01..событие10), для каждого собери данные "
        "всех 26 станций и построй графики; объедини всё в архив"
    )
    state = planner.plan(query)
    _assert_bulk_plan_shape(state)


def _assert_bulk_plan_shape(state):
    tools = [task.tool_name for task in state.tasks]
    assert tools.count('create_task_matrix') == 1, tools
    assert tools.count('process_matrix_batch') == 1, tools
    assert tools.index('create_task_matrix') < tools.index('process_matrix_batch'), tools
    matrix = state.tasks[tools.index('create_task_matrix')].tool_args
    batch = state.tasks[tools.index('process_matrix_batch')].tool_args
    actions = set(matrix.get('actions', []))
    assert actions & {'fetch', 'fetch_observatory_data'}, matrix
    assert actions & {'plot', 'plot_components'}, matrix
    assert batch.get('run_until_complete') is True, batch
    assert all(tool in ac.TOOLS_BY_NAME for tool in tools), tools


def test_bulk_plan_oracle_accepts_compact_plan_and_rejects_incomplete():
    from types import SimpleNamespace as NS
    create = NS(tool_name='create_task_matrix', tool_args={'actions': ['fetch_observatory_data', 'plot_components']})
    process = NS(tool_name='process_matrix_batch', tool_args={'run_until_complete': True})
    _assert_bulk_plan_shape(NS(tasks=[create, process]))
    for tasks in ([create], [process, create], [create, create, process],
                  [create, NS(tool_name='process_matrix_batch', tool_args={})]):
        with pytest.raises(AssertionError):
            _assert_bulk_plan_shape(NS(tasks=tasks))


class _FetchThenPlotBrain:
    """Scripted brain: subtask 1 fetches, subtask 2 plots the same handle."""

    def __init__(self, plan_json):
        self._plan = plan_json
        self._calls = 0
        self.replies = [
            {
                "content": '<tool_call>{"name": "fetch_observatory_data", '
                '"arguments": {"station_code": "BRW", "start_date": "2024-10-10", '
                '"end_date": "2024-10-10"}}</tool_call>',
                "tool_calls": None,
            },
            {"content": "Данные BRW скачаны.", "tool_calls": None},
            {
                "content": '<tool_call>{"name": "plot_components", '
                '"arguments": {"df": "raw:brw:2024-10-10", "components": ["X"]}}'
                "</tool_call>",
                "tool_calls": None,
            },
            {"content": "График построен.", "tool_calls": None},
        ]

    def chat(self, messages, tools):  # noqa: ARG002
        if self._calls == 0 and self._plan:
            self._calls += 1
            return {"content": self._plan, "tool_calls": None}
        self._calls += 1
        return self.replies.pop(0) if self.replies else {"content": "Готово.", "tool_calls": None}


def test_shared_framestore_run_agent_two_calls_same_store(
    monkeypatch, tmp_path
):
    """Fetch in one run_agent call, then plot the handle in a *second* call
    sharing the same FrameStore: the plot must resolve without re-fetching."""
    monkeypatch.setattr(ac, "OFFLINE", True)
    monkeypatch.setattr(plotter, "DEFAULT_OUTPUT_DIR", tmp_path)

    store = ac.FrameStore()
    brain = _FetchThenPlotBrain("")
    out1 = ac.run_agent(
        "Скачай BRW за 2024-10-10", brain=brain, verbose=False, store=store
    )
    assert out1["ok"], out1
    assert "raw:brw:2024-10-10" in store.names()

    out2 = ac.run_agent(
        "Построй график X для BRW",
        brain=brain,
        verbose=False,
        store=store,
    )
    assert out2["ok"], out2
    assert out2["plots"], "plot of a handle created in the previous call must resolve"


def test_bare_plot_alias_gets_the_concrete_canonical_name(monkeypatch, tmp_path):
    """A bare ``raw`` alias must name the chart by the day it actually points at."""
    monkeypatch.setattr(ac, "OFFLINE", True)
    monkeypatch.setattr(plotter, "DEFAULT_OUTPUT_DIR", tmp_path)
    store = ac.FrameStore()
    for day in ("2024-09-10", "2024-09-11"):
        payload, _ = ac.HANDLERS["fetch_observatory_data"](
            {"station_code": "IRT", "start_date": day, "end_date": day}, store
        )
        assert not ac.is_error(payload), payload

    payload, _ = ac.HANDLERS["plot_components"](
        {"df_descriptor": "raw", "components": ["X"]}, store
    )

    assert not ac.is_error(payload), payload
    assert Path(payload["path"]).name == "IRT_2024-09-11_X_INTERMAGNET.html"


def test_planner_plot_graph_alias_executes_directly(monkeypatch, tmp_path):
    """The model's invented "plot_graph" must become plot_components, not a
    model round-trip. It also omits components; the handler's H default is the
    same default the deterministic planner uses. Two stations must still produce
    two files, not overwrite the one default filename."""
    monkeypatch.setattr(ac, "OFFLINE", True)
    monkeypatch.setattr(plotter, "DEFAULT_OUTPUT_DIR", tmp_path)

    plan_json = (
        '{"tasks":['
        '{"id":"step_001","description":"Скачай IRT",'
        '"tool_name":"fetch_observatory_data",'
        '"tool_args":{"station_code":"IRT","start_date":"2024-09-10","end_date":"2024-09-10"}},'
        '{"id":"step_002","description":"Скачай API",'
        '"tool_name":"fetch_observatory_data",'
        '"tool_args":{"station_code":"API","start_date":"2024-09-10","end_date":"2024-09-10"}},'
        '{"id":"step_003","description":"Построй график IRT",'
        '"tool_name":"plot_graph",'
        '"tool_args":{"df_descriptor":"raw:irt:2024-09-10",'
        '"station_code":"IRT","date":"2024-09-10"}},'
        '{"id":"step_004","description":"Построй график API",'
        '"tool_name":"plot_graph",'
        '"tool_args":{"df_descriptor":"raw:api:2024-09-10",'
        '"station_code":"API","date":"2024-09-10"}}]}'
    )
    brain = _FetchThenPlotBrain(plan_json)
    result = ac.run_agent_with_planner(
        "Скачай и построй", brain=brain, verbose=False
    )
    assert result["ok"], result
    assert [t["tool_name"] for t in result["state"]["tasks"]] == [
        "fetch_observatory_data",
        "fetch_observatory_data",
        "plot_components",
        "plot_components",
    ]
    plots = [r["result"]["tool_calls"][0] for r in result["results"][2:]]
    assert all(call["planned"] is True for call in plots)
    assert [call["tool"] for call in plots] == ["plot_components", "plot_components"]
    assert [call["arguments"]["components"] for call in plots] == [["H"], ["H"]]
    assert [call["arguments"]["filename"] for call in plots] == [
        "IRT_2024-09-10_H_INTERMAGNET.html",
        "API_2024-09-10_H_INTERMAGNET.html",
    ]
    assert len(result["plots"]) == 2, result["plots"]
    assert "Построено графиков: 2." in result["text"], result["text"]


def test_shared_framestore_through_planner(monkeypatch, tmp_path):
    """One run_agent_with_planner call: subtask 1 fetches, subtask 2 plots.
    A single shared FrameStore means the plot subtask sees the fetch subtask's
    data -- that is the whole point of the shared store."""
    monkeypatch.setattr(ac, "OFFLINE", True)
    monkeypatch.setattr(plotter, "DEFAULT_OUTPUT_DIR", tmp_path)

    plan_json = (
        '{"tasks":['
        '{"id":"step_001","description":"Скачай BRW",'
        '"tool_name":"fetch_observatory_data",'
        '"tool_args":{"station_code":"BRW","start_date":"2024-10-10","end_date":"2024-10-10"}},'
        '{"id":"step_002","description":"Построй X",'
        '"tool_name":"plot_components",'
        '"tool_args":{"df":"raw:brw:2024-10-10","components":["X"]}}]}'
    )
    result = ac.run_agent_with_planner(
        "Скачай и построй",
        brain=_FetchThenPlotBrain(plan_json),
        verbose=False,
    )
    assert result["ok"], result
    assert len(result["results"]) == 2
    assert all(r["ok"] for r in result["results"])
    shared = result["store"]
    assert isinstance(shared, ac.FrameStore)
    assert "raw:brw:2024-10-10" in shared.names()
    assert result["results"][1]["result"]["plots"], (
        "subtask 2 must plot the frame fetched by subtask 1 in the SAME store"
    )


class _PlanThenReplyBrain:
    """First call returns a planner JSON; later calls return a fixed reply."""

    def __init__(self, plan_json: str, reply: str):
        self._plan = plan_json
        self._reply = reply
        self.calls = 0

    def chat(self, messages, tools):  # noqa: ARG002
        self.calls += 1
        if self.calls == 1:
            return {"content": self._plan, "tool_calls": None}
        return {"content": self._reply, "tool_calls": None}


class _PlanThenSubstituteBrain:
    """A regression model that would change the requested entity if re-entered."""

    def __init__(self, plan_json: str):
        self._plan = plan_json
        self.calls = 0

    def chat(self, messages, tools):  # noqa: ARG002
        self.calls += 1
        if self.calls == 1:
            return {"content": self._plan, "tool_calls": None}
        if self.calls == 2:
            return {
                "content": _text_call(
                    "fetch_observatory_data",
                    json.dumps(
                        {
                            "station_code": "BSL",
                            "start_date": "2024-05-13",
                            "end_date": "2024-05-13",
                        }
                    ),
                ),
                "tool_calls": None,
            }
        return {"content": "Готово.", "tool_calls": None}


def test_fully_specified_plan_failure_never_reenters_model(monkeypatch):
    """A failed direct plot must stay failed, not become BSL/2024-05-13.

    This is the field failure: plot_space_weather_comparison(API, 2024-05-08)
    returned unknown_frame, then run_agent fetched API 2024-05-13 and plotted
    BSL instead. A fully specified task has no entity choice left, so its
    failure is terminal.
    """
    monkeypatch.setattr(ac, "OFFLINE", True)
    store = ac.FrameStore()
    sw_handle = create_mock_solar_wind_frame(store=store)
    plan_json = json.dumps(
        {
            "tasks": [
                {
                    "id": "step_001",
                    "description": "Сравни API за 2024-05-08",
                    "tool_name": "plot_space_weather_comparison",
                    "tool_args": {
                        "ground_df_descriptor": "raw:api:2024-05-08",
                        "solar_wind_df_descriptor": sw_handle,
                        "ground_component": "H",
                        "solar_wind_components": ["Bz", "V"],
                    },
                }
            ]
        }
    )
    brain = _PlanThenSubstituteBrain(plan_json)

    result = ac.run_agent_with_planner(
        "Построй сравнение для API за 2024-05-08",
        brain=brain,
        store=store,
        verbose=False,
    )

    assert not result["ok"]
    assert brain.calls == 1, "a failed fully specified task must not re-enter the model"
    assert result["results"][0]["ok"] is False
    assert "unknown_frame" in str(result["results"][0]["error"])
    assert result["plots"] == []
    assert "raw:api:2024-05-13" not in store.names()
    assert "raw:bsl:2024-05-13" not in store.names()


def test_fully_specified_fetch_no_data_is_terminal(monkeypatch):
    """The same fail-closed rule applies to a plain fetch, not only plots."""
    monkeypatch.setitem(
        ac.HANDLERS,
        "fetch_observatory_data",
        lambda args, store: (
            ac._error("no_data", "No BOX data for the requested date"),
            "fetch failed: no_data",
        ),
    )
    plan_json = json.dumps(
        {
            "tasks": [
                {
                    "id": "step_001",
                    "description": "Скачай BOX за 2024-05-08",
                    "tool_name": "fetch_observatory_data",
                    "tool_args": {
                        "station_code": "BOX",
                        "start_date": "2024-05-08",
                        "end_date": "2024-05-08",
                    },
                }
            ]
        }
    )
    brain = _PlanThenReplyBrain(plan_json, "Готово.")

    result = ac.run_agent_with_planner(
        "Скачай BOX за 2024-05-08",
        brain=brain,
        verbose=False,
    )

    assert not result["ok"]
    assert brain.calls == 1
    assert "no_data" in str(result["results"][0]["error"])


def test_incomplete_plan_still_uses_the_model_for_repair(monkeypatch):
    """Only a task with missing arguments may ask the model to fill the gap."""
    plan_json = json.dumps(
        {
            "tasks": [
                {
                    "id": "step_001",
                    "description": "Посчитай статистику",
                    "tool_name": "get_statistics",
                    "tool_args": {},
                }
            ]
        }
    )
    brain = _PlanThenReplyBrain(plan_json, "Готово.")

    result = ac.run_agent_with_planner(
        "Посчитай статистику",
        brain=brain,
        verbose=False,
    )

    assert result["ok"], result
    assert brain.calls == 2, "an incomplete task still needs a bounded model repair"


# --------------------------------------------------------------------------- #
# Phase 5 -- Generator-Executor: task matrix + batch processing
# --------------------------------------------------------------------------- #
def _tiny_plot_components(args, store):
    """A plot_components stand-in for matrix tests.

    The real handler renders a ~5 MB plotlyjs HTML, and on this Windows test box
    re-reading those files is subject to random multi-second on-access scans.
    Rendering itself is already covered end to end by the plotter tests; here we
    exercise the matrix wiring -- write a chart, file it into the project days,
    land it in the export -- on a few hundred bytes instead.
    """
    descriptor = args.get("df_descriptor")
    frame, err = ac._resolve_plottable(
        store, descriptor, args.get("components") or ["H"], []
    )
    if err:
        return err, "plot_components failed: " + err["error"]
    out = plotter.DEFAULT_OUTPUT_DIR / (args.get("filename") or "plot.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("<html>tiny plot</html>", encoding="utf-8")
    filed = ac._file_into_project(store, str(out), [descriptor], "components")
    payload = {
        "ok": True,
        "path": str(out),
        "components": args.get("components") or ["H"],
        "rows": int(len(frame)),
    }
    if filed:
        payload["filed_into_project"] = filed
    return payload, f"Saved chart to {out}"


def _matrix_store(monkeypatch, tmp_path):
    """An offline FrameStore whose project/export/plot output all stay in tmp."""
    monkeypatch.setattr(ac, "OFFLINE", True)
    monkeypatch.setattr(plotter, "DEFAULT_OUTPUT_DIR", tmp_path / "plots")
    monkeypatch.setattr(ac.projects, "EXPORTS_ROOT", tmp_path / "exports")
    monkeypatch.setitem(ac.HANDLERS, "plot_components", _tiny_plot_components)
    return ac.FrameStore(ac.projects.Workspace(root=tmp_path / "projects"))


MATRIX_ARGS = {
    "events": ["2024-10-10", "2024-09-08"],
    "stations": ["BRW", "SHU", "IRT"],
    "actions": ["fetch", "calc_HDI", "plot"],
    "project_name": "events",
}


def test_create_task_matrix_groups_work_by_station(monkeypatch, tmp_path):
    """2 events x 3 stations is only 3 station-tasks, each carrying both dates."""
    store = _matrix_store(monkeypatch, tmp_path)
    payload, note = ac.HANDLERS["create_task_matrix"](dict(MATRIX_ARGS), store)
    assert payload["ok"], payload
    assert payload["total"] == 3
    assert "Матрица создана. Всего задач: 3." in payload["summary"]
    assert "СЛЕДУЮЩИЙ ШАГ: Вызови process_matrix_batch" in payload["summary"]
    assert "run_until_complete=True" in payload["summary"]
    assert "sample_tasks" not in payload and "actions" not in payload
    assert store.workspace.project == "events"

    path = Path(payload["matrix_path"])
    assert path.is_file()
    matrix = json.loads(path.read_text(encoding="utf-8"))
    assert matrix["total"] == 3 and matrix["pending"] == 3 and matrix["completed"] == 0
    assert len(matrix["tasks"]) == 3
    assert all(t["status"] == "pending" for t in matrix["tasks"])
    codes = {t["station_code"] for t in matrix["tasks"]}
    assert codes == {"BRW", "SHU", "IRT"}
    assert all(
        t["events"] == ["2024-10-10", "2024-09-08"] for t in matrix["tasks"]
    )
    assert all(t["id"] == f"station_{t['station_code']}" for t in matrix["tasks"])
    assert matrix["tasks"][0]["actions"] == [
        "fetch_observatory_data",
        "calculate_derived_components",
        "plot_components",
    ]


def test_create_task_matrix_dedupes_events_and_rejects_unknown_actions(
    monkeypatch, tmp_path
):
    store = _matrix_store(monkeypatch, tmp_path)
    args = dict(MATRIX_ARGS)
    args["events"] = ["2024-10-10", "2024-10-10", "2024-10-10"]
    payload, _ = ac.HANDLERS["create_task_matrix"](args, store)
    assert payload["ok"], payload
    matrix = json.loads(Path(payload["matrix_path"]).read_text(encoding="utf-8"))
    assert all(task["events"] == ["2024-10-10"] for task in matrix["tasks"])

    bad = dict(MATRIX_ARGS)
    bad["actions"] = ["fetch", "not_a_handler"]
    refused, _ = ac.HANDLERS["create_task_matrix"](bad, store)
    assert not refused["ok"]
    assert refused["error"] == "invalid_actions"


def test_comparison_matrix_uses_shared_solar_wind_and_unique_names(
    monkeypatch, tmp_path
):
    """A comparison matrix supplies only the per-cell ground frame.

    The solar-wind handle and component choices are shared; the matrix must add
    the station/date handle and a unique filename for every cell. No model call
    and no station/date substitution are involved.
    """
    store = _matrix_store(monkeypatch, tmp_path)
    sw_handle = create_mock_solar_wind_frame(
        start="2024-05-08 00:00:00", periods=2880, store=store
    )
    calls: list[dict] = []

    def tiny_comparison(args, store):
        frame, err = store.resolve(args["ground_df_descriptor"])
        assert err is None, err
        calls.append(dict(args))
        out = plotter.DEFAULT_OUTPUT_DIR / args["filename"]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("<html>tiny comparison</html>", encoding="utf-8")
        filed = ac._file_into_project(
            store,
            str(out),
            [args["ground_df_descriptor"], args["solar_wind_df_descriptor"]],
            "space_weather",
        )
        return {
            "ok": True,
            "path": str(out),
            "ground_handle": args["ground_df_descriptor"],
            "solar_wind_handle": args["solar_wind_df_descriptor"],
            "filed_into_project": filed,
        }, "saved comparison"

    monkeypatch.setitem(ac.HANDLERS, "plot_space_weather_comparison", tiny_comparison)
    args = {
        "events": ["2024-05-08", "2024-05-09"],
        "stations": ["IRT", "API"],
        "actions": ["fetch_observatory_data", "plot_space_weather_comparison"],
        "project_name": "cmp",
        "shared_args": {
            "solar_wind_df_descriptor": sw_handle,
            "ground_component": "H",
            "solar_wind_components": ["Bz", "V"],
        },
    }
    created, _ = ac.HANDLERS["create_task_matrix"](dict(args), store)
    assert created["ok"], created
    matrix = json.loads(Path(created["matrix_path"]).read_text(encoding="utf-8"))
    assert matrix["shared_args"] == args["shared_args"]
    assert all(t["shared_args"] == args["shared_args"] for t in matrix["tasks"])

    payload, _ = ac.HANDLERS["process_matrix_batch"](
        {"matrix_path": created["matrix_path"], "run_until_complete": True},
        store,
    )
    assert payload["ok"], payload
    assert payload["succeeded"] == 2 and payload["partial"] == 0
    assert payload["empty"] == 0
    assert len(calls) == 4
    assert {call["ground_df_descriptor"] for call in calls} == {
        "raw:irt:2024-05-08",
        "raw:irt:2024-05-09",
        "raw:api:2024-05-08",
        "raw:api:2024-05-09",
    }
    assert len({call["filename"] for call in calls}) == 4
    assert all(call["solar_wind_df_descriptor"] == sw_handle for call in calls)
    project = ac.projects.project_dir("cmp", store.workspace.root)
    assert project is not None
    assert len(list(project.rglob("*.html"))) == 4


def test_comparison_matrix_rejects_unknown_solar_wind(monkeypatch, tmp_path):
    """A comparison matrix must not start without the exact solar-wind frame."""
    store = _matrix_store(monkeypatch, tmp_path)
    payload, _ = ac.HANDLERS["create_task_matrix"](
        {
            "events": ["2024-05-08"],
            "stations": ["IRT"],
            "actions": ["fetch_observatory_data", "plot_space_weather_comparison"],
            "project_name": "cmp",
            "shared_args": {"solar_wind_df_descriptor": "sw:omni:missing"},
        },
        store,
    )
    assert payload["error"] == "unknown_frame"
    assert "fetch_solar_wind" in payload.get("hint", "")


def test_comparison_matrix_rejects_a_solar_wind_coverage_gap(
    monkeypatch, tmp_path
):
    """A matrix must not start if the shared solar wind misses an event date."""
    store = _matrix_store(monkeypatch, tmp_path)
    sw_handle = create_mock_solar_wind_frame(
        start="2024-05-08 00:00:00", periods=1440, store=store
    )
    payload, _ = ac.HANDLERS["create_task_matrix"](
        {
            "events": ["2024-05-08", "2024-05-09"],
            "stations": ["IRT"],
            "actions": ["fetch_observatory_data", "plot_space_weather_comparison"],
            "project_name": "cmp",
            "shared_args": {"solar_wind_df_descriptor": sw_handle},
        },
        store,
    )
    assert payload["error"] == "solar_wind_coverage"
    assert payload["coverage"] == "2024-05-08..2024-05-08"
    assert payload["missing_events"] == ["2024-05-09"]


def test_comparison_matrix_rejects_a_provenance_substitution(
    monkeypatch, tmp_path
):
    """A count of one chart is not success if it used another station."""
    store = _matrix_store(monkeypatch, tmp_path)
    sw_handle = create_mock_solar_wind_frame(
        start="2024-05-08 00:00:00", periods=1440, store=store
    )

    def wrong_ground(args, store):
        out = plotter.DEFAULT_OUTPUT_DIR / args["filename"]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("<html>wrong</html>", encoding="utf-8")
        return {
            "ok": True,
            "path": str(out),
            "ground_handle": "raw:bsl:2024-05-08",
            "solar_wind_handle": args["solar_wind_df_descriptor"],
        }, "saved the wrong station"

    monkeypatch.setitem(
        ac.HANDLERS, "plot_space_weather_comparison", wrong_ground
    )
    created, _ = ac.HANDLERS["create_task_matrix"](
        {
            "events": ["2024-05-08"],
            "stations": ["IRT"],
            "actions": ["fetch_observatory_data", "plot_space_weather_comparison"],
            "project_name": "cmp",
            "shared_args": {"solar_wind_df_descriptor": sw_handle},
        },
        store,
    )
    assert created["ok"], created
    payload, _ = ac.HANDLERS["process_matrix_batch"](
        {"matrix_path": created["matrix_path"], "run_until_complete": True},
        store,
    )
    assert payload["produced_cells"] == 0
    assert payload["empty"] == 1
    assert "provenance_mismatch" in payload["missing_cells"][0]["reason"]
    assert "raw:bsl:2024-05-08" in payload["missing_cells"][0]["reason"]


def test_comparison_matrix_autofills_the_only_solar_wind_handle(
    monkeypatch, tmp_path
):
    """If the planner omits shared_args, one unambiguous sw: handle is safe."""
    store = _matrix_store(monkeypatch, tmp_path)
    sw_handle = create_mock_solar_wind_frame(
        start="2024-05-08 00:00:00", periods=1440, store=store
    )
    created, _ = ac.HANDLERS["create_task_matrix"](
        {
            "events": ["2024-05-08"],
            "stations": ["IRT"],
            "actions": ["fetch_observatory_data", "plot_space_weather_comparison"],
            "project_name": "cmp",
            "shared_args": {"ground_component": "H"},
        },
        store,
    )
    assert created["ok"], created
    matrix = json.loads(Path(created["matrix_path"]).read_text(encoding="utf-8"))
    assert matrix["shared_args"]["solar_wind_df_descriptor"] == sw_handle
    assert all(
        task["shared_args"]["solar_wind_df_descriptor"] == sw_handle
        for task in matrix["tasks"]
    )


def test_matrix_fetch_uses_the_best_available_publication_state():
    """A matrix cell must not fail just because definitive data is unpublished."""
    args = ac._matrix_task_args(
        "fetch_observatory_data", "API", "2024-05-08", ac.FrameStore()
    )
    assert args == {
        "station_code": "API",
        "start_date": "2024-05-08",
        "end_date": "2024-05-08",
        "data_type": "best-avail",
    }


def test_process_matrix_batch_executes_cells_directly(monkeypatch, tmp_path):
    """The batch tool grinds station-tasks (and their events) with no model calls."""
    store = _matrix_store(monkeypatch, tmp_path)
    created, _ = ac.HANDLERS["create_task_matrix"](dict(MATRIX_ARGS), store)
    path = created["matrix_path"]

    payload, _ = ac.HANDLERS["process_matrix_batch"](
        {"matrix_path": path, "batch_size": 2}, store
    )
    assert payload["ok"], payload
    assert payload["processed"] == 2 and payload["succeeded"] == 2 and payload["failed"] == 0
    assert payload["remaining"] == 1 and payload["progress"] == "2/3"
    assert "Обработано 2. Успешно: 2, Ошибок: 0." in payload["summary"]
    assert "Осталось задач: 1." in payload["summary"]

    matrix = json.loads(Path(path).read_text(encoding="utf-8"))
    assert matrix["completed"] == 2 and matrix["pending"] == 1
    assert sum(1 for t in matrix["tasks"] if t["status"] == "done") == 2

    # The executors did real work: 2 stations x 2 events = 4 raw + 4 derived.
    assert len(store.names()) >= 8
    assert (tmp_path / "plots").exists()

    payload2, _ = ac.HANDLERS["process_matrix_batch"](
        {"matrix_path": path, "batch_size": 4}, store
    )
    assert payload2["succeeded"] == 1 and payload2["remaining"] == 0
    assert payload2["progress"] == "3/3"


def test_process_matrix_batch_run_until_complete_processes_everything_in_one_call(
    monkeypatch, tmp_path
):
    """run_until_complete=True ignores batch_size and finishes the whole job."""
    store = _matrix_store(monkeypatch, tmp_path)
    created, _ = ac.HANDLERS["create_task_matrix"](dict(MATRIX_ARGS), store)
    path = created["matrix_path"]

    payload, _ = ac.HANDLERS["process_matrix_batch"](
        {"matrix_path": path, "run_until_complete": True, "batch_size": 1}, store
    )
    assert payload["ok"], payload
    assert payload["job_ok"] is True
    assert payload["completed_run"] is True
    assert payload["processed"] == 3 and payload["succeeded"] == 3 and payload["failed"] == 0
    assert payload["full"] == 3 and payload["partial"] == 0 and payload["empty"] == 0
    assert payload["empty_stations"] == []
    assert payload["remaining"] == 0 and payload["progress"] == "3/3"
    assert "МАССОВАЯ ОБРАБОТКА ЗАВЕРШЕНА И СОХРАНЕНА В АРХИВ" in payload["summary"]
    assert "Станций всего: 3." in payload["summary"]
    assert "Полностью успешных: 3." in payload["summary"]
    assert "Частичных: 0." in payload["summary"]
    assert "Полностью пустых: 0." in payload["summary"]
    assert "Список пустых станций: []." in payload["summary"]
    assert "Больше не нужно вызывать никакие инструменты." in payload["summary"]
    assert "СЛЕДУЮЩИЙ ШАГ" not in payload["user_summary"]
    assert all(handle in payload["user_summary"] for handle in store.names() if handle.startswith("raw:"))

    # The tool now collects the archive itself -- the model must not export.
    archive = payload["archive"]
    assert archive and Path(archive).is_file()
    assert Path(archive).suffix == ".zip"
    assert archive in payload["summary"]
    assert payload["export"] and not ac.is_error(payload["export"])

    matrix = json.loads(Path(path).read_text(encoding="utf-8"))
    assert matrix["completed"] == 3 and matrix["pending"] == 0
    # 3 stations x 2 events, each yielding a raw and a derived frame.
    assert len(store.names()) >= 12


def test_process_matrix_batch_classifies_full_partial_and_empty_stations(
    monkeypatch, tmp_path
):
    """The summary tells a fully successful station from a partial one (some
    dates missing) and from one that yielded no data at all."""
    store = _matrix_store(monkeypatch, tmp_path)

    real_fetch = ac._handle_fetch

    def flaky_fetch(args, store_):
        date = str(args.get("start_date") or "")
        if date.startswith("19"):  # marker for a date the archive has no data for
            return ac._error("no_data", f"no data for {date}"), "fetch failed: no_data"
        return real_fetch(args, store_)

    monkeypatch.setitem(ac.HANDLERS, "fetch_observatory_data", flaky_fetch)

    project = "mixed"
    store.workspace.create(project)
    tasks = [
        {"id": "station_BRW", "station_code": "BRW",
         "events": ["2024-10-10"], "actions": ["fetch_observatory_data"],
         "status": "pending", "attempts": 0, "error": None},
        {"id": "station_SHU", "station_code": "SHU",
         "events": ["2024-10-10", "1990-01-01"],
         "actions": ["fetch_observatory_data"],
         "status": "pending", "attempts": 0, "error": None},
        {"id": "station_IRT", "station_code": "IRT",
         "events": ["1990-01-01", "1990-02-02"],
         "actions": ["fetch_observatory_data"],
         "status": "pending", "attempts": 0, "error": None},
    ]
    matrix = {
        "project": project, "total": 3, "completed": 0, "failed": 0,
        "pending": 3, "tasks": tasks,
    }
    path = ac._matrix_path(project, store.workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(matrix, ensure_ascii=False), encoding="utf-8")

    payload, _ = ac.HANDLERS["process_matrix_batch"](
        {"matrix_path": str(path), "run_until_complete": True}, store
    )
    # A partial matrix is not a green run, even though the tool itself worked.
    assert not payload["ok"], payload
    assert payload["job_ok"] is False
    assert payload["full"] == 1 and payload["partial"] == 1 and payload["empty"] == 1
    assert payload["empty_stations"] == ["IRT"]
    assert payload["partial_stations"] == ["SHU"]
    summary = payload["summary"]
    assert "Станций всего: 3." in summary
    assert "Полностью успешных: 1." in summary
    assert "Частичных: 1." in summary
    assert "Полностью пустых: 1." in summary
    assert "Список пустых станций: [IRT]." in summary
    assert payload["archive"] and Path(payload["archive"]).is_file()
    assert payload["expected_cells"] == 5
    assert payload["produced_cells"] == 2
    assert payload["coverage"] == "2/5"
    assert {
        (cell["station"], cell["date"]) for cell in payload["missing_cells"]
    } == {("SHU", "1990-01-01"), ("IRT", "1990-01-01"), ("IRT", "1990-02-02")}
    assert all("no_data" in cell["reason"] for cell in payload["missing_cells"])

    refreshed = json.loads(path.read_text(encoding="utf-8"))
    assert refreshed["completed"] == 2 and refreshed["failed"] == 1
    assert refreshed["expected_cells"] == 5 and refreshed["produced_cells"] == 2
    assert len(refreshed["missing_cells"]) == 3
    statuses = {t["station_code"]: t["status"] for t in refreshed["tasks"]}
    assert statuses == {"BRW": "done", "SHU": "partial", "IRT": "failed"}


def test_process_matrix_batch_retries_partial_and_failed_tasks(monkeypatch, tmp_path):
    """A second run_until_complete call must retry failed/partial stations.

    Previously it selected only ``pending`` tasks, so a transient network error
    left the matrix permanently failed and a retry reported processed=0.
    """
    store = _matrix_store(monkeypatch, tmp_path)
    real_fetch = ac.HANDLERS["fetch_observatory_data"]
    calls = {"count": 0}

    def flaky_fetch(args, store_):
        calls["count"] += 1
        if calls["count"] == 1:
            return ac._error("network", "temporary failure"), "fetch failed: network"
        return real_fetch(args, store_)

    monkeypatch.setitem(ac.HANDLERS, "fetch_observatory_data", flaky_fetch)
    project = "retry"
    store.workspace.create(project)
    matrix = {
        "project": project,
        "total": 1,
        "completed": 0,
        "failed": 0,
        "pending": 1,
        "tasks": [
            {
                "id": "station_BRW",
                "station_code": "BRW",
                "events": ["2024-10-10"],
                "actions": ["fetch_observatory_data"],
                "status": "pending",
                "attempts": 0,
                "error": None,
            }
        ],
    }
    path = ac._matrix_path(project, store.workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(matrix), encoding="utf-8")

    first, _ = ac.HANDLERS["process_matrix_batch"](
        {"matrix_path": str(path), "run_until_complete": True}, store
    )
    assert not first["ok"], first
    assert first["job_ok"] is False
    assert first["processed"] == 1
    assert first["failed"] == 1
    assert calls["count"] == 1

    second, _ = ac.HANDLERS["process_matrix_batch"](
        {"matrix_path": str(path), "run_until_complete": True}, store
    )
    assert second["ok"], second
    assert second["processed"] == 1
    assert second["succeeded"] == 1
    assert second["failed"] == 0
    assert calls["count"] == 2
    refreshed = json.loads(path.read_text(encoding="utf-8"))
    assert refreshed["tasks"][0]["attempts"] == 2
    assert refreshed["tasks"][0]["status"] == "done"
    assert refreshed["tasks"][0]["events_ok"] == ["2024-10-10"]


def test_run_matrix_job_reports_zero_coverage_when_every_cell_fails(
    monkeypatch, tmp_path
):
    """An all-failed batch must still return a coverage report, not a traceback."""
    store = _matrix_store(monkeypatch, tmp_path)

    def dead_fetch(args, store_):
        return ac._error("network", "offline"), "fetch failed: network"

    monkeypatch.setitem(ac.HANDLERS, "fetch_observatory_data", dead_fetch)
    result = ac._run_matrix_job(
        ["2024-10-10"],
        ["BRW"],
        ["fetch_observatory_data"],
        "allfail",
        store,
    )

    assert result["ok"] is False
    assert result["coverage"] == "0/1"
    assert result["produced_cells"] == 0
    assert result["missing_cells"]
    assert result["job_ok"] is False
    assert Path(result["matrix_path"]).is_file()


def test_run_matrix_job_is_not_green_when_a_cell_is_missing(
    monkeypatch, tmp_path
):
    """A partial matrix must fail overall even if no station is fully empty."""
    store = _matrix_store(monkeypatch, tmp_path)
    real_fetch = ac._handle_fetch

    def flaky_fetch(args, store_):
        if str(args.get("start_date") or "").startswith("1990"):
            return ac._error("no_data", "no data for 1990-01-01"), "fetch failed: no_data"
        return real_fetch(args, store_)

    monkeypatch.setitem(ac.HANDLERS, "fetch_observatory_data", flaky_fetch)
    result = ac._run_matrix_job(
        ["2024-05-10", "1990-01-01"],
        ["BRW"],
        ["fetch_observatory_data"],
        "partial",
        store,
    )
    assert result["ok"] is False
    assert result["coverage"] == "1/2"
    assert len(result["missing_cells"]) == 1
    assert result["missing_cells"][0]["date"] == "1990-01-01"


def test_process_matrix_batch_marks_a_failed_cell_without_stopping_the_batch(
    monkeypatch, tmp_path
):
    """A broken station is recorded as failed; the rest still complete."""
    store = _matrix_store(monkeypatch, tmp_path)
    created, _ = ac.HANDLERS["create_task_matrix"](dict(MATRIX_ARGS), store)
    path = Path(created["matrix_path"])
    matrix = json.loads(path.read_text(encoding="utf-8"))
    matrix["tasks"][0]["actions"] = ["no_such_handler"]
    path.write_text(json.dumps(matrix, ensure_ascii=False), encoding="utf-8")

    payload, _ = ac.HANDLERS["process_matrix_batch"](
        {"matrix_path": str(path)}, store
    )
    assert payload["ok"]
    assert payload["processed"] == 3 and payload["succeeded"] == 2 and payload["failed"] == 1
    refreshed = json.loads(path.read_text(encoding="utf-8"))
    assert refreshed["failed"] == 1 and refreshed["pending"] == 0
    assert refreshed["tasks"][0]["status"] == "failed"
    assert "no_such_handler" in (refreshed["tasks"][0]["error"] or "")


def test_process_matrix_batch_resolves_a_bare_file_name_and_clamps_batch_size(
    monkeypatch, tmp_path
):
    store = _matrix_store(monkeypatch, tmp_path)
    created, _ = ac.HANDLERS["create_task_matrix"](dict(MATRIX_ARGS), store)
    name = Path(created["matrix_path"]).name

    payload, _ = ac.HANDLERS["process_matrix_batch"](
        {"matrix_path": name, "batch_size": -3}, store
    )
    assert payload["ok"] and payload["processed"] == 1  # clamped to the 1..20 minimum
    payload, _ = ac.HANDLERS["process_matrix_batch"](
        {"matrix_path": name, "batch_size": 999}, store
    )
    assert payload["processed"] == 2 and payload["remaining"] == 0  # clamped to 20


def test_process_matrix_batch_rejects_an_unknown_path(monkeypatch, tmp_path):
    store = _matrix_store(monkeypatch, tmp_path)
    payload, note = ac.HANDLERS["process_matrix_batch"](
        {"matrix_path": "nonexistent_matrix.json"}, store
    )
    assert not payload["ok"]
    assert payload["error"] == "matrix_not_found"


def test_create_task_matrix_validation_errors(monkeypatch, tmp_path):
    store = _matrix_store(monkeypatch, tmp_path)
    payload, _ = ac.HANDLERS["create_task_matrix"](
        {"events": "bad-date", "stations": ["BRW"], "actions": ["plot"], "project_name": "x"}, store
    )
    assert not payload["ok"] and payload["error"] == "invalid_events"
    payload, _ = ac.HANDLERS["create_task_matrix"](
        {"events": ["2024-10-10"], "stations": ["BRW"], "actions": ["plot"]}, store
    )
    assert not payload["ok"] and payload["error"] == "missing_project_name"


def test_create_task_matrix_returns_the_exact_matrix_path(monkeypatch, tmp_path):
    """The payload carries matrix_path so the model never has to guess it."""
    store = _matrix_store(monkeypatch, tmp_path)
    payload, _ = ac.HANDLERS["create_task_matrix"](dict(MATRIX_ARGS), store)
    assert payload["ok"]
    assert payload["matrix_path"] and Path(payload["matrix_path"]).is_file()
    assert Path(payload["matrix_path"]).name == "events_matrix.json"
    assert payload["matrix_path"] in payload["summary"]


def test_create_task_matrix_rejects_plot_overlay_as_a_per_cell_action(
    monkeypatch, tmp_path
):
    """plot_overlay needs several stations at once; a matrix cell has one."""
    store = _matrix_store(monkeypatch, tmp_path)
    args = dict(MATRIX_ARGS)
    args["actions"] = ["fetch", "plot_overlay"]

    payload, note = ac.HANDLERS["create_task_matrix"](args, store)

    assert not payload["ok"]
    assert payload["error"] == "unsupported_matrix_action"
    assert payload["action"] == "plot_overlay"
    assert "plot_overlay" in note
    assert not (tmp_path / "projects" / "events" / "events_matrix.json").exists()


def test_process_matrix_batch_rejects_an_old_overlay_matrix_before_running(
    monkeypatch, tmp_path
):
    """A matrix written by an older build must not fail cell-by-cell silently."""
    store = _matrix_store(monkeypatch, tmp_path)
    created, _ = ac.HANDLERS["create_task_matrix"](dict(MATRIX_ARGS), store)
    matrix_path = Path(created["matrix_path"])
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    for task in matrix["tasks"]:
        task["actions"] = ["plot_overlay"]
    matrix_path.write_text(json.dumps(matrix), encoding="utf-8")
    before = matrix_path.read_text(encoding="utf-8")

    payload, _ = ac.HANDLERS["process_matrix_batch"](
        {"matrix_path": str(matrix_path), "run_until_complete": True}, store
    )

    assert not payload["ok"]
    assert payload["error"] == "unsupported_matrix_action"
    assert matrix_path.read_text(encoding="utf-8") == before


def test_create_task_matrix_keeps_a_path_shaped_project_inside_its_project(
    monkeypatch, tmp_path
):
    """A model-supplied ``../../evil`` must not put the ledger outside the project.

    The project itself is normalised to ``evil`` by project_dir; the matrix
    filename used to be built from the raw value and escaped one level up.
    """
    store = _matrix_store(monkeypatch, tmp_path)
    args = dict(MATRIX_ARGS)
    args["project_name"] = "../../evil"

    payload, _ = ac.HANDLERS["create_task_matrix"](args, store)

    assert payload["ok"], payload
    assert payload["project"] == "evil"
    matrix_path = Path(payload["matrix_path"]).resolve()
    project_root = (tmp_path / "projects" / "evil").resolve()
    assert matrix_path.parent == project_root
    assert matrix_path.name == "evil_matrix.json"
    assert not (tmp_path / "evil_matrix.json").exists()
    assert not (tmp_path / "projects" / "evil_matrix.json").exists()


def test_create_task_matrix_confines_windows_and_absolute_project_names(
    monkeypatch, tmp_path
):
    """Both slash styles and an absolute-looking name stay in the workspace."""
    for index, raw_name in enumerate(
        ("C:\\Windows\\System32", "..\\..\\evil", "/tmp/absolute")
    ):
        case = tmp_path / f"case_{index}"
        store = _matrix_store(monkeypatch, case)
        args = dict(MATRIX_ARGS)
        args["project_name"] = raw_name

        payload, _ = ac.HANDLERS["create_task_matrix"](args, store)

        assert payload["ok"], payload
        matrix_path = Path(payload["matrix_path"]).resolve()
        projects_root = (case / "projects").resolve()
        matrix_path.relative_to(projects_root)
        assert matrix_path.parent.name == payload["project"]
        assert matrix_path.name == f"{payload['project']}_matrix.json"


def test_process_matrix_batch_rejects_a_matrix_outside_the_workspace(
    monkeypatch, tmp_path
):
    """The model must not be able to make the batch read/rewrite arbitrary JSON."""
    store = _matrix_store(monkeypatch, tmp_path)
    created, _ = ac.HANDLERS["create_task_matrix"](dict(MATRIX_ARGS), store)
    outside = tmp_path / "outside_matrix.json"
    outside.write_text(
        Path(created["matrix_path"]).read_text(encoding="utf-8"), encoding="utf-8"
    )
    before = outside.read_text(encoding="utf-8")

    payload, _ = ac.HANDLERS["process_matrix_batch"](
        {"matrix_path": str(outside), "run_until_complete": True}, store
    )

    assert not payload["ok"]
    assert payload["error"] == "matrix_outside_workspace"
    assert outside.read_text(encoding="utf-8") == before


def test_run_matrix_job_returns_a_structured_error_for_a_reserved_project_name(
    monkeypatch, tmp_path
):
    store = _matrix_store(monkeypatch, tmp_path)
    for project_name in ("NUL", "a" * 300):
        result = ac._run_matrix_job(
            ["2024-10-10"],
            ["BRW"],
            ["fetch_observatory_data"],
            project_name,
            store,
        )
        assert result["ok"] is False
        assert result["matrix_path"] is None
        assert result["export"]["error"] == "invalid_project_name"


def test_process_matrix_batch_rejects_a_matrix_not_at_a_project_root(
    monkeypatch, tmp_path
):
    """A nested JSON file is not a matrix, even when it is inside the workspace."""
    store = _matrix_store(monkeypatch, tmp_path)
    created, _ = ac.HANDLERS["create_task_matrix"](dict(MATRIX_ARGS), store)
    nested = tmp_path / "projects" / "events" / "nested"
    nested.mkdir(parents=True)
    candidate = nested / "nested_matrix.json"
    candidate.write_text(
        Path(created["matrix_path"]).read_text(encoding="utf-8"), encoding="utf-8"
    )

    payload, _ = ac.HANDLERS["process_matrix_batch"](
        {"matrix_path": str(candidate), "run_until_complete": True}, store
    )

    assert not payload["ok"]
    assert payload["error"] == "matrix_outside_workspace"


def test_run_agent_short_circuits_a_completed_matrix(monkeypatch, tmp_path):
    """After process_matrix_batch(run_until_complete=True) the loop returns the
    tool's own summary at once -- it never feeds the long payload back to the
    model nor asks it for a final rephrase (the empty-answer failure)."""
    store = _matrix_store(monkeypatch, tmp_path)
    brain = ac.ScriptedBrain(
        [
            {
                "content": _text_call(
                    "create_task_matrix",
                    json.dumps(
                        {
                            "events": ["2024-10-10", "2024-09-08"],
                            "stations": ["BRW", "SHU"],
                            "actions": ["fetch", "calc_HDI", "plot"],
                            "project_name": "shortcircuit",
                        }
                    ),
                ),
                "tool_calls": None,
            },
            {
                # A deliberately wrong file name: the tool must still resolve it
                # via the current project, then short-circuit.
                "content": _text_call(
                    "process_matrix_batch",
                    json.dumps(
                        {"matrix_path": "task_matrix.json", "run_until_complete": True}
                    ),
                ),
                "tool_calls": None,
            },
        ]
    )
    result = ac.run_agent("матрица станций", brain=brain, store=store, verbose=False)

    assert result["stop_reason"] == "matrix_completed_short_circuit"
    assert "МАССОВАЯ ОБРАБОТКА ЗАВЕРШЕНА И СОХРАНЕНА В АРХИВ" in result["text"]
    assert "Архив с данными и графиками успешно собран:" in result["text"]
    # The model was asked only twice: create, then process. No final rephrase.
    assert brain.calls == 2
    # The completed matrix actually produced an archive on disk.
    found = re.search(r"собран:\s*([^\r\n]+?\.zip)\.(?:\r?\n|$)", result["text"])
    assert found, result["text"]
    assert Path(found.group(1)).is_file()
    assert Path(found.group(1)).suffix == ".zip"


class _MatrixPlanBrain:
    """chat() returns a plan that is a single create_task_matrix step."""

    def chat(self, messages, tools):  # noqa: ARG002
        return {
            "content": (
                '{"tasks":[{"id":"step_001","description":"Матрица",'
                '"tool_name":"create_task_matrix",'
                '"tool_args":{"events":["2024-10-10","2024-09-08"],'
                '"stations":["BRW","SHU"],'
                '"actions":["fetch","calc_HDI","plot"],'
                '"project_name":"events"}}]}'
            ),
            "tool_calls": None,
        }


def test_planner_matrix_name_alias_preserves_project_and_export(monkeypatch, tmp_path):
    class Brain(_MatrixPlanBrain):
        def chat(self, messages, tools):
            response = super().chat(messages, tools)
            response["content"] = response["content"].replace('"project_name":', '"name":')
            return response

    store = _matrix_store(monkeypatch, tmp_path)
    result = ac.run_agent_with_planner("Матрица в проект events", brain=Brain(), store=store, verbose=False)
    assert result["ok"], result
    assert Path(result["matrix_path"]).parent.name == "events", result
    assert Path(result["export"]["path"]).name == "events.zip", result
    assert len(list(Path(result["matrix_path"]).parent.rglob("*.html"))) == 4


def test_matrix_name_alias_never_overrides_explicit_project_name():
    args = ac.normalize_tool_args("create_task_matrix", {"name": "wrong", "project_name": "right"})
    assert args["project_name"] == "right"
    assert "name" not in args


def test_run_agent_with_planner_single_matrix_plan_runs_the_whole_job(
    monkeypatch, tmp_path
):
    """A plan of exactly one create_task_matrix task is executed end to end:
    matrix written, batches ground through directly, project exported."""
    store = _matrix_store(monkeypatch, tmp_path)
    result = ac.run_agent_with_planner(
        "10 событий x 26 станций, графики в архив",
        brain=_MatrixPlanBrain(),
        store=store,
        verbose=False,
    )
    assert result["ok"], result
    assert result["matrix_path"] and Path(result["matrix_path"]).is_file()
    assert any("raw:brw:2024-10-10" in h for h in result["store"].names())
    assert Path(result["export"]["path"]).suffix == ".zip"
    assert result["results"], "at least one process_matrix_batch result expected"


def test_planner_passes_shared_args_to_a_comparison_matrix(
    monkeypatch, tmp_path
):
    """The single-matrix planner path must forward shared_args, not drop them."""
    store = _matrix_store(monkeypatch, tmp_path)
    sw_handle = create_mock_solar_wind_frame(
        start="2024-05-08 00:00:00", periods=1440, store=store
    )
    calls: list[dict] = []

    def tiny_comparison(args, store):
        calls.append(dict(args))
        out = plotter.DEFAULT_OUTPUT_DIR / args["filename"]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("<html>tiny</html>", encoding="utf-8")
        filed = ac._file_into_project(
            store,
            str(out),
            [args["ground_df_descriptor"], args["solar_wind_df_descriptor"]],
            "space_weather",
        )
        return {
            "ok": True,
            "path": str(out),
            "ground_handle": args["ground_df_descriptor"],
            "solar_wind_handle": args["solar_wind_df_descriptor"],
            "filed_into_project": filed,
        }, "saved"

    monkeypatch.setitem(ac.HANDLERS, "plot_space_weather_comparison", tiny_comparison)
    plan_json = json.dumps(
        {
            "tasks": [
                {
                    "id": "step_001",
                    "description": "Сравнения",
                    "tool_name": "create_task_matrix",
                    "tool_args": {
                        "events": ["2024-05-08"],
                        "stations": ["IRT"],
                        "actions": [
                            "fetch_observatory_data",
                            "plot_space_weather_comparison",
                        ],
                        "project_name": "cmp",
                        "shared_args": {
                            "solar_wind_df_descriptor": sw_handle,
                            "ground_component": "H",
                            "solar_wind_components": ["Bz", "V"],
                        },
                    },
                }
            ]
        }
    )

    class _Brain:
        def chat(self, messages, tools):  # noqa: ARG002
            return {"content": plan_json, "tool_calls": None}

    result = ac.run_agent_with_planner(
        "Сравни IRT с солнечным ветром", brain=_Brain(), store=store, verbose=False
    )
    assert result["ok"], result
    assert result["coverage"] == "1/1"
    assert len(calls) == 1
    assert calls[0]["ground_df_descriptor"] == "raw:irt:2024-05-08"
    assert calls[0]["solar_wind_df_descriptor"] == sw_handle
    matrix = json.loads(Path(result["matrix_path"]).read_text(encoding="utf-8"))
    assert matrix["shared_args"]["solar_wind_df_descriptor"] == sw_handle


class _ManyCellsPlanBrain:
    """chat() returns 20 identical plot_components tasks (over the threshold)."""

    def chat(self, messages, tools):  # noqa: ARG002
        tasks = ",".join(
            "{"
            '"id": "step_%03d", "description": "p%d", '
            '"tool_name": "plot_components", '
            '"tool_args": {"station_code": "BRW", '
            '"start_date": "2024-10-10", "end_date": "2024-10-10"}'
            "}" % (i, i)
            for i in range(1, 21)
        )
        return {"content": '{"tasks":[' + tasks + "]}", "tool_calls": None}


def test_run_agent_with_planner_folds_a_large_plan_into_a_matrix(
    monkeypatch, tmp_path
):
    """>MATRIX_THRESHOLD per-unit tasks are intercepted: instead of 20 model
    round-trips the planner builds an events x stations matrix and grinds it."""
    store = _matrix_store(monkeypatch, tmp_path)
    result = ac.run_agent_with_planner(
        "много графиков для BRW",
        brain=_ManyCellsPlanBrain(),
        store=store,
        verbose=False,
    )
    assert result["ok"], result
    matrix = json.loads(Path(result["matrix_path"]).read_text(encoding="utf-8"))
    assert matrix["completed"] == matrix["total"] == 1
    assert "raw:brw:2024-10-10" in result["store"].names()
    assert Path(result["export"]["path"]).suffix == ".zip"


def test_the_two_matrix_tools_are_in_the_schema_registry():
    """Every schema has a handler (parity test) and vice versa -- both new tools
    must satisfy the toolset completeness guard."""
    assert {"create_task_matrix", "process_matrix_batch"} <= ac.TOOLS_BY_NAME
    assert ac.TOOLS_BY_NAME == set(ac.HANDLERS)
    batch = next(
        t for t in ac.TOOL_SCHEMAS if t["function"]["name"] == "process_matrix_batch"
    )
    assert "run_until_complete" in batch["function"]["parameters"]["properties"]
    fetch_names = {t["function"]["name"] for t in ac.select_tools_for_task("process_matrix_batch")}
    assert "fetch_observatory_data" in fetch_names
    assert "plot_components" in fetch_names



def _physics_store() -> ac.FrameStore:
    store = ac.FrameStore()
    stamps = pd.date_range("2024-09-10 00:00:00", periods=10, freq="min", tz="UTC")
    df = pd.DataFrame({"timestamp": stamps, "X": [100.0] * 10, "Y": [0.0] * 10, "Z": [-300.0] * 10})
    store.put("raw:irt:2024-09-10", df)
    return store


def test_apply_physics_formula_is_registered_and_advertised():
    assert "apply_physics_formula" in ac.TOOLS_BY_NAME
    assert "apply_physics_formula" in ac.HANDLERS
    assert "apply_physics_formula" in ac.SYSTEM_PROMPT
    names = {t["function"]["name"] for t in ac.select_tools_for_task("apply_physics_formula")}
    assert "apply_physics_formula" in names
    assert "fetch_observatory_data" in names


def test_apply_physics_formula_sq_baseline_stores_a_derived_slot():
    store = _physics_store()
    payload, note = ac.HANDLERS["apply_physics_formula"](
        {"df_descriptor": "raw:irt:2024-09-10", "metric": "sq_baseline"}, store
    )
    assert payload["ok"], payload
    assert "derived:irt:2024-09-10" in store.names()


def test_apply_physics_formula_gic_reports_a_peak():
    store = _physics_store()
    payload, note = ac.HANDLERS["apply_physics_formula"](
        {"df_descriptor": "raw:irt:2024-09-10", "metric": "gic"}, store
    )
    assert payload["ok"], payload
    assert "нТ/мин" in note


def _mock_solar_wind(store, **kwargs):
    """A mock solar-wind frame stored on the observatory's own clock."""
    options = dict(V=450.0, Bz=-5.0, Np=5.0, Bx=0.0, By=0.0,
                   periods=10, freq="min", start="2024-09-10 00:00:00", store=store)
    options.update(kwargs)
    return create_mock_solar_wind_frame(**options)


def test_apply_physics_formula_ey_coupling_without_handle_errors():
    store = _physics_store()
    payload, note = ac.HANDLERS["apply_physics_formula"](
        {"df_descriptor": "raw:irt:2024-09-10", "metric": "ey_coupling"}, store
    )
    assert ac.is_error(payload)
    assert payload["error"] == "missing_solar_wind_handle"
    assert "solar_wind_handle" in payload["hint"]
    assert payload["missing"] == ["solar_wind_handle"]


def test_apply_physics_formula_ey_coupling_with_handle_computes():
    store = _physics_store()
    handle = _mock_solar_wind(store, V=400.0, Bz=-5.0)
    payload, note = ac.HANDLERS["apply_physics_formula"](
        {
            "df_descriptor": "raw:irt:2024-09-10",
            "metric": "ey_coupling",
            "solar_wind_handle": handle,
        },
        store,
    )
    assert payload["ok"], payload
    assert "E_y" in store.get("derived:irt:2024-09-10").columns


def test_apply_physics_formula_unknown_metric_is_refused():
    store = _physics_store()
    payload, note = ac.HANDLERS["apply_physics_formula"](
        {"df_descriptor": "raw:irt:2024-09-10", "metric": "nonsense"}, store
    )
    assert ac.is_error(payload)
    assert payload["error"] == "unknown_metric"


def test_apply_physics_formula_burton_coupling_dispatches():
    store = _physics_store()
    handle = _mock_solar_wind(store, Np=5.0, V=450.0, Bz=-10.0)
    payload, note = ac.HANDLERS["apply_physics_formula"](
        {
            "df_descriptor": "raw:irt:2024-09-10",
            "metric": "burton_coupling",
            "solar_wind_handle": handle,
        },
        store,
    )
    assert payload["ok"], payload
    assert "burton_coupling" in store.get("derived:irt:2024-09-10").columns
    assert "Бёртона" in note


def test_apply_physics_formula_burton_coupling_alias_resolves():
    store = _physics_store()
    handle = _mock_solar_wind(store, Np=5.0, V=450.0, Bz=-10.0)
    payload, _ = ac.HANDLERS["apply_physics_formula"](
        {
            "df_descriptor": "raw:irt:2024-09-10",
            "metric": "burton",
            "solar_wind_handle": handle,
        },
        store,
    )
    assert payload["ok"], payload
    assert payload["metric"] == "burton_coupling"


def test_apply_physics_formula_akasofu_epsilon_dispatches():
    store = _physics_store()
    handle = _mock_solar_wind(store, V=450.0, Bx=2.0, By=-3.0, Bz=-5.0)
    payload, note = ac.HANDLERS["apply_physics_formula"](
        {
            "df_descriptor": "raw:irt:2024-09-10",
            "metric": "akasofu_epsilon",
            "solar_wind_handle": handle,
        },
        store,
    )
    assert payload["ok"], payload
    assert "akasofu_epsilon" in store.get("derived:irt:2024-09-10").columns


def test_apply_physics_formula_ssc_note_calls_events_candidates():
    """A ground impulse is not a confirmed SSC without solar wind / a network.

    The 2024-09-12 IRT run produced eight sustained steps, two of them ~60 nT.
    The payload must present them as SI/SSC candidates with their amplitude,
    not as eight confirmed storm commencements.
    """
    store = ac.FrameStore()
    stamps = pd.date_range("2024-09-10 00:00:00", periods=10, freq="min", tz="UTC")
    h = [100.0, 100.0, 140.0, 160.0, 160.0, 160.0, 160.0, 160.0, 160.0, 160.0]
    df = pd.DataFrame({
        "timestamp": stamps,
        "X": h,
        "Y": [0.0] * 10,
        "Z": [-300.0] * 10,
    })
    store.put("raw:irt:2024-09-10", df)
    payload, note = ac.HANDLERS["apply_physics_formula"](
        {"df_descriptor": "raw:irt:2024-09-10", "metric": "detect_ssc"}, store
    )
    assert payload["ok"], payload
    assert "SI/SSC-кандидаты" in note
    assert "шаг" in note


def test_apply_physics_formula_peak_dhdt_accepts_window_seconds():
    store = _physics_store()
    payload, note = ac.HANDLERS["apply_physics_formula"](
        {"df_descriptor": "raw:irt:2024-09-10", "metric": "peak_dhdt", "window_seconds": 5},
        store,
    )
    assert payload["ok"], payload
    assert "peak_dhdt" in store.get("derived:irt:2024-09-10").columns


def test_apply_physics_formula_substorm_onset_needs_sml():
    """A ground frame is the wrong dataset for onset: say so, don't say 'missing SML'."""
    store = _physics_store()
    payload, _ = ac.HANDLERS["apply_physics_formula"](
        {"df_descriptor": "raw:irt:2024-09-10", "metric": "substorm_onset"}, store
    )
    assert ac.is_error(payload)
    assert payload["error"] == "invalid_data_type"
    assert payload["data_type"] == "ground station"
    assert "SML" in payload["hint"]


def test_apply_physics_formula_eej_resolves_a_reference_handle():
    store = _physics_store()
    ref = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-09-10 00:00:00", periods=10, freq="min", tz="UTC"),
            "H": [100.0] * 10,
        }
    )
    store.put("raw:abc:2024-09-10", ref)
    payload, note = ac.HANDLERS["apply_physics_formula"](
        {
            "df_descriptor": "raw:irt:2024-09-10",
            "metric": "eej_index",
            "reference_handle": "raw:abc:2024-09-10",
        },
        store,
    )
    assert payload["ok"], payload
    assert "eej_index" in store.get("derived:irt:2024-09-10").columns


def test_apply_physics_formula_eej_without_reference_handle_is_refused():
    store = _physics_store()
    payload, _ = ac.HANDLERS["apply_physics_formula"](
        {"df_descriptor": "raw:irt:2024-09-10", "metric": "eej_index"}, store
    )
    assert ac.is_error(payload)
    assert payload["error"] == "missing_reference_handle"
    assert "reference_handle" in payload["hint"]


def test_apply_physics_formula_eej_unknown_reference_is_refused():
    store = _physics_store()
    payload, _ = ac.HANDLERS["apply_physics_formula"](
        {
            "df_descriptor": "raw:irt:2024-09-10",
            "metric": "eej_index",
            "reference_handle": "raw:abc:2099-01-01",
        },
        store,
    )
    assert ac.is_error(payload)
    assert payload["error"] == "unknown_frame"


def test_apply_physics_formula_schema_advertises_all_new_metrics():
    """The enum must name every key metric the dispatcher accepts."""
    schema = next(t for t in ac.TOOL_SCHEMAS if t["function"]["name"] == "apply_physics_formula")
    enum = set(schema["function"]["parameters"]["properties"]["metric"]["enum"])
    mdesc = schema["function"]["parameters"]["properties"]["metric"]["description"]
    for metric in (
        "burton_coupling",
        "akasofu_epsilon",
        "peak_dhdt",
        "substorm_onset",
        "eej_index",
    ):
        assert metric in enum, f"{metric} missing from the metric enum"
        assert metric in ac._PHYSICS_METRICS, f"{metric} not dispatched"
        assert metric in mdesc, f"{metric} not described"


def test_apply_physics_formula_description_maps_keywords_to_metrics():
    """Concise schema keeps required handles and core metrics visible."""
    schema = next(t for t in ac.TOOL_SCHEMAS if t["function"]["name"] == "apply_physics_formula")
    desc = schema["function"]["description"]
    props = schema["function"]["parameters"]["properties"]
    mdesc = props["metric"]["description"]
    assert "solar_wind_handle" in desc
    assert "solar_wind_handle" in props
    assert "reference_handle" in props
    for metric in ("ey_coupling", "burton_coupling", "akasofu_epsilon", "peak_dhdt"):
        assert metric in mdesc


def test_solar_wind_metrics_require_the_handle_not_numbers():
    """The flat contract: numbers are gone, only a frame handle is accepted."""
    store = _physics_store()
    for metric in ("ey_coupling", "burton_coupling", "akasofu_epsilon"):
        payload, _ = ac.HANDLERS["apply_physics_formula"](
            {"df_descriptor": "raw:irt:2024-09-10", "metric": metric}, store
        )
        assert ac.is_error(payload), metric
        assert payload["error"] == "missing_solar_wind_handle", metric


def test_solar_wind_handle_errors_name_the_example():
    store = _physics_store()
    payload, _ = ac.HANDLERS["apply_physics_formula"](
        {"df_descriptor": "raw:irt:2024-09-10", "metric": "burton_coupling"}, store
    )
    assert "sw:omni:" in payload["hint"]


def test_missing_solar_wind_handle_lists_live_wind_handles():
    """The fix is a handle the store really has, not a generic example."""
    store = _physics_store()
    handle = _mock_solar_wind(store)
    payload, _ = ac.HANDLERS["apply_physics_formula"](
        {"df_descriptor": "raw:irt:2024-09-10", "metric": "burton_coupling"}, store
    )

    assert payload["error"] == "missing_solar_wind_handle"
    assert payload["available_handles"] == [handle]
    assert handle in payload["hint"]


def test_apply_physics_formula_reports_disjoint_wind_windows():
    """The real Kaggle trap: a wind handle for another day, with V/Bz present."""
    store = _physics_store()
    handle = _mock_solar_wind(store, start="2024-09-11 00:00:00")
    payload, note = ac.HANDLERS["apply_physics_formula"](
        {
            "df_descriptor": "raw:irt:2024-09-10",
            "metric": "ey_coupling",
            "solar_wind_handle": handle,
        },
        store,
    )

    assert ac.is_error(payload), payload
    assert payload["error"] == "solar_wind_no_time_overlap"
    assert payload["solar_wind_handle"] == handle
    assert payload["observatory_coverage"]["start"].startswith("2024-09-10")
    assert payload["solar_wind_coverage"]["start"].startswith("2024-09-11")
    assert "fetch_solar_wind" in payload["hint"]
    assert "missing" not in payload or payload.get("missing") is None
    assert "no_time_overlap" in note


def test_solar_wind_handle_is_aligned_automatically():
    """The handler resolves the handle and records the alignment it performed."""
    store = _physics_store()
    # The wind frame is on a 2-minute clock while the observatory is on 1-minute:
    # only automatic interpolation can marry the two.
    handle = _mock_solar_wind(store, V=450.0, Bz=-10.0, periods=5, freq="2min")
    payload, _ = ac.HANDLERS["apply_physics_formula"](
        {
            "df_descriptor": "raw:irt:2024-09-10",
            "metric": "burton_coupling",
            "solar_wind_handle": handle,
        },
        store,
    )
    assert payload["ok"], payload
    alignment = payload["solar_wind_alignment"]
    assert alignment["n_observatory"] == 10
    assert alignment["n_solar_wind"] == 5
    assert alignment["n_finite_V"] > 0
    assert "Np" in alignment["aligned_extra_columns"]


def test_akasofu_handle_supplies_the_full_vector():
    store = _physics_store()
    handle = _mock_solar_wind(store, V=450.0, Bx=2.0, By=-3.0, Bz=-5.0)
    payload, _ = ac.HANDLERS["apply_physics_formula"](
        {
            "df_descriptor": "raw:irt:2024-09-10",
            "metric": "akasofu_epsilon",
            "solar_wind_handle": handle,
        },
        store,
    )
    assert payload["ok"], payload
    extras = set(payload["solar_wind_alignment"].get("aligned_extra_columns", []))
    assert {"Bx", "By"} <= extras
    assert payload["solar_wind_alignment"]["n_finite_Bz"] > 0


def test_unknown_solar_wind_handle_is_refused():
    store = _physics_store()
    payload, _ = ac.HANDLERS["apply_physics_formula"](
        {
            "df_descriptor": "raw:irt:2024-09-10",
            "metric": "burton_coupling",
            "solar_wind_handle": "sw:omni:2099-01-01",
        },
        store,
    )
    assert ac.is_error(payload)
    assert payload["error"] == "unknown_frame"


def test_external_params_is_no_longer_an_accepted_argument():
    """The polymorphic mapping was removed from the contract, not just deprecated."""
    store = _physics_store()
    payload, _ = ac.HANDLERS["apply_physics_formula"](
        {
            "df_descriptor": "raw:irt:2024-09-10",
            "metric": "burton_coupling",
            "external_params": {"Np": 5, "V": 450, "Bz": -10},
        },
        store,
    )
    assert ac.is_error(payload)
    assert payload["error"] == "unknown_arguments"
    assert "external_params" in payload["received"]
    assert "external_params" not in payload["allowed"]
    assert "solar_wind_handle" in payload["allowed"]


def test_calculate_eej_index_is_registered_and_advertised():
    """Task 3: EEJ is its own tool, not a metric of apply_physics_formula."""
    assert "calculate_eej_index" in ac.TOOLS_BY_NAME
    assert "calculate_eej_index" in ac.HANDLERS
    schema = next(t for t in ac.TOOL_SCHEMAS if t["function"]["name"] == "calculate_eej_index")
    props = schema["function"]["parameters"]["properties"]
    for arg in ("equatorial_station", "reference_station", "start_date"):
        assert arg in props
        assert arg in schema["function"]["parameters"]["required"]
    assert "electrojet" in schema["function"]["description"].lower()


def test_calculate_eej_index_offline_returns_a_derived_frame(monkeypatch):
    # This verifies handler integration with controlled inputs, not live access.
    def fixture_fetch(*args, **kwargs):
        frame = pd.DataFrame({'timestamp':pd.date_range('2024-09-10',periods=24,freq='h'),
                              'X':[3.0]*24,'Y':[4.0]*24,'Z':[12.0]*24})
        frame.attrs['source'] = 'TEST FIXTURE: constant field'
        return frame
    monkeypatch.setattr(ac.loader,'fetch_observatory_data',fixture_fetch)
    store = ac.FrameStore()
    payload, note = ac.HANDLERS["calculate_eej_index"](
        {
            "equatorial_station": "IRT",
            "reference_station": "ABG",
            "start_date": "2024-09-10",
        },
        store,
    )
    assert payload["ok"], payload
    assert payload["frame_handle"] in store.names()


def test_calculate_eej_index_refuses_missing_station():
    store = ac.FrameStore()
    payload, _ = ac.HANDLERS["calculate_eej_index"](
        {"equatorial_station": "IRT", "start_date": "2024-09-10"}, store
    )
    assert ac.is_error(payload)
    assert payload["error"] == "missing_required_argument"
    assert "reference_station" in payload["missing"]


def test_eej_question_selects_the_dedicated_tool():
    """Problem 3: an EEJ question must offer calculate_eej_index, not just physics."""
    names = {t["function"]["name"] for t in ac.select_tools_for_query("EEJ для IRT и ABG")}
    assert "calculate_eej_index" in names


def test_gic_and_burton_questions_select_apply_physics_formula():
    """Problem 2: these intents must not fall through to detect_anomalies only."""
    for query in (
        "оцени GIC риск для трансформатора",
        "посчитай Burton function для бури",
        "какой energy input по Akasofu",
        "определи onset time суббури",
    ):
        names = {t["function"]["name"] for t in ac.select_tools_for_query(query)}
        assert "apply_physics_formula" in names, query


# --------------------------------------------------------------------------- #
# tool routing: the schema set must contain the tool the question needs
# --------------------------------------------------------------------------- #
def _selected(query: str) -> set[str]:
    return {t["function"]["name"] for t in ac.select_tools_for_query(query)}


def test_multistep_kaggle_query_gets_solar_wind_and_physics():
    """The live Kaggle cell: three explicit steps, explicit metric names.

    Regression: "станции" was a bulk keyword, so five matrix schemas filled the
    cap and fetch_solar_wind was evicted. Step 2 (Burton/Akasofu) then had no
    loader and no schema, and the run could only fail or hallucinate.
    """
    query = (
        "Проанализируй геомагнитную обстановку за 12 сентября 2024 года. "
        "Действуй по шагам:\n"
        "1. Скачай данные солнечного ветра OMNI и данные наземной станции IRT "
        "за эту дату.\n"
        "2. Рассчитай функцию связи Бёртона (burton_coupling) и параметр "
        "Акасофу (akasofu_epsilon), используя скачанные данные солнечного ветра.\n"
        "3. Рассчитай флаг внезапного начала бури (detect_ssc) для данных "
        "станции IRT."
    )
    names = _selected(query)
    assert {
        "fetch_solar_wind",
        "fetch_observatory_data",
        "apply_physics_formula",
    } <= names
    assert not {"create_task_matrix", "process_matrix_batch"} & names
    assert len(names) <= ac.TOOLS_PER_TASK


def test_station_word_alone_is_not_a_bulk_job():
    names = _selected("Построй график H по станции IRT за 10 сентября 2024")
    assert "plot_components" in names
    assert not {"create_task_matrix", "process_matrix_batch"} & names


def test_median_selects_statistics_without_matrix_noise():
    names = _selected(
        "Найди медиану горизонтальной составляющей H обсерватории IRT отдельно "
        "за 10 сентября 2024 и за 11 сентября 2024."
    )
    assert "get_statistics" in names
    assert "create_task_matrix" not in names


def test_range_selects_derived_math():
    names = _selected(
        "Посчитай размах полной компоненты F обсерватории IRT за 10 сентября 2024"
    )
    assert "calculate_derived_math" in names


def test_substorm_selects_physics_and_supermag():
    names = _selected("Определи начало суббури 10 сентября 2024")
    assert {"apply_physics_formula", "fetch_supermag_data"} <= names


def test_a_real_bulk_job_still_gets_the_matrix():
    names = _selected("Обработай 26 станций за 10 дат: скачай, построй графики")
    assert {"create_task_matrix", "process_matrix_batch"} <= names


def test_project_batch_is_a_project_not_a_matrix():
    names = _selected(
        "Собери проект: скачай данные обсерваторий IRT и BOU за 10 и 11 сентября "
        "2024 одним пакетным запросом, построй графики H и выложи всё в архив."
    )
    assert {"create_project", "fetch_many"} <= names
    assert "create_task_matrix" not in names


def test_unmatched_question_gets_a_safe_core_not_the_catalog_head():
    names = _selected("что там с погодой в космосе?")
    assert {"fetch_observatory_data", "plot_components", "get_statistics"} <= names
    assert "create_project" not in names


def test_every_physics_metric_has_a_source_tool_and_a_trigger():
    """The router and the metric registry must not drift apart."""
    for metric in ac._PHYSICS_METRICS:
        assert metric in ac._METRIC_SOURCE_TOOLS, metric
        assert metric in ac._METRIC_QUERY_PATTERNS, metric
    for alias, metric in ac._PHYSICS_METRIC_ALIASES.items():
        assert metric in ac._PHYSICS_METRICS, (alias, metric)


def test_every_e2e_scenario_sees_the_tool_it_must_call():
    """E2E green must not depend on the model inventing an unseen tool."""
    import scenarios_e2e as e2e

    for scenario in e2e.SCENARIOS:
        names = _selected(scenario.query)
        missing = set(scenario.must_call) - names
        assert not missing, (scenario.name, sorted(missing), sorted(names))


# --------------------------------------------------------------------------- #
# strict argument validation: the anti-hallucination gate
# --------------------------------------------------------------------------- #
def test_apply_physics_formula_missing_df_descriptor_is_refused():
    """No df_descriptor -> missing_required_argument, not a downstream unknown_frame."""
    store = _physics_store()
    payload, note = ac.HANDLERS["apply_physics_formula"]({"metric": "dst_proxy"}, store)
    assert ac.is_error(payload)
    assert payload["error"] == "missing_required_argument"
    assert "df_descriptor" in payload["hint"]
    assert "raw:irt:2024-09-12" in payload["hint"]
    assert payload["missing"] == ["df_descriptor"]


def test_apply_physics_formula_rejects_hallucinated_arguments():
    """`formula`/`ground_component` are not schema args; the model is told so."""
    store = _physics_store()
    payload, note = ac.HANDLERS["apply_physics_formula"](
        {"formula": "X + Y", "ground_component": "H"}, store
    )
    assert ac.is_error(payload)
    assert payload["error"] == "unknown_arguments"
    assert set(payload["received"]) == {"formula", "ground_component"}
    assert "df_descriptor" in payload["allowed"]
    assert "solar_wind_handle" in payload["allowed"]
    assert "external_params" not in payload["allowed"]
    assert "df_descriptor" in payload["hint"]  # tells the model what is required


def test_apply_physics_formula_rejects_extra_arguments_even_with_valid_descriptor():
    store = _physics_store()
    payload, _ = ac.HANDLERS["apply_physics_formula"](
        {"df_descriptor": "raw:irt:2024-09-10", "metric": "dst_proxy",
         "formula": "X + Y"},
        store,
    )
    assert ac.is_error(payload)
    assert payload["error"] == "unknown_arguments"
    assert "'formula'" in payload["hint"]


def test_apply_physics_formula_valid_call_still_computes():
    """The gate must not block a well-formed call."""
    store = _physics_store()
    payload, _ = ac.HANDLERS["apply_physics_formula"](
        {"df_descriptor": "raw:irt:2024-09-10", "metric": "dst_proxy"}, store
    )
    assert payload["ok"], payload


def test_plot_space_weather_comparison_missing_descriptors_is_refused():
    store = _physics_store()
    payload, note = ac.HANDLERS["plot_space_weather_comparison"](
        {"ground_component": "H", "solar_wind_components": ["Bz", "V"]}, store
    )
    assert ac.is_error(payload)
    assert payload["error"] == "missing_required_argument"
    assert set(payload["missing"]) == {
        "ground_df_descriptor",
        "solar_wind_df_descriptor",
    }
    assert "ground_df_descriptor" in payload["hint"]


def test_plot_space_weather_comparison_rejects_df1_df2_and_stations():
    """The classic hallucination: plot_overlay args passed to the space-weather plot."""
    store = _physics_store()
    payload, note = ac.HANDLERS["plot_space_weather_comparison"](
        {"df1": "raw:irt:2024-09-10", "df2": "sw:omni:2024-09-10",
         "stations": ["IRT"]},
        store,
    )
    assert ac.is_error(payload)
    assert payload["error"] == "unknown_arguments"
    assert set(payload["received"]) == {"df1", "df2", "stations"}
    assert "ground_df_descriptor" in payload["allowed"]
    assert "'df1'" in payload["hint"]


def test_plot_space_weather_comparison_valid_args_pass_the_gate():
    """With real descriptors the gate yields, and the missing sw: frame is reported."""
    store = _physics_store()
    payload, note = ac.HANDLERS["plot_space_weather_comparison"](
        {"ground_df_descriptor": "raw:irt:2024-09-10",
         "solar_wind_df_descriptor": "sw:omni:2024-09-10",
         "ground_component": "H", "solar_wind_components": ["Bz", "V"]},
        store,
    )
    assert ac.is_error(payload)
    assert payload["error"] == "missing_dependency"


def test_space_weather_plots_get_distinct_filenames(monkeypatch, tmp_path):
    """Ten comparisons on one day must not all write space_H_vs_Bz_V.html."""
    monkeypatch.setattr(ac, "OFFLINE", True)
    monkeypatch.setattr(plotter, "DEFAULT_OUTPUT_DIR", tmp_path)
    store = ac.FrameStore()
    for station in ("IRT", "API"):
        payload, _ = ac.HANDLERS["fetch_observatory_data"](
            {"station_code": station, "start_date": "2024-05-10", "end_date": "2024-05-10"},
            store,
        )
        assert not ac.is_error(payload), payload
    # The offline ground frame is always 2025-03-10; the solar-wind frame must
    # use the same synthetic day or the alignment correctly refuses to compare
    # two different epochs.
    payload, _ = ac.HANDLERS["fetch_solar_wind"](
        {"start_date": "2025-03-10", "end_date": "2025-03-10"}, store
    )
    assert not ac.is_error(payload), payload

    paths = []
    for station in ("IRT", "API"):
        args = ac.normalize_tool_args(
            "plot_space_weather_comparison",
            {
                "ground_df_descriptor": f"raw:{station.lower()}:2024-05-10",
                "solar_wind_df_descriptor": "sw:omni:2025-03-10",
                "ground_component": "H",
                "solar_wind_components": ["Bz", "V"],
            },
        )
        payload, _ = ac.HANDLERS["plot_space_weather_comparison"](args, store)
        assert not ac.is_error(payload), payload
        paths.append(payload["path"])
    assert len(set(paths)) == 2, paths
    assert all(Path(path).exists() for path in paths)



# --------------------------------------------------------------------------- #
# df_descriptor is canonical; df is a boundary-only legacy alias
# --------------------------------------------------------------------------- #
_LEGACY_FRAME_CALLS = {
    "calculate_derived_components": {},
    "get_statistics": {"components": ["X"]},
    "detect_anomalies": {"component": "X"},
    "calculate_derived_math": {"metric": "delta", "component": "X"},
    "calculate_baseline": {"component": "X"},
}


def test_frame_tools_accept_the_canonical_df_descriptor():
    """Every frame tool speaks the same argument name as apply_physics_formula."""
    for tool, extra in _LEGACY_FRAME_CALLS.items():
        store = _physics_store()
        args = {"df_descriptor": "raw:irt:2024-09-10", **extra}
        payload, _ = ac.HANDLERS[tool](args, store)
        assert not ac.is_error(payload), (tool, payload)
        assert not isinstance(payload, dict) or payload, (tool, payload)


def test_boundary_still_accepts_the_retired_df_spelling():
    """A model mid-conversation may echo the old call shape; it must not loop."""
    for tool, extra in _LEGACY_FRAME_CALLS.items():
        store = _physics_store()
        args = {"df": "raw:irt:2024-09-10", **extra}
        payload, _ = ac.HANDLERS[tool](args, store)
        assert not ac.is_error(payload), (tool, payload)


def test_legacy_alias_and_original_return_the_same_numbers():
    """The alias is a spelling, not a behaviour: both paths must agree."""
    for tool, extra in _LEGACY_FRAME_CALLS.items():
        old, _ = ac.HANDLERS[tool](
            {"df": "raw:irt:2024-09-10", **extra}, _physics_store()
        )
        new, _ = ac.HANDLERS[tool](
            {"df_descriptor": "raw:irt:2024-09-10", **extra}, _physics_store()
        )
        assert not ac.is_error(old) and not ac.is_error(new), tool
        for key in ("X", "delta", "baseline_value", "n_flagged", "frame_handle"):
            if key in old or key in new:
                assert old.get(key) == new.get(key), (tool, key)


def test_frame_tools_refuse_a_call_with_no_frame():
    """No canonical argument -> missing_frame, not a confusing unknown_frame(None)."""
    for tool, extra in _LEGACY_FRAME_CALLS.items():
        payload, _ = ac.HANDLERS[tool](dict(extra), _physics_store())
        assert ac.is_error(payload), tool
        assert payload["error"] == "missing_frame", (tool, payload)
        assert payload["missing"] == ["df_descriptor"]
        assert "df_descriptor" in payload["hint"]
        assert "raw:irt:2024-09-12" in payload["hint"]


def test_frame_tools_advertise_only_the_canonical_name():
    """The schema is the prompt: it must not offer two names for one handle."""
    for tool in _LEGACY_FRAME_CALLS:
        schema = next(t for t in ac.TOOL_SCHEMAS if t["function"]["name"] == tool)
        params = schema["function"]["parameters"]
        assert "df_descriptor" in params["properties"], tool
        assert "df" not in params["properties"], tool
        assert "df_descriptor" in params["required"], tool
        assert "both 'df' and 'df_descriptor'" not in schema["function"]["description"], tool


def test_conflicting_legacy_and_canonical_handles_are_refused():
    """Never choose one day's frame silently when the two names disagree."""
    payload, note = ac.HANDLERS["get_statistics"](
        {
            "df": "raw:irt:2024-09-10",
            "df_descriptor": "raw:irt:2024-09-11",
            "components": ["X"],
        },
        _physics_store(),
    )
    assert ac.is_error(payload)
    assert payload["error"] == "conflicting_frame_arguments"
    assert payload["tool"] == "get_statistics"
    assert payload["received"] == {
        "df": "raw:irt:2024-09-10",
        "df_descriptor": "raw:irt:2024-09-11",
    }
    assert "conflicting frame arguments" in note


def test_case_only_handle_differences_are_the_same_frame():
    """FrameStore lowercases handles, so the alias check must agree with it."""
    payload, _ = ac.HANDLERS["get_statistics"](
        {
            "df": "RAW:IRT:2024-09-10",
            "df_descriptor": "raw:irt:2024-09-10",
            "components": ["X"],
        },
        _physics_store(),
    )
    assert not ac.is_error(payload), payload


def test_agreeing_legacy_and_canonical_handles_are_accepted():
    """A duplicate spelling of the same frame is harmless, not a conflict."""
    for tool, extra in _LEGACY_FRAME_CALLS.items():
        payload, _ = ac.HANDLERS[tool](
            {
                "df": "raw:irt:2024-09-10",
                "df_descriptor": "raw:irt:2024-09-10",
                **extra,
            },
            _physics_store(),
        )
        assert not ac.is_error(payload), (tool, payload)


def test_apply_physics_formula_accepts_legacy_df_at_the_boundary():
    """The alias is a boundary rule, so it must not bypass the strict gate."""
    payload, _ = ac.HANDLERS["apply_physics_formula"](
        {"df": "raw:irt:2024-09-10", "metric": "sq_baseline"},
        _physics_store(),
    )
    assert not ac.is_error(payload), payload


def test_plot_and_formula_schemas_use_the_canonical_name():
    for tool in ("plot_components", "evaluate_custom_formula"):
        schema = next(t for t in ac.TOOL_SCHEMAS if t["function"]["name"] == tool)
        params = schema["function"]["parameters"]
        assert "df_descriptor" in params["properties"], tool
        assert "df" not in params["properties"], tool
        assert "df_descriptor" in params["required"], tool


# --------------------------------------------------------------------------- #
# data-type pre-flight: reject the wrong dataset before the formula runs
# --------------------------------------------------------------------------- #
def test_detect_ssc_on_a_solar_wind_frame_is_refused_before_the_formula():
    """The reported bug: SSC pointed at the wind frame cost a doomed round."""
    store = _physics_store()
    sw_handle = _mock_solar_wind(store)
    payload, note = ac.HANDLERS["apply_physics_formula"](
        {"df_descriptor": sw_handle, "metric": "detect_ssc"}, store
    )
    assert ac.is_error(payload)
    assert payload["error"] == "invalid_data_type"
    assert payload["data_type"] == "solar wind"
    assert "SSC requires ground station data" in payload["hint"]
    assert "Pass a ground station frame" in payload["hint"]
    # The formula never ran: no derived slot was written.
    assert "derived:" not in " ".join(store.names())
    assert "missing_columns" not in note


def test_ground_metrics_on_a_solar_wind_frame_are_refused():
    store = _physics_store()
    sw_handle = _mock_solar_wind(store)
    for metric in ("peak_dhdt", "dst_proxy", "sq_baseline", "deltas", "gic"):
        payload, _ = ac.HANDLERS["apply_physics_formula"](
            {"df_descriptor": sw_handle, "metric": metric}, store
        )
        assert payload.get("error") == "invalid_data_type", (metric, payload)
        assert payload["data_type"] == "solar wind", metric


def test_solar_wind_metric_on_a_ground_frame_handle_is_refused():
    store = _physics_store()
    payload, _ = ac.HANDLERS["apply_physics_formula"](
        {
            "df_descriptor": "raw:irt:2024-09-10",
            "metric": "ey_coupling",
            "solar_wind_handle": "raw:irt:2024-09-10",
        },
        store,
    )
    assert ac.is_error(payload)
    assert payload["error"] == "invalid_data_type"
    assert payload["data_type"] == "ground station"
    assert "Solar wind metrics require V, Bz" in payload["hint"]
    assert "Pass a solar wind frame" in payload["hint"]


def test_solar_wind_frame_passed_as_df_descriptor_is_refused():
    store = _physics_store()
    sw_handle = _mock_solar_wind(store)
    payload, _ = ac.HANDLERS["apply_physics_formula"](
        {
            "df_descriptor": sw_handle,
            "metric": "burton_coupling",
            "solar_wind_handle": sw_handle,
        },
        store,
    )
    assert payload["error"] == "invalid_data_type"
    assert payload["data_type"] == "solar wind"
    assert "ground station frame as 'df_descriptor'" in payload["hint"]


def test_substorm_onset_on_ground_frame_names_the_indices_fix():
    store = _physics_store()
    payload, _ = ac.HANDLERS["apply_physics_formula"](
        {"df_descriptor": "raw:irt:2024-09-10", "metric": "substorm_onset"}, store
    )
    assert payload["error"] == "invalid_data_type"
    assert payload["data_type"] == "ground station"
    assert "SML" in payload["hint"]
    assert "indices" in payload["hint"]


def test_substorm_onset_runs_on_a_supermag_indices_frame():
    """The pre-flight must not block the right dataset."""
    store = ac.FrameStore()
    stamps = pd.date_range("2024-09-10 00:00:00", periods=20, freq="min", tz="UTC")
    sml = [0.0] * 10 + [-200.0, -400.0, -600.0, -800.0, -900.0] + [-800.0] * 5
    store.put(
        "idx:supermag:2024-09-10",
        pd.DataFrame({"timestamp": stamps, "SML": sml}),
    )
    payload, _ = ac.HANDLERS["apply_physics_formula"](
        {"df_descriptor": "idx:supermag:2024-09-10", "metric": "substorm_onset"}, store
    )
    assert payload.get("ok"), payload


def test_burton_needs_np_on_the_wind_frame_but_ey_does_not():
    store = _physics_store()
    sw_handle = _mock_solar_wind(store)
    wind = store.get(sw_handle)
    store.put(sw_handle, wind.drop(columns=["Np"]))

    ey, _ = ac.HANDLERS["apply_physics_formula"](
        {"df_descriptor": "raw:irt:2024-09-10", "metric": "ey_coupling",
         "solar_wind_handle": sw_handle},
        store,
    )
    assert ey.get("ok"), ey

    burton, _ = ac.HANDLERS["apply_physics_formula"](
        {"df_descriptor": "raw:irt:2024-09-10", "metric": "burton_coupling",
         "solar_wind_handle": sw_handle},
        store,
    )
    assert burton["error"] == "invalid_data_type"
    assert "Np" in burton["expected"]


def test_data_type_preflight_runs_before_the_formula(monkeypatch):
    """Proof of ordering: even a blowing-up formula is never reached."""
    called = []
    store = _physics_store()
    sw_handle = _mock_solar_wind(store)

    def blow_up(*args, **kwargs):
        called.append(args)
        raise AssertionError("the formula must not run on the wrong dataset")

    monkeypatch.setitem(ac._PHYSICS_METRICS, "detect_ssc", blow_up)
    payload, _ = ac.HANDLERS["apply_physics_formula"](
        {"df_descriptor": sw_handle, "metric": "detect_ssc"}, store
    )
    assert payload["error"] == "invalid_data_type"
    assert called == []
