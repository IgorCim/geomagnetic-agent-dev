"""Stage 4 -- Gradio chat interface for the geomagnetic agent.

Talks to the Stage 3 brain through :func:`agent_core.run_agent` and draws the
figures it produced straight into the page.

Version compatibility
---------------------
This file is expected to run on whatever Gradio happens to be installed -- 4.x
and 5.x on Kaggle, 6.x in some Colab images. The one place that matters is
``gr.Chatbot``: on 4.x/5.x it defaults to ``type="tuples"`` and rejects
OpenAI-shaped messages outright with

    Error: 'Data incompatible with tuples format. Each message should be a
    list of length 2.'

so ``type="messages"`` is passed there. Gradio 6 removed the parameter
entirely (messages is the only format), and passing it anyway is a TypeError,
so the kwarg is added only when the installed version actually accepts it.
See :func:`_chatbot_kwargs`.

Design notes
------------

* **The model is loaded exactly once.** ``load_brain()`` runs in :func:`main`
  before the server exists and the object is closed over by the chat handler.
  Loading it per message would push roughly 9 GB into VRAM on every turn and OOM.

* **Plots go through a fixed row of ``gr.Plot`` components.** A ``gr.Gallery``
  accepts raster images only, and blocks cannot be created per turn. The saved
  Plotly document is parsed into a figure and sent as Plotly JSON, not as a
  multi-megabyte self-contained HTML document: the latter would ship the whole
  plotly.js bundle once per chart (about 5 MB each) on every turn.

* **A figure that cannot be recovered is never fatal.** The text answer still
  arrives and names the file; see :func:`figure_from_plot_file`.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import sys
import traceback
from functools import lru_cache
from pathlib import Path
from typing import Any

import gradio as gr

# The banner uses emoji and a stock Windows console is cp1251, where encoding
# one raises UnicodeEncodeError and kills the script before any real work.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError, OSError):
        pass

# Allow `python gradio_app.py` from the project root as well as from a Colab or
# Kaggle cell that only put the directory on sys.path.
_PROJECT_DIR = Path(__file__).resolve().parent
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

import agent_core as core  # noqa: E402  (import after the sys.path fix)
import project_store  # noqa: E402

try:
    import geomag_plotter as plotter
except ImportError:  # pragma: no cover - plotter is a hard dep in practice
    plotter = None

run_agent = core.run_agent
run_agent_with_planner = core.run_agent_with_planner
load_brain = core.load_brain
is_error = core.is_error
#: Shared with agent_core so the log's verdict and the answer's footer agree.
run_recovered = core.run_recovered
#: Where the plot tools write. Used to resolve bare filenames from the prose.
PLOTS_DIR = Path(plotter.DEFAULT_OUTPUT_DIR) if plotter else Path("plots")

GRADIO_VERSION = getattr(gr, "__version__", "unknown")


# --------------------------------------------------------------------------- #
# tuning
# --------------------------------------------------------------------------- #
#: Maximum inline previews. The download list retains every chart in the chat.
MAX_PLOTS_IN_PANEL = 12

#: The chat handler returns a flat tuple: messages, one update per figure slot,
#: then the tool log, the panel state, the file list and the cleared textbox.
HANDLER_TAIL = 4


def split_result(out: tuple) -> tuple[list, list, str, list, list, str]:
    """Split a handler result into its named parts.

    The figure slots sit between the transcript and the tail, and their count is
    ``MAX_PLOTS_IN_PANEL``. Naming the layout once keeps callers -- the tests
    especially -- from counting by hand and silently going stale.
    """
    slots = list(out[1 : 1 + MAX_PLOTS_IN_PANEL])
    log, saved, files, box = out[1 + MAX_PLOTS_IN_PANEL : 1 + MAX_PLOTS_IN_PANEL + HANDLER_TAIL]
    return list(out[0]), slots, log, list(saved), list(files), box

#: ``run_agent`` has no conversation memory of its own, but the UI keeps one
#: ``FrameStore`` per browser session so handles survive between turns. A short
#: recap of the previous turns is also prepended for date follow-ups such as
#: "and the same for 11 September". Set False for one-shot mode.
USE_HISTORY_CONTEXT = True
HISTORY_TURNS = 4

#: Public Gradio tunnels are opt-in. The UI has no authentication and the
#: SuperMAG field is a credential, so `share=True` by default would publish both
#: to anyone with the link. Set `GRADIO_SHARE=1` only for a deliberate demo.
#: `GRADIO_DEBUG=0` quiets the banner; `GEOMAG_DEBUG_PARSER=0` hides parser logs.
SHARE = os.environ.get("GRADIO_SHARE", "0").strip().lower() not in ("0", "false", "no")
DEBUG = os.environ.get("GRADIO_DEBUG", "1").strip().lower() not in ("0", "false", "no")
VERBOSE = os.environ.get("GRADIO_VERBOSE", "0").strip().lower() not in ("0", "false", "no", "")

#: `prevent_thread_lock=True` is a notebook-only mode: it returns from
#: ``launch()`` and lets the cell end while the kernel keeps the server alive.
#: In a plain script it returns, Python has nothing left to do, and the server
#: exits immediately. The CLI default therefore blocks; notebooks can opt in.
PREVENT_THREAD_LOCK = os.environ.get(
    "GRADIO_PREVENT_THREAD_LOCK", "0"
).strip().lower() not in ("0", "false", "no", "")
SERVER_NAME = os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0").strip() or "0.0.0.0"

_EXAMPLES = [
    "Скачай данные по станции Иркутск (IRT) за 10 сентября 2024, посчитай H и построй график.",
    "Сравни 10 и 11 сентября 2024 по станции IRT: построй наложенные графики H.",
    "Найди аномалии по станции NVS за 10 сентября 2024 с порогом 3 сигмы.",
]

#: Told to the user when a figure exists on disk but cannot be drawn inline.
PLOT_FALLBACK = (
    "📊 Интерактивный график сохранён в файл: {name}. "
    "(Скачивание доступно в разделе файлов)."
)


# --------------------------------------------------------------------------- #
# Gradio version compatibility
# --------------------------------------------------------------------------- #
def _chatbot_kwargs() -> dict[str, Any]:
    """Kwargs for ``gr.Chatbot`` that work on Gradio 4, 5 and 6.

    ``type="messages"`` is mandatory on 4.x/5.x, where the default is
    ``"tuples"`` and OpenAI-shaped messages are rejected. Gradio 6 dropped the
    parameter, and passing it raises TypeError.
    """
    try:
        accepted = inspect.signature(gr.Chatbot.__init__).parameters
    except (TypeError, ValueError):
        return {}
    if "type" in accepted:
        return {"type": "messages"}
    return {}


def _plotly():
    """Import plotly lazily -- only needed once a figure exists."""
    import plotly.graph_objects as go

    return go


# --------------------------------------------------------------------------- #
# message helpers
# --------------------------------------------------------------------------- #
def _message_text(value: Any) -> str:
    """Flatten a message body to plain text.

    A ``Chatbot`` value is OpenAI-shaped, but Gradio also normalises ``content``
    into a list of blocks such as ``[{"text": "...", "type": "text"}]``. Both
    forms must be handled or the recap degrades into the literal text
    ``[{'text': ...}]``.
    """
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        if "text" in value:
            return _message_text(value.get("text"))
        return _message_text(value.get("content", ""))
    if isinstance(value, (list, tuple)):
        return " ".join(_message_text(block) for block in value).strip()
    if value is None:
        return ""
    return str(value).strip()


def normalize_history(history: Any) -> list[dict[str, str]]:
    """Coerce any incoming chatbot value into ``[{"role", "content": str}]``.

    Tolerates tuples-mode input ``[(user, assistant), ...]``, messages-mode
    input, and Gradio's block-list ``content``, so the handler cannot be broken
    by whatever shape the installed Gradio hands it.
    """
    if not history:
        return []
    if isinstance(history, (str, bytes)):
        return [{"role": "user", "content": _message_text(history)}]

    messages: list[dict[str, str]] = []
    for item in history:
        try:
            if isinstance(item, dict):
                role = str(item.get("role") or "assistant")
                if role not in ("user", "assistant", "system"):
                    role = "assistant"
                text = _message_text(item.get("content", item.get("text", "")))
            elif isinstance(item, (list, tuple)):
                # tuples mode: (user, assistant) or a bare message
                if len(item) >= 2 and all(
                    isinstance(part, str) for part in item[:2]
                ):
                    role, text = "user", _message_text(item[0])
                    messages.append({"role": role, "content": text})
                    role, text = "assistant", _message_text(item[1])
                else:
                    role, text = "user", _message_text(item)
            else:
                role, text = "user", _message_text(item)
        except (AttributeError, TypeError, ValueError):
            continue
        if text:
            messages.append({"role": role, "content": text})
    return messages


def _context_from_history(
    history: list[dict[str, str]] | None,
    store: Any = None,
    include_session_state: bool = True,
) -> str:
    """Build a short recap of previous turns for the stateless agent.

    The recap carries prose only; the ``FrameStore`` carries the actual
    DataFrames. Both are needed for a useful follow-up: without the handle list
    the model sees "plot it again" but has no legal name to pass, and without
    the prose it does not know which day "it" means. The handles are references,
    not values -- the agent is still required to re-read every number through a
    tool.
    """
    if not USE_HISTORY_CONTEXT or not history:
        return ""
    turns: list[str] = []
    for message in history[-HISTORY_TURNS * 2 :]:
        if message.get("role") == "user":
            turns.append(f"- учёный спросил: {message['content'][:300]}")
        elif message.get("role") == "assistant" and message.get("content"):
            turns.append(f"- ты ответил: {message['content'][:300]}")
    handles: list[str] = []
    try:
        names = store.names() if store is not None else []
        recent = getattr(getattr(store, "conversation", None), "recent", [])
        handles = list(dict.fromkeys([str(name) for name in names[-12:]] + recent))[-12:]
    except (AttributeError, TypeError):
        handles = []
    if handles:
        turns.append(
            "- доступные handle'ы этой сессии (ссылки, не значения): "
            + ", ".join(handles)
        )
    if not turns:
        return ""
    return (
        "История реплик помогает понять продолжение; текст модели не является измерением. "
        "Числа используй из подтверждённых результатов инструментов ниже или получи инструментом, если их нет:\n"
        + "\n".join(turns)
        + ("\n" + store.conversation.context() if include_session_state and hasattr(store, "conversation") else "")
        + "\n\nНовый запрос:\n"
    )


def _as_text(result: Any) -> str:
    """Pull the assistant's answer out of whatever ``run_agent`` returned.

    ``bot_response_text`` must always be a string -- a ``None`` reaching
    ``gr.Chatbot`` is a crash, not a cosmetic bug.
    """
    if result is None:
        return "(агент ничего не вернул)"
    if isinstance(result, str):
        return result.strip() or "(пустой ответ)"
    if isinstance(result, dict):
        for key in ("text", "message", "answer", "response", "content", "reason"):
            if key not in result:
                continue
            value = result.get(key)
            if isinstance(value, str):
                if value.strip():
                    return value.strip()
                continue
            if value is not None and not isinstance(value, (dict, list, tuple)):
                return str(value).strip()
        return "(агент не вернул текст)"
    return _message_text(result) or "(пустой ответ)"


def _plot_paths(result: Any, store: Any = None) -> list[str]:
    """Best-effort list of figure paths from an agent result.

    Also picks up filenames the agent *mentioned in its own text*: the agent is
    told to list the charts it built, so when a path never made it into the
    structured ``plots`` list, the prose is the remaining place to look.
    """
    if not isinstance(result, dict):
        return []
    plots = result.get("plots") or result.get("plot") or []
    found: list[str] = []
    if isinstance(plots, (str, bytes)):
        candidate = _message_text(plots)
        if candidate:
            found.append(candidate)
    elif isinstance(plots, (list, tuple)):
        found.extend(_message_text(item) for item in plots if _message_text(item))
    else:
        found = []

    # Matrix jobs return a persisted matrix rather than one tool-log row per
    # chart. Recover only successful cells in that matrix's own project; a
    # failed retry must never display an old chart as today's successful work.
    value = result.get("matrix_path")
    if isinstance(value, str) and isinstance(store, core.FrameStore):
        matrix_path = Path(value)
        if core._matrix_path_is_allowed(matrix_path, store.workspace):
            try:
                matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
                cells = {
                    (str(task.get("station_code") or "").lower(), str(day))
                    for task in matrix.get("tasks") or []
                    for day in task.get("events_ok") or []
                }
                target = matrix_path.resolve().parent
                for row in project_store.read_chart_index(target.name, store.workspace.root):
                    relative = str(row.get("relative_path") or "")
                    parts = Path(relative).parts
                    if len(parts) < 3 or (parts[0].lower(), parts[1]) not in cells:
                        continue
                    candidate = target / relative
                    if (candidate.suffix.lower() == ".html" and candidate.is_file()
                            and project_store._is_within(target, candidate)
                            and not project_store._is_link_like(candidate)):
                        found.append(str(candidate.resolve()))
            except (OSError, ValueError, TypeError, AttributeError):
                pass

    for name in _plot_names_in_text(result.get("text")):
        path = Path(name)
        # A bare filename in the prose means "the one we just saved in plots/".
        resolved = path if path.is_absolute() else (PLOTS_DIR / path.name)
        if resolved.is_file():
            found.append(str(resolved))

    ordered: list[str] = []
    for path in found:
        if path not in ordered:
            ordered.append(path)
    return ordered


def _plot_names_in_text(text: Any) -> list[str]:
    """Find ``something.html`` mentions in the answer text."""
    if not isinstance(text, str) or ".htm" not in text:
        return []
    return re.findall(r"[\w.\-/]*\.(?:html|htm)\b", text, flags=re.IGNORECASE)


def _dedupe(saved: list[dict[str, str]]) -> list[dict[str, str]]:
    """Drop repeated paths, keeping the first (newest) occurrence.

    The panel state is shared across turns, so a figure saved twice would be
    drawn twice. Deduping here, at the render boundary, means no caller can
    produce a duplicated entry.
    """
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for entry in saved:
        path = entry.get("path", "")
        if not path or path in seen:
            continue
        seen.add(path)
        out.append(entry)
    return out


@lru_cache(maxsize=64)
def _cached_figure(path: str, mtime_ns: int, size: int) -> Any | None:
    """Parse one saved chart once per file version.

    A 5 MB self-contained Plotly document is slow to scan, and the panel used to
    re-read every chart on every turn. The mtime/size pair is part of the cache
    key, so a rewritten chart is picked up without a stale figure.
    """
    del mtime_ns, size  # part of the cache key only
    return figure_from_plot_file(path)


def _figure_for_slot(path: str) -> Any | None:
    """A parsed figure for a chart path, or ``None`` when it is not drawable."""
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    if not Path(path).is_file():
        return None
    return _cached_figure(str(Path(path).resolve()), stat.st_mtime_ns, stat.st_size)


def _slot_updates(saved: list[dict[str, str]]) -> list[dict[str, Any]]:
    """One ``gr.update`` per figure slot: a figure where there is one, hidden where not.

    A Gallery cannot be used here: it accepts raster images only, and a Plotly
    figure reaches its ``_save`` as a dict, which raises
    ``ValueError: Cannot process type as image: <class 'dict'>``. Fixed
    ``gr.Plot`` components are created once, then updated with a figure. They
    send Plotly JSON (tens of KB) rather than a self-contained HTML document
    with a fresh plotly.js bundle (about 5 MB per chart).
    """
    updates: list[dict[str, Any]] = []
    for entry in _dedupe(saved):
        if len(updates) >= MAX_PLOTS_IN_PANEL:
            # The panel is a fixed row of components. Emitting more updates than
            # there are components is a runtime error in Gradio, so the overflow
            # is dropped here rather than handed over.
            print(
                f"[web] графиков больше, чем мест в панели "
                f"({MAX_PLOTS_IN_PANEL}); остальные доступны в списке файлов"
            )
            break
        path = entry.get("path", "")
        figure = _figure_for_slot(path)
        if figure is None:
            # A non-empty file is not a drawable chart: a run killed mid-write
            # leaves something that parses but renders blank. The same predicate
            # drives _fallback_note, so "hidden" and "download it instead" agree.
            continue
        updates.append(gr.update(value=figure, visible=True))
    while len(updates) < MAX_PLOTS_IN_PANEL:
        updates.append(gr.update(value=None, visible=False))
    return updates


def _fallback_note(saved: list[dict[str, str]]) -> str:
    """Tell the user where an unreadable chart is, instead of dropping it silently."""
    for entry in saved:
        path = entry.get("path", "")
        if not path or not Path(path).is_file():
            continue
        if _figure_for_slot(path) is None:
            print(f"[web] не удалось разобрать график: {path}")
            return "\n\n" + PLOT_FALLBACK.format(name=Path(path).name)
    return ""


def _format_tool_log(tool_calls: Any, text: str = "") -> str:
    """Render the agent's tool calls as a readable markdown log.

    The accordion is the debugging channel: the calls are all listed, always.
    What changes with a recovered run is the verdict beside them. A bold red
    "ошибка" next to a call the agent then routed around tells the user nothing
    except that something broke, and it contradicts the clean answer above it --
    so a recovered failure is marked as a detour rather than a fault.

    ``run_recovered`` is imported rather than reimplemented: the decision has to
    match the one that suppressed the failure footer, or the log and the answer
    disagree about whether the run succeeded. It needs the answer text, which is
    why ``text`` is a parameter -- the call log alone cannot tell whether the
    agent got somewhere.
    """
    if not isinstance(tool_calls, (list, tuple)) or not tool_calls:
        return ""
    recovered = run_recovered(text, list(tool_calls))
    lines = ["### Журнал вызовов инструментов", ""]
    for step in tool_calls:
        if not isinstance(step, dict):
            continue
        name = step.get("tool") or "(без имени)"
        if step.get("ok"):
            mark = "OK"
        elif recovered:
            mark = "обойдено"
        else:
            mark = "**ошибка**"
        where = "план" if step.get("planned") else f"раунд {step.get('round', '?')}"
        lines.append(f"- {where} · `{name}` — {mark}")
        arguments = step.get("arguments")
        if isinstance(arguments, dict) and arguments:
            rendered = ", ".join(f"`{k}={v}`" for k, v in arguments.items())
            lines.append(f"  - аргументы: {rendered}")
        # What the handler actually did: the handle it derived, the file it
        # saved. Without this an auto-derived slot is invisible, and the user
        # cannot tell a chart of the frame they asked for from one built by a
        # fallback.
        note = step.get("note")
        if isinstance(note, str) and note:
            lines.append(f"  - {note}")
    return "\n".join(lines) if len(lines) > 2 else ""


# --------------------------------------------------------------------------- #
# figure recovery
# --------------------------------------------------------------------------- #
def _scan_json_value(text: str, index: int) -> tuple[str, int]:
    """Return the JSON value starting at ``text[index]`` and the index after it.

    A scanner is needed because the figure inside a Plotly document is a single
    JavaScript call rather than a clean JSON file, and it contains braces inside
    strings (hovertemplates and the like) that defeat a regular expression.
    """
    while index < len(text) and text[index] in " \t\r\n,":
        index += 1
    start = index
    if index >= len(text):
        raise ValueError("no JSON value at offset")

    char = text[index]
    if char in "\"'":
        quote = char
        index += 1
        while index < len(text):
            if text[index] == "\\":
                index += 2
                continue
            if text[index] == quote:
                return text[start : index + 1], index + 1
            index += 1
        raise ValueError("unterminated string")

    if char in "[{":
        depth = 0
        while index < len(text):
            current = text[index]
            if current in "\"'":
                _, index = _scan_json_value(text, index)
                continue
            if current in "[{":
                depth += 1
            elif current in "]}":
                depth -= 1
                if depth == 0:
                    return text[start : index + 1], index + 1
            index += 1
        raise ValueError("unbalanced brackets")

    while index < len(text) and text[index] not in ",;()[]{} \t\r\n":
        index += 1
    return text[start:index], index


#: JavaScript entry points that may carry a figure, with the argument position
#: of the layout. ``Plotly.animate`` takes frames before the layout, which is
#: the usual reason a naive two-argument extraction returns nothing.
_PLOT_CALLS = (
    ("Plotly.newPlot(", 2),
    ("Plotly.newPlot2(", 2),
    ("Plotly.react(", 2),
    ("Plotly.animate(", 3),
    ("Plotly.restyle(", -1),
)


def _figure_from_html(html: str) -> Any | None:
    """Try every known way a Plotly figure can be embedded in a document."""
    if not html:
        return None

    # 1. A JavaScript plotting call.
    for marker, layout_position in _PLOT_CALLS:
        cursor = 0
        while True:
            found = html.find(marker, cursor)
            if found < 0:
                break
            cursor = found + len(marker)
            if layout_position < 0:
                continue
            try:
                position = cursor
                _, position = _scan_json_value(html, position)  # target id (arg 0)
                data_text, position = _scan_json_value(html, position)  # traces (arg 1)
                # Skip whatever sits between the traces and the layout, then read
                # the layout itself. `layout_position` counts arguments from the
                # target id, and two of them have already been consumed.
                for _ in range(max(0, layout_position - 2)):
                    _, position = _scan_json_value(html, position)
                layout_text, _ = _scan_json_value(html, position)
                data = json.loads(data_text)
                layout = json.loads(layout_text) if layout_text.strip() else {}
            except (ValueError, TypeError, json.JSONDecodeError):
                continue
            if isinstance(data, list) and data:
                return _plotly().Figure(
                    data=data, layout=layout if isinstance(layout, dict) else {}
                )

    # 2. A plain JSON figure, e.g. someone passed a .json to write_html.
    stripped = html.lstrip()
    if stripped.startswith(("{", "[")):
        try:
            candidate = json.loads(stripped)
            if isinstance(candidate, dict) and isinstance(candidate.get("data"), list):
                return _plotly().Figure(data=candidate["data"],
                                        layout=candidate.get("layout") or {})
        except (ValueError, TypeError, json.JSONDecodeError):
            pass

    # 3. An embedded {"data": ..., "layout": ...} JSON block.
    for match in ("{\"data\"", "{'data'"):
        found = html.find(match)
        while found >= 0:
            try:
                blob, _ = _scan_json_value(html, found)
                candidate = json.loads(blob)
                if isinstance(candidate, dict) and isinstance(candidate.get("data"), list):
                    return _plotly().Figure(data=candidate["data"],
                                            layout=candidate.get("layout") or {})
            except (ValueError, TypeError, json.JSONDecodeError):
                pass
            found = html.find(match, found + 1)

    return None


def figure_from_plot_file(path: str) -> Any | None:
    """Rebuild a Plotly figure from a saved ``.html`` document.

    Returns ``None`` and never raises for any reason whatsoever -- a missing,
    unreadable, truncated or unfamiliar file must not be able to take down the
    chat, so every failure path collapses to ``None`` and the caller degrades
    to a text answer.
    """
    try:
        html = Path(path).read_text(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001 - OSError, ValueError, even a bad path type
        return None
    if not html.strip():
        return None
    try:
        return _figure_from_html(html)
    except Exception:  # noqa: BLE001 - a figure must never break the answer
        return None


# --------------------------------------------------------------------------- #
# the chat handler
# --------------------------------------------------------------------------- #
def _apply_session_logon(store: Any, logon: Any) -> Any:
    """Keep the SuperMAG logon on the browser session, never in ``os.environ``.

    ``gr.State`` gives each browser tab its own ``FrameStore``.  Writing the
    logon there means a second user cannot inherit the first user's credential
    through the process-wide environment.  An empty field clears the session
    value; CLI callers still get the documented environment fallback through
    ``supermag_loader.get_logon``.
    """
    if not isinstance(store, core.FrameStore):
        store = _new_session_store()
    value = logon.strip() if isinstance(logon, str) and logon.strip() else None
    store.supermag_logon = value
    return store


def _new_session_store() -> core.FrameStore:
    """Separate the active project pointer even when state must be recreated."""
    return core.FrameStore(workspace=project_store.Workspace())


def _reset_chat():
    """Clear browser conversation facts and frames; leave saved files on disk."""
    return ([], *_slot_updates([]), "", [], [], "", _new_session_store())


def make_chat_handler(brain: Any):
    """Bind ``brain`` into a Gradio handler. The brain is captured once."""

    def chat_and_plot(
        message: str,
        history: Any,
        plots_state: Any,
        store: Any = None,
    ) -> tuple:
        messages = normalize_history(history)
        saved: list[dict[str, str]] = [
            entry for entry in (plots_state or []) if isinstance(entry, dict) and entry.get("path")
        ]

        question = _message_text(message)
        if not question:
            return (
                messages,
                *_slot_updates(saved),
                "",
                saved,
                [entry["path"] for entry in saved],
                "",
            )

        # Gradio passes one gr.State object per browser session. Keeping the
        # FrameStore on that state is what lets a follow-up reuse a handle from
        # a previous turn; a fresh store per message made "plot it again" fail
        # with unknown_frame even though the chart was on screen.
        if not isinstance(store, core.FrameStore):
            store = _new_session_store()

        if VERBOSE:
            print(f"[web] запрос: {question[:120]}")

        def answer_with(text: str, log: str = "") -> tuple:
            text = text if isinstance(text, str) and text.strip() else "(пустой ответ)"
            messages.append({"role": "user", "content": question})
            messages.append({"role": "assistant", "content": text})
            return (
                messages,
                *_slot_updates(saved),
                log,
                saved,
                [entry["path"] for entry in saved],
                "",
            )

        try:
            from native_request_flow import enabled as native_enabled, prepare_contract
            native = native_enabled(brain)
            intent_plan = None if native else core.understand_request(question, brain, store, VERBOSE)
            if intent_plan and intent_plan.get('status') == 'error':
                from request_planner import planning_failure_text
                return answer_with(planning_failure_text(intent_plan),
                                   json.dumps(intent_plan, ensure_ascii=False))
            if store.conversation.summary_requested(question) and not (intent_plan and intent_plan.get('status') == 'ok'):
                return answer_with(store.conversation.summary(store, saved))
            plan = prepare_contract(question, store) if native else store.conversation.prepare(question, store, intent_plan)
            if plan.clarification:
                return answer_with(plan.clarification, "Проверка запроса до вызова модели: " + plan.clarification)
            if intent_plan and intent_plan.get('status') == 'ok':
                plan.apply_intent(intent_plan)
                if plan.clarification:return answer_with(plan.clarification)
            question_with_context = _context_from_history(messages, store, include_session_state=not native) + (question if native else plan.query)
            if not native and core.is_bulk_query(question) and not (intent_plan and intent_plan.get('status') == 'ok' and intent_plan['mode'] in ('explain','plan','clarify')):
                # A matrix-scale request is the planner's job. Sending it to
                # the single-question loop is what made a 260-cell request
                # exhaust the tool budget halfway through.
                result = run_agent_with_planner(
                    question_with_context,
                    brain=brain,
                    store=store,
                    verbose=VERBOSE,
                )
            else:
                result = None if native else core.run_bound_statistics(plan, store, verbose=VERBOSE)
                if result is None:
                    result = run_agent(
                        question_with_context,
                        brain=brain,
                        store=store,
                        verbose=VERBOSE,
                        routing_query=question if native else plan.query,
                        contract=plan,
                        intent_plan=intent_plan,
                    )
            if isinstance(result, dict):
                store.conversation.record(result.get("tool_calls") or [], store)
        except Exception as exc:  # one bad turn must not kill the server
            traceback.print_exc()
            detail = f"{type(exc).__name__}: {exc}"
            return answer_with(f"Внутренняя ошибка агента: {detail}", f"**Ошибка:** {detail}")

        text = _as_text(result)
        if isinstance(result, dict) and is_error(result) and result.get("error"):
            code = result["error"]
            detail = result.get("message") or text
            if not result.get("text"):
                text = f"Ошибка `{code}`: {detail}"
        if isinstance(result, dict) and result.get("stop_reason") == "tool_budget_exhausted":
            text += "\n\n_(лимит вызовов инструментов исчерпан, ответ неполный)_"

        # Record every figure from this turn, newest first. ``_plot_paths`` reads
        # the accumulated result, not the model's sentence, so a run cut short by
        # the tool budget still shows the charts it did manage to save.
        for path in reversed(_plot_paths(result, store)):
            if any(entry.get("path") == path for entry in saved):
                continue
            saved.insert(0, {"question": question[:80], "path": path})
        saved = _dedupe(saved)
        if len(saved) > MAX_PLOTS_IN_PANEL:
            text += (f"\n\nВ панели показаны последние {MAX_PLOTS_IN_PANEL} графиков. "
                     f"Все {len(saved)} файлов доступны в списке скачивания.")

        return answer_with(
            text + _fallback_note(saved[:MAX_PLOTS_IN_PANEL]),
            _format_tool_log(
                result.get("tool_calls") if isinstance(result, dict) else None,
                text,
            ),
        )

    return chat_and_plot


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
def _project_choices() -> list[str]:
    """Project names for the selector, newest folder last."""
    try:
        return project_store.list_projects()
    except OSError:
        return []


def _project_tree_frame(name: str) -> Any:
    """A read-only table of one project's files.

    ``interactive=False`` is the whole point: the panel is a view of what the
    agent wrote, and a user who can edit a manifest of data-version and commit
    hashes is a user who can make the archive lie about what it contains.
    """
    import pandas as pd

    rows = project_store.project_tree(name)
    if not rows:
        return pd.DataFrame(columns=["Файл", "Размер"])
    return pd.DataFrame(
        [{"Файл": r["path"], "Размер": r["size"]} for r in rows]
    )


def _project_summary(name: str) -> str:
    """One line about a project: how much data, from which commit."""
    if not name:
        return "Проект не выбран."
    manifests = project_store.iter_manifests(name)
    if not manifests:
        return f"**{name}** — пусто."
    stations = sorted({m.get("station", "?") for m in manifests if m.get("station")})
    dates = sorted({m.get("date", "?") for m in manifests if m.get("date")})
    if not stations and not dates:
        return f"**{name}** — проект создан, наборы данных пока не сохранены."
    commits = sorted({m.get("agent_commit") or "?" for m in manifests})
    rows = sum(int(m.get("rows") or 0) for m in manifests)
    return (
        f"**{name}** — {len(manifests)} наборов, {rows} строк. "
        f"Станции: {', '.join(stations)}. Дни: {len(dates)} "
        f"({dates[0]} … {dates[-1]}). Код: {commits[0][:8] if commits[0] != '?' else '?'}."
    )


def _refresh_projects(selected: str | None = None):
    """Reload the selector, keeping the current choice if it still exists."""
    choices = _project_choices()
    value = selected if selected in choices else (choices[0] if choices else None)
    return (
        gr.update(choices=choices, value=value)
        if hasattr(gr, "update")
        else {"choices": choices, "value": value},
        _project_tree_frame(value) if value else _project_tree_frame(""),
        _project_summary(value),
        gr.update(visible=False) if hasattr(gr, "update") else {"visible": False},
    )


def _make_zip(name: str) -> Any:
    """Build the ZIP on demand rather than on every keystroke."""
    if not name:
        return gr.update(visible=False) if hasattr(gr, "update") else {"visible": False}
    try:
        # A manual full-project build must not overwrite an agent's custom ZIP.
        from uuid import uuid4
        result = project_store.export_project(name, archive_name=f"full_project_{uuid4().hex}.zip")
    except OSError as exc:
        gr.Info(f"Не удалось собрать архив: {exc}")
        return gr.update(value=None, visible=False)
    if project_store.is_error(result):
        gr.Info(result["message"])
        return gr.update(value=None, visible=False)
    return gr.update(value=result["path"], visible=True)


def _project_archives(name: str) -> list[str]:
    """Expose existing default/custom ZIPs belonging to the selected project.

    Trust only the bounded manifest project field, never paths from a ZIP.
    No extraction or file creation; broken/foreign/link archives are omitted.
    """
    import zipfile
    if not name or name not in _project_choices():
        return []
    root = Path(project_store.EXPORTS_ROOT).resolve()
    found = []
    for path in sorted(root.glob("*.zip")):
        try:
            if path.is_symlink() or path.resolve().parent != root:
                continue
            with zipfile.ZipFile(path) as archive:
                info = archive.getinfo("export_manifest.json")
                if info.file_size > 65536:
                    continue
                metadata = json.loads(archive.read(info))
                if isinstance(metadata, dict) and metadata.get("project") == name:
                    found.append(str(path.resolve()))
        except (OSError, ValueError, KeyError, zipfile.BadZipFile, RuntimeError):
            continue
    return found


def build_demo(brain: Any) -> gr.Blocks:
    """Assemble the interface around an already-loaded brain."""
    chat_and_plot = make_chat_handler(brain)

    with gr.Blocks(title="Геомагнитный агент", fill_height=True) as demo:
        gr.Markdown(
            "# 🧲 Геомагнитный ИИ-агент\n"
            "Спросите про данные INTERMAGNET любой станции. Агент сам вызовет "
            "инструменты, посчитает компоненты и построит графики."
        )
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(label="Диалог", height=460, **_chatbot_kwargs())
                with gr.Row():
                    textbox = gr.Textbox(
                        label="Ваш вопрос",
                        placeholder="Например: построй график H по станции IRT за 10 сентября 2024. Отправка: кнопка или Shift+Enter.",
                        lines=2,
                        scale=5,
                    )
                    send = gr.Button("Спросить", variant="primary", scale=1)
                    reset_chat = gr.Button("Новый диалог", scale=1)
                gr.Examples(
                    _EXAMPLES,
                    inputs=textbox,
                    label="Примеры вопросов",
                    example_labels=["График H", "Сравнение двух дней", "Поиск аномалий"],
                )

            with gr.Column(scale=2):
                sm_logon = gr.Textbox(
                    label="SuperMAG Logon (опционально)",
                    placeholder="Ваш логин с supermag.jhuapl.edu",
                    type="password",
                )
                gr.Markdown("### Графики")
                # A Gallery cannot hold these charts: it accepts raster images
                # only, and a Plotly figure reaches Gallery._save as a dict:
                #   ValueError: Cannot process type as image: <class 'dict'>
                # Blocks cannot be created per turn, so the panel is a fixed row
                # of gr.Plot components. The update carries Plotly JSON, not a
                # 5 MB HTML document with its own copy of the plotly.js bundle.
                plot_slots = [
                    gr.Plot(label="", visible=False)
                    for _ in range(MAX_PLOTS_IN_PANEL)
                ]
                gr.Markdown("### Файлы графиков")
                files_view = gr.Files(label="", height=140)
                gr.Markdown(
                    "Если график не отрисован выше, он всё равно сохранён на диске "
                    "в папке `plots/` — скачайте его здесь."
                )

        with gr.Accordion("Журнал вызовов инструментов", open=False):
            tool_log = gr.Markdown(
                "Здесь появится журнал: какие инструменты вызвал агент "
                "и с какими аргументами."
            )

        with gr.Accordion("Проекты и скачивание ZIP", open=True):
            gr.Markdown(
                "Проект группирует данные по схеме `<станция>/<дата>/`, "
                "рядом с каждым набором лежит `manifest.json` — версия данных, "
                "время загрузки и коммит агента."
                "\n\nЧтобы скачать архив: нажмите «Обновить», выберите проект, "
                "нажмите «Собрать ZIP», затем «Скачать проект (ZIP)»."
            )
            with gr.Row():
                project_pick = gr.Dropdown(
                    choices=_project_choices(),
                    label="Проект",
                    interactive=True,
                    scale=4,
                )
                refresh = gr.Button("Обновить", scale=1)
            project_info = gr.Markdown("Проект не выбран.")
            # Read-only on purpose: this is a view of what the agent wrote.
            project_files = gr.Dataframe(
                headers=["Файл", "Размер"],
                label="Файлы проекта",
                interactive=False,
                wrap=True,
            )
            gr.Markdown("**Готовый архив из ответа скачивается по имени в списке ниже.** "
                        "Дополнительная сборка для этого не нужна.")
            with gr.Accordion("Дополнительно: отдельный полный архив проекта", open=False):
                build_zip = gr.Button("Создать дополнительный полный ZIP (без структуры из запроса)", scale=1)
            download = gr.DownloadButton(
                label="Скачать проект (ZIP)", visible=False, scale=1
            )
            archive_files = gr.Files(label="Готовые ZIP выбранного проекта — нажмите имя для скачивания", height=140)

        plots_state = gr.State([])
        # One FrameStore per browser session. The chat handler mutates it, so a
        # follow-up can plot a handle fetched in an earlier turn without the
        # model having to re-download the data.
        session_store = gr.State(_new_session_store)

        def submit(text, history, state, logon, store):
            if not _message_text(text):
                gr.Info("Введите вопрос.")
                return gr.skip()
            # Keep the credential on this browser session's FrameStore.  It is
            # passed explicitly to the SuperMAG handler and never written to the
            # process environment, where another session could read it.
            store = _apply_session_logon(store, logon)
            return chat_and_plot(text, history, state, store)

        outputs = [
            chatbot,
            *plot_slots,
            tool_log,
            plots_state,
            files_view,
            textbox,
        ]
        send.click(
            submit,
            inputs=[textbox, chatbot, plots_state, sm_logon, session_store],
            outputs=outputs,
        )
        textbox.submit(
            submit,
            inputs=[textbox, chatbot, plots_state, sm_logon, session_store],
            outputs=outputs,
        )
        reset_chat.click(_reset_chat, inputs=[], outputs=outputs + [session_store], api_name="reset_chat")

        # Projects: selecting one reloads its tree; the ZIP is built on demand so
        # that opening the accordion never walks the whole tree.
        project_outputs = [project_pick, project_files, project_info, download]
        refresh.click(
            lambda: _refresh_projects(),
            outputs=project_outputs,
        ).then(_project_archives, inputs=[project_pick], outputs=[archive_files])
        project_pick.change(
            lambda name: _refresh_projects(name),
            inputs=[project_pick],
            outputs=project_outputs,
        ).then(_project_archives, inputs=[project_pick], outputs=[archive_files])
        build_zip.click(
            _make_zip,
            inputs=[project_pick],
            outputs=[download],
        ).then(_project_archives, inputs=[project_pick], outputs=[archive_files])

    return demo


def main() -> None:
    print(f"🎛 Gradio {GRADIO_VERSION}")
    # Load the brain exactly once, before the server exists.
    print("⏳ Загружаю Qwen 2.5 14B в VRAM (один раз на весь сеанс)...")
    brain = load_brain()
    if is_error(brain):
        print(f"\n❌ Мозг не загрузился: {brain.get('error')}: {brain.get('message')}")
        print(f"   совет: {brain.get('hint', 'проверьте ячейку установки CUDA и наличие GPU')}")
        raise SystemExit(1)
    print("✅ Мозг в VRAM.")

    demo = build_demo(brain)
    print("🌐 Запускаю интерфейс...")
    demo.launch(
        share=SHARE,
        debug=DEBUG,
        server_name=SERVER_NAME,
        prevent_thread_lock=PREVENT_THREAD_LOCK,
        quiet=False,
    )


if __name__ == "__main__":
    main()
