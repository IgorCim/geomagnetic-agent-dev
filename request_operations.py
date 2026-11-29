"""Isolated second phase: select operations after intent, never execute them.

The model cannot change targets, download permission or explanation requirements.
This is not connected to the production agent before real-model review.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from datetime import date

import request_planner as registry

PROTOCOL = 'request-operations-v1'
MAX_INPUT_CHARS = 8000
MAX_OUTPUT_TOKENS = 220
MAX_WORK = 8
MAX_OFFERED = 10
NETWORK_TOOLS = frozenset({
    'fetch_observatory_data', 'fetch_solar_wind', 'fetch_geomagnetic_indices',
    'fetch_supermag_data', 'get_noaa_space_weather_context', 'get_iswa_forecast',
    'get_iswa_perturbation_map', 'fetch_many', 'process_matrix_batch',
})
FRAME_TOOLS = frozenset({
    'calculate_derived_components', 'get_statistics', 'calculate_baseline',
    'calculate_derived_math', 'evaluate_custom_formula', 'detect_anomalies',
    'apply_physics_formula', 'calculate_eej_index', 'plot_components',
    'plot_comparison', 'plot_overlay', 'plot_space_weather_comparison',
})
SCOPE_FIELDS = ('data_work', 'download', 'explanation', 'previous_inputs', 'stations', 'dates', 'date_scope')
SYSTEM = (
    'Select only the operations needed to produce ALL results requested in the original request. '
    'Return JSON work: a list of registered ids, no answer or paraphrase. '
    'Intent flags, targets and download permission are already fixed; do not reinterpret them. '
    'work identifies requested results; code adds source/derived-component dependencies. '
    'Do not add a plot if none is requested. A method mentioned for a future research plan is not permission to run it. '
    'Distinguish requested means plus missing-value counts from a baseline alone. '
    'Use metric ids only when that physical result is requested; a quantity name is not a station. '
    'Catalog meanings follow; full executor schemas are not supplied here.\n'
)


def _clean(text, private=()):
    for secret in (os.environ.get('SUPERMAG_LOGON', ''), *private):
        if isinstance(secret, str) and secret:
            text = text.replace(secret, '[redacted]')
    return text


def schema(intent):
    names = [name for name in registry.CAPABILITIES if intent['download'] != 'forbidden' or name not in NETWORK_TOOLS]
    return {'type': 'object', 'additionalProperties': False,
            'properties': {'work': {'type': 'array', 'minItems': 1, 'maxItems': MAX_WORK,
                                    'items': {'type': 'string', 'enum': names + list(registry.METRICS)}}},
            'required': ['work']}


def _snapshot(intent, private=()):
    if intent.get('status') != 'ok' or intent.get('action') not in ('execute', 'discuss', 'clarify'):
        raise ValueError('accepted first-phase intent required')
    if any(type(intent.get(key)) is not bool for key in ('data_work', 'explanation', 'previous_inputs')):
        raise ValueError('invalid intent flags')
    if intent.get('download') not in ('allowed', 'forbidden'):
        raise ValueError('invalid download permission')
    result = {key: copy.deepcopy(intent[key]) for key in SCOPE_FIELDS}
    result['request_text'] = _clean(intent['request_text'], private)
    return result


def _inputs_metadata(inputs, private=()):
    rows = []
    if not isinstance(inputs, (list, tuple)) or len(inputs) > 16:
        raise ValueError('input metadata budget')
    for item in inputs:
        if not isinstance(item, dict) or not isinstance(item.get('handle'), str):
            raise ValueError('input handle required')
        row = {key: copy.deepcopy(item[key]) for key in ('handle', 'rows', 'start', 'end', 'columns') if key in item}
        rows.append(json.loads(_clean(json.dumps(row, ensure_ascii=False), private)))
    return rows


def _missing_markers(intent, inputs):
    """Check named station/date markers, not sample coverage or scientific quality."""
    missing = []
    for station in intent['stations']:
        for day in intent['dates']:
            present = False
            for item in inputs:
                parts = item['handle'].split(':', 2)
                if len(parts) != 3 or parts[1].lower() != station.lower():
                    continue
                try:
                    start = date.fromisoformat(str(item.get('start', parts[2]))[:10])
                    end = date.fromisoformat(str(item.get('end', item.get('start', parts[2])))[:10])
                    present = start <= date.fromisoformat(day) <= end
                except ValueError:
                    continue
                if present:
                    break
            if not present:
                missing.append(station + ':' + day)
    return missing


def decode(value, intent, inputs):
    if not isinstance(value, dict) or set(value) != {'work'}:
        raise ValueError('only operation ids may be returned')
    work = value['work']
    if not isinstance(work, list) or not 1 <= len(work) <= MAX_WORK or any(not isinstance(x, str) for x in work):
        raise ValueError('invalid operation selection')
    if set(work) - set(schema(intent)['properties']['work']['items']['enum']):
        raise ValueError('operation unregistered or forbidden')
    selected = list(dict.fromkeys(work))
    metrics = [name for name in selected if name in registry.METRICS]
    operator = lambda metric: 'calculate_eej_index' if metric == 'eej_index' else 'apply_physics_formula'
    required = list(dict.fromkeys([name for name in selected if name in registry.CAPABILITIES] + [operator(metric) for metric in metrics]))
    mode = 'analyze' if intent['explanation'] else 'execute'
    plan = dict(mode=mode, tools=required, metrics=metrics, stations=intent['stations'], dates=intent['dates'])
    offered = registry.expand_tools(plan, has_ground=any(i['handle'].startswith(('raw:', 'derived:')) for i in inputs))
    if intent['download'] == 'forbidden':
        offered = [name for name in offered if name not in NETWORK_TOOLS]
    if len(offered) > MAX_OFFERED:
        raise ValueError('executor schema budget')
    needs_frames = bool(set(required) & FRAME_TOOLS)
    missing = _missing_markers(intent, inputs) if needs_frames else []
    if needs_frames and not intent['stations'] and not inputs:
        missing = ['existing_session_input']
    blocked = intent['download'] == 'forbidden' and bool(missing)
    return dict(status='blocked' if blocked else 'ok', reason='missing_existing_input' if blocked else '',
                selected_work=selected, required_operations=required, required_metrics=metrics,
                offered_tools=offered, dependency_tools=[name for name in offered if name not in required],
                missing_input_markers=missing, input_coverage='marker check only; executor must verify actual coverage and columns')


def select(brain, intent, available_inputs=(), source_access=None, private_values=()):
    raw = ''
    diagnostics = {'protocol': PROTOCOL}
    try:
        snapshot = _snapshot(intent, private_values)
        inputs = _inputs_metadata(available_inputs, private_values)
        if intent['action'] != 'execute':
            return dict(status='ok', selected_work=[], required_operations=[], required_metrics=[], offered_tools=[],
                        dependency_tools=[], intent=snapshot, model_called=False, diagnostics=diagnostics)
        arguments = schema(snapshot)
        allowed = set(arguments['properties']['work']['items']['enum'])
        catalogue = {**registry.CAPABILITIES, **registry.METRIC_PURPOSES}
        system = SYSTEM + '\n'.join(name + ': ' + purpose for name, purpose in catalogue.items() if name in allowed)
        payload = dict(request=snapshot['request_text'], intent={key: snapshot[key] for key in SCOPE_FIELDS},
                       available_inputs=inputs, source_access={'supermag_logon_configured': bool((source_access or {}).get('supermag_logon_configured', False))})
        messages = [dict(role='system', content=system), dict(role='user', content=_clean(json.dumps(payload, ensure_ascii=False), private_values))]
        chars = sum(len(m['content']) for m in messages) + len(json.dumps(arguments))
        diagnostics.update(input_chars_with_schema=chars, max_output_tokens=MAX_OUTPUT_TOKENS,
                           request_sha256=hashlib.sha256(snapshot['request_text'].encode()).hexdigest())
        if chars > MAX_INPUT_CHARS:
            raise ValueError('operation input budget')
        print(f'[OPERATION JSON] max_tokens={MAX_OUTPUT_TOKENS} temperature=0', flush=True)
        response = brain._llm.create_chat_completion(messages=messages, response_format={'type': 'json_object', 'schema': arguments},
                                                    temperature=0.0, max_tokens=MAX_OUTPUT_TOKENS)
        choice = response['choices'][0]
        raw = _clean(choice['message'].get('content') or '', private_values)
        diagnostics.update(finish_reason=choice.get('finish_reason'), usage=response.get('usage'))
        if choice.get('finish_reason') not in (None, 'stop'):
            raise ValueError('incomplete operation output')
        return dict(**decode(json.loads(raw), snapshot, inputs), intent=snapshot, model_called=True, raw_response=raw, diagnostics=diagnostics)
    except Exception as exc:
        return dict(status='error', reason=_clean(type(exc).__name__ + ': ' + str(exc), private_values),
                    raw_response=raw, diagnostics=diagnostics)
