"""Isolated first-phase intent flags; no catalogue, paraphrase or execution.

The original user request is retained for later operation selection. This
prototype is not connected to the production agent until real-model acceptance.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import date

import request_planner as entities

PROTOCOL = 'request-scope-v3'
MAX_INPUT_CHARS = 6000
MAX_OUTPUT_TOKENS = 220
SCHEMA = {
    'type': 'object', 'additionalProperties': False,
    'properties': {
        'data_work': {'type': 'boolean'},
        'download': {'type': 'string', 'enum': ['allowed', 'forbidden']},
        'explanation': {'type': 'boolean'},
        'previous_inputs': {'type': 'boolean'},
        'stations': {'type': 'array', 'maxItems': 8, 'items': {'type': 'string', 'pattern': '^[A-Za-z]{3}$'}},
        'dates': {'type': 'array', 'maxItems': 8, 'items': {'type': 'string', 'pattern': '^[0-9]{4}-[0-9]{2}-[0-9]{2}$'}},
        'date_scope': {'type': 'string', 'enum': ['days', 'range']},
    },
    'required': ['data_work', 'download', 'explanation', 'previous_inputs', 'stations', 'dates', 'date_scope'],
}
SYSTEM = (
    'Classify the CURRENT request into flags and targets only. No answers, questions or paraphrase. '
    'data_work=true if actual retrieval, calculation or files/plots are requested now, even if data is absent or explanation is also requested. '
    'It is false for text critique, explaining obtained results, conversation, or proposing a future method without running it. '
    'explanation=true if reasons, interpretation, a justified choice, critique or a research plan are requested; also true when calculations AND explanation are requested. False for numbers/files alone. '
    'download=forbidden if retrieval is prohibited or only existing data may be used; otherwise allowed. Read final instructions too. '
    'previous_inputs=true ONLY if the current request refers back to earlier inputs/results (same data, that table). Naming targets or banning downloads alone does not refer back. '
    'Use current stations/dates and verified station_labels; previous_handles only resolve an actual reference back. Do not invent inputs. '
    'GIC/SML/SME/SMU/SSC are quantities, not stations. date_scope=days for separate days, range for a continuous interval.'
)


def _clean(text, private=()):
    for secret in (os.environ.get('SUPERMAG_LOGON', ''), *private):
        if isinstance(secret, str) and secret:
            text = text.replace(secret, '[redacted]')
    return text


def validate(value, query, context='', aliases=None, previous_handles=()):
    if not isinstance(value, dict) or set(value) != set(SCHEMA['required']):
        raise ValueError('invalid scope fields')
    for key in ('data_work', 'explanation', 'previous_inputs'):
        if type(value[key]) is not bool:
            raise ValueError('invalid ' + key)
    for key in ('download', 'date_scope'):
        if value[key] not in SCHEMA['properties'][key]['enum']:
            raise ValueError('invalid ' + key)
    result = dict(value)
    result.update(action='execute' if value['data_work'] else 'discuss', question='', request_text=query)
    for key in ('stations', 'dates'):
        data = value[key]
        if not isinstance(data, list) or len(data) > 8 or any(not isinstance(x, str) for x in data):
            raise ValueError('invalid ' + key)
        result[key] = list(dict.fromkeys(data))
    result['stations'] = [s.lower() for s in result['stations']]
    if any(not re.fullmatch('[a-z]{3}', s) or s.upper() in entities.NON_STATION_CODES for s in result['stations']):
        raise ValueError('invalid station entity')
    operational = entities.unquoted(query)
    explicit_days = entities.explicit_dates(operational)
    explicit_codes = {x.lower() for x in re.findall(r'\b[A-Z]{3}\b', operational) if x not in entities.NON_STATION_CODES}
    explicit_codes |= entities.mentioned_stations(operational, aliases)
    previous = list(dict.fromkeys(previous_handles))
    result.update(context_fields=[], previous_bound=[], unresolved_previous=value['previous_inputs'] and not previous)
    if value['previous_inputs'] and len(previous) == 1:
        parts = previous[0].split(':')
        if len(parts) == 3:
            family, source, day = parts
            if not result['dates']:
                result['dates'] = [day]
                result['context_fields'].append('dates')
            if not result['stations'] and family in ('raw', 'derived', 'math', 'formula', 'anomalies') and re.fullmatch('[a-z]{3}', source) and source.upper() not in entities.NON_STATION_CODES:
                result['stations'] = [source]
                result['context_fields'].append('stations')
            if result['dates'] != [day] or (result['stations'] and source not in result['stations']):
                raise ValueError('previous input does not match requested target')
            result['previous_bound'] = previous
    if value['previous_inputs'] and len(previous) > 1 and not explicit_codes and not explicit_days:
        result.update(action='clarify', question='Какие из предыдущих данных использовать? Уточните станцию и дату.')
    evidence = query + '\n' + context + '\n' + ' '.join(previous)
    known_days = entities.explicit_dates(evidence)
    for day in result['dates']:
        if date.fromisoformat(day).isoformat() != day or day not in known_days:
            raise ValueError('invented date')
    for code in result['stations']:
        if not re.search(r'(?<![a-z])' + re.escape(code) + r'(?![a-z])', evidence, re.I) and code not in entities.mentioned_stations(evidence, aliases):
            raise ValueError('invented station')
    if result['action'] == 'execute':
        if explicit_days and set(result['dates']) != explicit_days:
            raise ValueError('current dates lost')
        if explicit_codes and set(result['stations']) != explicit_codes:
            raise ValueError('current stations lost')
    result['reuse_only'] = value['download'] == 'forbidden'
    result['mode'] = ('analyze' if value['explanation'] else 'execute') if result['action'] == 'execute' else ('clarify' if result['action'] == 'clarify' else 'explain')
    return result


def request_json(brain, messages, schema, max_tokens):
    print(f'[SCOPE JSON] max_tokens={max_tokens} temperature=0', flush=True)
    response = brain._llm.create_chat_completion(messages=messages, response_format={'type': 'json_object', 'schema': schema}, temperature=0.0, max_tokens=max_tokens)
    choice = response['choices'][0]
    return dict(content=choice['message'].get('content') or '', finish_reason=choice.get('finish_reason'), usage=response.get('usage'))


def understand(brain, query, context='', aliases=None, previous_handles=(), private_values=()):
    """Classify intent once; retain the full request for subsequent tool mapping."""
    known = aliases or {}
    codes = entities.mentioned_stations(query, known) | {x.lower() for x in re.findall(r'\b[A-Z]{3}\b', query) if x not in entities.NON_STATION_CODES}
    codes.update(h.split(':')[1] for h in previous_handles if len(h.split(':')) == 3 and re.fullmatch('[a-z]{3}', h.split(':')[1]))
    labels = {code.upper(): known.get(code.upper(), known.get(code)) for code in sorted(codes)}
    payload = dict(request=query, session=context[:1600], previous_handles=list(previous_handles), station_labels=labels)
    messages = [dict(role='system', content=SYSTEM), dict(role='user', content=_clean(json.dumps(payload, ensure_ascii=False), private_values))]
    chars = sum(len(m['content']) for m in messages) + len(json.dumps(SCHEMA))
    if chars > MAX_INPUT_CHARS:
        return dict(status='error', reason='scope_input_budget')
    raw = ''
    reply = {}
    try:
        reply = request_json(brain, messages, SCHEMA, MAX_OUTPUT_TOKENS)
        raw = _clean(reply['content'], private_values)
        if reply.get('finish_reason') not in (None, 'stop'):
            raise ValueError('incomplete scope output')
        result = validate(json.loads(raw), query, context, aliases, previous_handles)
        result['request_text'] = _clean(query, private_values)
        return dict(status='ok', **result, raw_response=raw, diagnostics=dict(protocol=PROTOCOL, input_chars_with_schema=chars, request_sha256=hashlib.sha256(query.encode()).hexdigest(), max_output_tokens=MAX_OUTPUT_TOKENS, finish_reason=reply.get('finish_reason'), usage=reply.get('usage')))
    except Exception as exc:
        return dict(status='error', reason=_clean(type(exc).__name__ + ': ' + str(exc), private_values), raw_response=raw,
                    diagnostics=dict(protocol=PROTOCOL, input_chars_with_schema=chars, finish_reason=reply.get('finish_reason'), usage=reply.get('usage')))
