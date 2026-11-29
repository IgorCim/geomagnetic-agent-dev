"""Isolated first phase of request understanding; no tool catalogue or execution.

Not wired into the production agent until the real-model scope probe is accepted.
This extracts current intent and constraints, not a scientific conclusion.
"""
from __future__ import annotations
import hashlib,json,os,re
from datetime import date
import request_planner as entities

MAX_INPUT_CHARS=6000
MAX_OUTPUT_TOKENS=220
MAX_OUTPUT_ITEM_CHARS=240
SCHEMA={'type':'object','additionalProperties':False,'properties':{
 'data_work':{'type':'boolean'},
 'download':{'type':'string','enum':['allowed','forbidden']},
 'answer':{'type':'string','enum':['facts','interpretation','plan']},
 'reference':{'type':'string','enum':['specified','previous','session','none']},
 'stations':{'type':'array','maxItems':8,'items':{'type':'string','pattern':'^[A-Za-z]{3}$'}},
 'dates':{'type':'array','maxItems':8,'items':{'type':'string','pattern':'^[0-9]{4}-[0-9]{2}-[0-9]{2}$'}},
 'date_scope':{'type':'string','enum':['days','range']},
 'outputs':{'type':'array','maxItems':6,'items':{'type':'string'}}},
 'required':['data_work','download','answer','reference','stations','dates','date_scope','outputs']}
SYSTEM=(
 'Extract the results the user requests NOW. JSON only; do not answer the request or formulate questions. '
 'data_work=true when actual retrieval, calculation or files/plots are requested. It stays true when data is absent or explanation is also requested. '
 'data_work=false ONLY for explaining already obtained results, text critique, ordinary conversation, or proposing a future method without doing it. '
 '"Calculate and explain" means true/interpretation. "Propose how to calculate, do not run it" means false/plan. '
 'Availability and missing inputs are checked later by code; they do not change what was requested. '
 'download=forbidden if retrieval is prohibited or only existing data may be used; otherwise allowed. Read final instructions too. '
 'answer=facts for numbers/files, interpretation for reasons, plan for methods. '
 'reference=previous/session for earlier inputs; specified for named targets; none for text without data. '
 'Use verified station_labels and previous_handles; never invent targets. GIC/SML/SME/SMU/SSC are quantities, not stations. '
 'date_scope=days for separate dates, range for a continuous interval. '
 'outputs: short descriptions of ALL requested results, not their answers. Group statistics of one component together; keep plots and requested explanations. Do not repeat background or setup.'
)


def _clean(text,private=()):
    for secret in (os.environ.get('SUPERMAG_LOGON',''),*private):
        if isinstance(secret,str) and secret:text=text.replace(secret,'[redacted]')
    return text


def validate(value,query,context='',aliases=None,previous_handles=()):
    if not isinstance(value,dict) or set(value)-set(SCHEMA['properties']):raise ValueError('invalid scope fields')
    if type(value.get('data_work')) is not bool:raise ValueError('invalid requested data work')
    for key in ('download','answer','reference','date_scope'):
        if value.get(key) not in SCHEMA['properties'][key]['enum']:raise ValueError('invalid '+key)
    result=dict(value)
    result['action']='execute' if value['data_work'] else 'discuss'
    result['question']=''
    for key in ('stations','dates','outputs'):
        data=value.get(key)
        limit=6 if key=='outputs' else 8
        if not isinstance(data,list) or len(data)>limit or any(not isinstance(x,str) for x in data):raise ValueError('invalid '+key)
        result[key]=list(dict.fromkeys(data))
    if any(not x.strip() or len(x)>MAX_OUTPUT_ITEM_CHARS for x in result['outputs']):raise ValueError('invalid requested output')
    if result['action']=='execute' and not result['outputs']:raise ValueError('execution has no requested output')
    result['stations']=[s.lower() for s in result['stations']]
    if any(not re.fullmatch('[a-z]{3}',s) or s.upper() in entities.NON_STATION_CODES for s in result['stations']):raise ValueError('invalid station entity')
    operational=entities.unquoted(query)
    explicit_days=entities.explicit_dates(operational)
    explicit_codes={x.lower() for x in re.findall(r'\b[A-Z]{3}\b',operational) if x not in entities.NON_STATION_CODES}
    explicit_codes|=entities.mentioned_stations(operational,aliases)
    # Resolve only a formally identified previous input, never station/date
    # guesses from an old user request or from model prose.
    previous=list(dict.fromkeys(previous_handles))
    result['context_fields']=[]
    if result['reference'] in ('previous','session') and len(previous)==1:
        parts=previous[0].split(':')
        if len(parts)==3:
            family,source,day=parts
            if not result['dates']:
                result['dates']=[day];result['context_fields'].append('dates')
            if not result['stations'] and family in ('raw','derived','math','formula','anomalies') and re.fullmatch('[a-z]{3}',source) and source.upper() not in entities.NON_STATION_CODES:
                result['stations']=[source];result['context_fields'].append('stations')
            if not explicit_days and result['dates']!=[day]:raise ValueError('previous input date changed')
            if not explicit_codes and result['stations'] and source not in result['stations']:raise ValueError('previous input station changed')
    if result['reference']=='previous' and len(previous)>1 and not explicit_codes and not explicit_days:
        result.update(action='clarify',question='Какие из предыдущих данных использовать? Уточните станцию и дату.',outputs=[])
    evidence=query+'\n'+context+'\n'+' '.join(previous)
    known_days=entities.explicit_dates(evidence)
    for day in result['dates']:
        if date.fromisoformat(day).isoformat()!=day or day not in known_days:raise ValueError('invented date')
    for code in result['stations']:
        if not re.search(r'(?<![a-z])'+re.escape(code)+r'(?![a-z])',evidence,re.I) and code not in entities.mentioned_stations(evidence,aliases):raise ValueError('invented station')
    if result['action']=='execute':
        if explicit_days and set(result['dates'])!=explicit_days:raise ValueError('current dates lost')
        if explicit_codes and set(result['stations'])!=explicit_codes:raise ValueError('current stations lost')
    result['reuse_only']=result['download']=='forbidden'
    result['mode']=('analyze' if result['answer']=='interpretation' else 'execute') if result['action']=='execute' else ('clarify' if result['action']=='clarify' else ('plan' if result['answer']=='plan' else 'explain'))
    return result


def request_json(brain,messages,schema,max_tokens):
    print(f'[SCOPE JSON] max_tokens={max_tokens} temperature=0',flush=True)
    response=brain._llm.create_chat_completion(messages=messages,response_format={'type':'json_object','schema':schema},temperature=0.0,max_tokens=max_tokens)
    choice=response['choices'][0]
    return dict(content=choice['message'].get('content') or '',finish_reason=choice.get('finish_reason'),usage=response.get('usage'))


def understand(brain,query,context='',aliases=None,previous_handles=(),private_values=()):
    """One short semantic call; never calls the old selector or an executor."""
    known=aliases or {}
    codes=entities.mentioned_stations(query,known) | {x.lower() for x in re.findall(r'\b[A-Z]{3}\b',query) if x not in entities.NON_STATION_CODES}
    codes.update(h.split(':')[1] for h in previous_handles if len(h.split(':'))==3 and re.fullmatch('[a-z]{3}',h.split(':')[1]))
    labels={code.upper():known.get(code.upper(),known.get(code)) for code in sorted(codes)}
    payload=dict(request=query,session=context[:1600],previous_handles=list(previous_handles),station_labels=labels)
    messages=[dict(role='system',content=SYSTEM),dict(role='user',content=_clean(json.dumps(payload,ensure_ascii=False),private_values))]
    chars=sum(len(m['content']) for m in messages)+len(json.dumps(SCHEMA))
    if chars>MAX_INPUT_CHARS:return dict(status='error',reason='scope_input_budget')
    raw='';reply={}
    try:
        reply=request_json(brain,messages,SCHEMA,MAX_OUTPUT_TOKENS)
        raw=_clean(reply['content'],private_values)
        if reply.get('finish_reason') not in (None,'stop'):raise ValueError('incomplete scope output')
        result=validate(json.loads(raw),query,context,aliases,previous_handles)
        return dict(status='ok',**result,raw_response=raw,diagnostics=dict(input_chars_with_schema=chars,request_sha256=hashlib.sha256(query.encode()).hexdigest(),max_output_tokens=MAX_OUTPUT_TOKENS,finish_reason=reply.get('finish_reason'),usage=reply.get('usage')))
    except Exception as exc:
        return dict(status='error',reason=_clean(type(exc).__name__+': '+str(exc),private_values),raw_response=raw,
                    diagnostics=dict(input_chars_with_schema=chars,finish_reason=reply.get('finish_reason'),usage=reply.get('usage')))
