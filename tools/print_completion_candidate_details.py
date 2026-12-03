# Read saved evidence only: no imports of agent_core, model calls, extraction, or writes.
from pathlib import Path
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import zipfile

qa_trace_verbose = bool(globals().get('qa_trace_verbose', False))

def qa_trace_digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,default=str).encode()).hexdigest()

def qa_trace_request_summary(request):
    tools = request.get('tools') or []
    return {
        'request_sha256':qa_trace_digest(request),
        'messages':[{'role':m.get('role'),'chars':len(str(m.get('content') or '')),'sha256':qa_trace_digest(m)} for m in request.get('messages',[])],
        'tools':[t.get('function',{}).get('name') for t in tools],
        'schemas_sha256':qa_trace_digest(tools),
        **{k:request[k] for k in ('tool_choice','temperature','max_tokens','response_format') if k in request and k!='response_format'},
    }

def qa_trace_response_summary(response):
    choices=response.get('choices') or []
    if not choices:return response  # unexpected response structures must stay visible
    result=[]
    for choice in choices:
        message=choice.get('message') or {}
        calls=message.get('tool_calls') or []
        if calls:calls=[c.get('function') or c for c in calls]
        elif message.get('function_call'):calls=[message['function_call']]
        row={'finish_reason':choice.get('finish_reason'),'content':message.get('content'),'calls':calls}
        if row['content'] in qa_trace_printed_drafts:row['content']='[same as the final draft printed above]'
        result.append(row)
    return {'choices':result,'usage':response.get('usage')}

qa_trace_printed_drafts=set()
qa_trace_expected = 'ca2e71153a3c1f95712e6f4c17ba1ddfc1d3449a'
qa_trace_previous = globals().get('qa_pair_result') or {}
qa_trace_dir = Path(globals().get('qa_evidence_dir') or qa_trace_previous.get('run_dir') or '/kaggle/working/geomagnetic_dev_clunkxia/verification/paired_language_dwzv70kl')
qa_trace_zip_path = Path(globals().get('qa_evidence_zip') or qa_trace_previous.get('archive') or '/kaggle/working/geomag_qa_evidence_wanqv9_o.zip')
qa_trace_on_disk = (qa_trace_dir / 'report.json').is_file()
assert qa_trace_on_disk or qa_trace_zip_path.is_file(), 'Не найдены папка или ZIP сохранённого прогона. Ячейки 1–5 и большой тест не перезапускай; укажи qa_evidence_dir или qa_evidence_zip.'
qa_trace_targets = {
    ('original','tool-05','SETUP-1-TOOL-02'),
    ('original','tool-05','SETUP-2-TOOL-03'),
    ('original','tool-05','SETUP-4-TOOL-14'),
    ('original','tool-05','TOOL-05'),
    ('natural','tool-18','TOOL-18'),
    ('natural','context-19','CONTEXT-19'),
}
with (nullcontext(None) if qa_trace_on_disk else zipfile.ZipFile(qa_trace_zip_path)) as qa_trace_zip:
    def qa_trace_read(name):
        blob = (qa_trace_dir/name).read_bytes() if qa_trace_on_disk else qa_trace_zip.read(name)
        return json.loads(blob.decode('utf-8-sig'))
    def qa_trace_show(value):
        print(json.dumps(value,ensure_ascii=False,indent=2,default=str),flush=True)
    qa_trace_report = qa_trace_read('report.json')
    assert qa_trace_report.get('source_snapshots',{}).get('candidate',{}).get('revision') == qa_trace_expected, 'Это прогон другого кандидата. Укажи нужную папку или ZIP; модель не вызывается.'
    print('ЧИТАЮ СОХРАНЁННЫЕ СЛЕДЫ. Новых обращений к модели: 0. Режим:', 'полный' if qa_trace_verbose else 'компактный',flush=True)
    qa_trace_show({'candidate':qa_trace_expected,'counts':qa_trace_report.get('counts')})
    # Metadata describes the active backend; it is not proof of the historical renderer.
    qa_trace_brain = globals().get('brain')
    qa_trace_llm = getattr(qa_trace_brain,'_llm',None)
    qa_trace_metadata = getattr(qa_trace_llm,'metadata',{}) or {}
    qa_trace_template = qa_trace_metadata.get('tokenizer.chat_template')
    qa_trace_handler = getattr(qa_trace_llm,'chat_handler',None)
    try:qa_trace_version = importlib.metadata.version('llama-cpp-python')
    except importlib.metadata.PackageNotFoundError:qa_trace_version = None
    qa_trace_show({'current_backend_metadata_only':{
        'llama_cpp_python':qa_trace_version,
        'backend_class':type(qa_trace_llm).__module__+'.'+type(qa_trace_llm).__qualname__,
        'chat_format':getattr(qa_trace_llm,'chat_format',None),
        'chat_handler_class':type(qa_trace_handler).__module__+'.'+type(qa_trace_handler).__qualname__,
        'chat_template':qa_trace_template if qa_trace_verbose else '[stored in the original evidence; enable qa_trace_verbose for full text]',
        'template_sha256':hashlib.sha256(qa_trace_template.encode()).hexdigest() if isinstance(qa_trace_template,str) else None}})
    for qa_trace_job in qa_trace_report.get('jobs',[]):
        if qa_trace_job.get('source') != 'candidate':continue
        for qa_trace_phase in qa_trace_job.get('phases',[]):
            for qa_trace_turn in qa_trace_phase.get('turns',[]):
                qa_trace_tag = (qa_trace_job.get('wording'),qa_trace_phase.get('id'),qa_trace_turn.get('id'))
                if qa_trace_tag not in qa_trace_targets:continue
                print('\n=== КОНЕЧНЫЙ РЕЗУЛЬТАТ:',*qa_trace_tag,'===',flush=True)
                qa_trace_show({k:qa_trace_turn.get(k) for k in ('prompt','answer','check','execution_status','missing_inputs')})
                for qa_trace_engine in qa_trace_turn.get('engine_results',[]):
                    qa_trace_result = qa_trace_engine.get('result') or {}
                    if qa_trace_verbose:
                        qa_trace_show({k:qa_trace_result.get(k) for k in ('ok','error','stop_reason','draft_text','plots','tool_calls','request_plan')})
                    else:
                        qa_trace_show({k:qa_trace_result.get(k) for k in ('ok','error','stop_reason','draft_text','plots')})
                    if isinstance(qa_trace_result.get('draft_text'),str):qa_trace_printed_drafts.add(qa_trace_result['draft_text'])
    qa_trace_names = sorted(p.relative_to(qa_trace_dir).as_posix() for p in (qa_trace_dir/'model_calls').glob('*.json')) if qa_trace_on_disk else sorted(n for n in qa_trace_zip.namelist() if n.startswith('model_calls/') and n.endswith('.json'))
    qa_trace_seen = set();qa_trace_found = set();qa_trace_count = 0;qa_trace_feedback_seen=set()
    for qa_trace_name in qa_trace_names:
        qa_trace_call = qa_trace_read(qa_trace_name)
        qa_trace_parts = qa_trace_call.get('tag','').split('/')
        if len(qa_trace_parts)!=4 or qa_trace_parts[0]!='candidate' or tuple(qa_trace_parts[1:]) not in qa_trace_targets:continue
        qa_trace_found.add(tuple(qa_trace_parts[1:]));qa_trace_count+=1
        qa_trace_request = qa_trace_call.get('request') or {}
        qa_trace_choice = qa_trace_request.get('tool_choice')
        qa_trace_function = (qa_trace_choice.get('function') or {}).get('name') if isinstance(qa_trace_choice,dict) else None
        qa_trace_stage = 'selection' if qa_trace_function=='plan_request' else 'executor'
        qa_trace_key = (qa_trace_call['tag'],qa_trace_stage)
        print('\n=== СОХРАНЁННЫЙ ВЫЗОВ:',qa_trace_call['tag'],qa_trace_name,'===',flush=True)
        # Include the named first operation; skipping every tool_choice would hide the regression.
        if qa_trace_key not in qa_trace_seen:
            qa_trace_show({'actual_request' if qa_trace_verbose else 'request_summary':qa_trace_request if qa_trace_verbose else qa_trace_request_summary(qa_trace_request)});qa_trace_seen.add(qa_trace_key)
        else:
            feedback=[m for m in qa_trace_request.get('messages',[]) if m.get('role')=='tool']
            if not qa_trace_verbose:
                fresh=[]
                for message in feedback:
                    key=(qa_trace_call['tag'],qa_trace_digest(message))
                    if key not in qa_trace_feedback_seen:fresh.append(message);qa_trace_feedback_seen.add(key)
                feedback=fresh
            qa_trace_show({'tool_choice':qa_trace_choice,'tool_feedback':feedback})
        qa_trace_response=qa_trace_call.get('response') or {}
        qa_trace_show({'status':qa_trace_call.get('status'),'actual_response':qa_trace_response if qa_trace_verbose else qa_trace_response_summary(qa_trace_response),'error':qa_trace_call.get('error')})
    qa_trace_show({'saved_calls_printed':qa_trace_count,'missing_tags':[list(t) for t in sorted(qa_trace_targets-qa_trace_found)],'new_model_calls':0})
print('\nКОНЕЦ. Пришли полный вывод этой ячейки. Исходники и сохранённые результаты не изменялись.',flush=True)
