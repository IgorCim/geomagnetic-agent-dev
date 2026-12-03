"""Audit the failed language workflow and isolate current-request roles.

Four selection inferences only; no scientific handler, tool dispatch or new task.
Original strings, catalogue, schema and sampling remain unchanged.
"""
from pathlib import Path
import copy,hashlib,importlib.metadata,json,os,tempfile,time,zipfile
EXPECTED='79394b6f2a8da5831f20039012ab313b91f0a40f'
TARGETS=[('original','tool-05','SETUP-4-TOOL-14'),('natural','tool-05','TOOL-05')]


def digest(value):return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,default=str).encode()).hexdigest()

def brief(value,limit=800):
    text=json.dumps(value,ensure_ascii=False,default=str)
    return value if len(text)<=limit else {'full_value_saved':True,'chars':len(text),'sha256':digest(value)}


def load_source(run_dir,archive=None):
    root=Path(run_dir);on_disk=(root/'report.json').is_file()
    if not on_disk and (archive is None or not Path(archive).is_file()):raise FileNotFoundError('Нужны папка или ZIP существующего прогона; большой тест не перезапускай.')
    with (__import__('contextlib').nullcontext(None) if on_disk else zipfile.ZipFile(archive)) as bundle:
        def read(name):return json.loads(((root/name).read_bytes() if on_disk else bundle.read(name)).decode('utf-8-sig'))
        report=read('report.json')
        if report.get('source_snapshots',{}).get('candidate',{}).get('revision')!=EXPECTED:raise ValueError('This is evidence from another candidate')
        names=sorted(p.relative_to(root).as_posix() for p in (root/'model_calls').glob('*.json')) if on_disk else sorted(n for n in bundle.namelist() if n.startswith('model_calls/') and n.endswith('.json'))
        return report,[read(name) for name in names]


def selection_packet(packets,tag):
    full='/'.join(['candidate',*tag])
    for packet in packets:
        request=packet.get('request') or {};choice=request.get('tool_choice') or {}
        if packet.get('tag')==full and isinstance(choice,dict) and choice.get('function',{}).get('name')=='plan_request':return packet
    return None


def decision(response,parse):
    choices=response.get('choices') or []
    if not choices:return {'error':'no_model_choice'}
    calls,_=parse(choices[0].get('message') or {},debug=False)
    if len(calls)!=1 or calls[0]['name']!='plan_request':return {'error':'invalid_selection_call'}
    args=calls[0]['arguments']
    return brief(args,500)


def audit(report,packets,parse):
    rows=[];cases=[]
    for job in report.get('jobs',[]):
        if job.get('source')!='candidate':continue
        for phase in job.get('phases',[]):
            for turn in phase.get('turns',[]):
                tag=(job['wording'],phase['id'],turn['id']);packet=selection_packet(packets,tag)
                engines=[e.get('result') or {} for e in turn.get('engine_results',[])]
                events=[c for r in engines for c in r.get('tool_calls') or []]
                row={'tag':'/'.join(tag),'current_request':turn['prompt'],
                     'selected':decision(packet.get('response') or {},parse) if packet else None,
                     'actual_calls':[{'tool':e.get('tool'),'ok':e.get('ok'),'error':e.get('error'),'arguments':brief(e.get('arguments')),'plot':e.get('plot')} for e in events],
                     'engine_results':[{'ok':r.get('ok'),'error':r.get('error'),'stop_reason':r.get('stop_reason')} for r in engines],
                     'charts_in_turn':len((turn.get('artifacts') or {}).get('charts',[])),
                     'final_check':turn.get('check'),
                     'answer_excerpt':turn.get('answer','')[:240] if not engines else None}
                rows.append(row)
                if tag in TARGETS and packet:cases.append({'tag':row['tag'],'current_request':turn['prompt'],'source_packet':packet})
    return rows,cases


def display_audit(row):
    shown=copy.deepcopy(row);events=shown['actual_calls']
    shown['actual_call_count']=len(events)
    if len(events)>6:
        shown['actual_calls']=events[:3]+events[-3:];shown['omitted_calls']=len(events)-6
    for event in shown['actual_calls']:event['arguments']=brief(event.get('arguments'),350)
    return shown


def variants(case):
    original=copy.deepcopy(case['source_packet']['request']);messages=original['messages'];current=case['current_request']
    if not messages or messages[-1].get('role')!='user':raise ValueError('Final user message required')
    text=messages[-1].get('content')
    if not isinstance(text,str) or not text.endswith(current):raise ValueError('Current request does not match the saved message suffix')
    prefix=text[:-len(current)]
    if not prefix:raise ValueError('There is no combined prior context to separate')
    separated=copy.deepcopy(original)
    separated['messages']=copy.deepcopy(messages[:-1])+[{'role':'assistant','content':prefix},{'role':'user','content':current}]
    assert prefix+current==text  # no new instructions, substitutions or omitted words
    return [('combined',original),('separated',separated)]


def replay(backend,parse,cases,output):
    rows=[];cache=getattr(backend,'cache',None);setter=getattr(backend,'set_cache',None)
    if cache is not None and not callable(setter):raise ValueError('Cannot isolate external model cache')
    for case in cases:
        try:jobs=variants(case)
        except ValueError as exc:
            rows.append({'tag':case['tag'],'status':'SKIPPED','reason':str(exc)});continue
        for mode,kwargs in jobs:
            packet={'tag':case['tag'],'mode':mode,'request':kwargs,'status':'STARTED'}
            path=output/('%02d.json'%(len(rows)+1));path.write_text(json.dumps(packet,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
            started=time.monotonic()
            try:
                if cache is not None:setter(None)
                backend.reset();packet['response']=backend.create_chat_completion(**kwargs)
                packet['status']='RETURNED';selected=decision(packet['response'],parse)
            except Exception as exc:
                packet.update(status='ERROR',error=type(exc).__name__+': '+str(exc));selected={'error':packet['error']}
            finally:
                try:backend.reset()
                finally:
                    if cache is not None:setter(cache)
                    packet['elapsed_seconds']=round(time.monotonic()-started,3)
                    packet['cache_restored']=getattr(backend,'cache',None) is cache
                    path.write_text(json.dumps(packet,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
            row={'tag':case['tag'],'mode':mode,'selected':selected,'elapsed_seconds':packet['elapsed_seconds']}
            rows.append(row);print('ПОНИМАНИЕ',json.dumps(brief(row),ensure_ascii=False),flush=True)
    return rows


def run(brain,run_dir,archive=None):
    import agent_core as ac
    import llama_cpp
    report,packets=load_source(run_dir,archive)
    if not isinstance(brain,ac.LlamaBrain) or not isinstance(brain._llm,llama_cpp.Llama):raise TypeError('Нужен существующий brain с настоящими весами.')
    actual_version=importlib.metadata.version('llama-cpp-python')
    if actual_version!=report.get('versions',{}).get('llama-cpp-python'):raise ValueError('Runtime version differs from the saved evidence')
    import subprocess
    repository=Path(ac.__file__).resolve().parent
    if subprocess.check_output(['git','-C',str(repository),'remote','get-url','origin'],text=True).strip()!='https://github.com/IgorCim/geomagnetic-agent-dev.git':raise ValueError('Only dev checkout is permitted')
    audit_rows,cases=audit(report,packets,ac.parse_tool_calls)
    parent=repository/'verification';parent.mkdir(exist_ok=True)
    output=Path(tempfile.mkdtemp(prefix='request_boundary_',dir=parent))
    result={'protocol':'request-boundary-v1','candidate':EXPECTED,'source_report_sha256':digest(report),'audit':audit_rows,'scope':'Language selection and role boundary only; no handlers; original strings preserved','task_acceptance':'NOT_EVALUATED','status':'RUNNING','rows':[],
        'expected_selection_calls':4,
        'missing_selection_inputs':['/'.join(t) for t in TARGETS if not any(c['tag']=='/'.join(t) for c in cases)],
        'current_backend':{'version':actual_version,'chat_format':getattr(brain._llm,'chat_format',None),
            'chat_template_sha256':hashlib.sha256(str((getattr(brain._llm,'metadata',{}) or {}).get('tokenizer.chat_template','')).encode()).hexdigest()}}
    def save():(output/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
    save();(output/'source_cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Читаю существующий прогон. Затем до 4 коротких выборов действий; инструменты не исполняются.',flush=True)
    for row in audit_rows:print('РАЗБОР',json.dumps(display_audit(row),ensure_ascii=False),flush=True)
    original=(brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx)
    try:
        result['rows']=replay(brain._llm,ac.parse_tool_calls,cases,output)
        result['status']=('INCOMPLETE_INPUTS' if result['missing_selection_inputs'] else
            'RECORDED_WITH_SELECTION_ERRORS' if any(r.get('selected',{}).get('error') or r.get('status')=='SKIPPED' for r in result['rows']) else 'RECORDED')
    except BaseException:result['status']='INTERRUPTED';raise
    finally:
        result['model_parameters_unchanged']=(brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx)==original
        save();destination=next((p for p in (Path('/kaggle/working'),Path('/content')) if p.is_dir()),repository/'verification')
        fd,name=tempfile.mkstemp(prefix='request_boundary_evidence_',suffix='.zip',dir=destination);os.close(fd)
        with zipfile.ZipFile(name,'w',zipfile.ZIP_DEFLATED) as bundle:
            for p in output.glob('*'):
                if p.is_file():bundle.write(p,p.name)
        print('Полные следы:',name,flush=True)
    print('Пришли только краткий вывод. Этот опыт не является PASS конечной задачи.',flush=True)
    return {'run_dir':str(output),'archive':name,'report':result}
