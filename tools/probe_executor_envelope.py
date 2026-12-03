"""Six isolated executor-format probes. Does not execute a scientific handler.

Messages, capability schemas and sampling settings are frozen to printed real
requests. Only the tool-call wire constraint changes. Not task acceptance.
"""
from pathlib import Path
import copy,hashlib,importlib.metadata,json,os,subprocess,tempfile,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
FIXTURE_SHA='a026a803b2536e796f27a7d217932894a93958e4e2f6d0f19fd83aea15f69b42'


def corpus():
    blob=(ROOT/'tests/fixtures/executor_envelope_v1.json').read_bytes()
    if hashlib.sha256(blob.replace(b'\r\n',b'\n')).hexdigest()!=FIXTURE_SHA:
        raise ValueError('Frozen executor packets changed')
    return json.loads(blob)


def variants(case):
    """Change wire representation only; never repair or supply business values."""
    original=copy.deepcopy(case['request'])
    name=original['tool_choice']['function']['name']
    spec=next(t['function'] for t in original['tools'] if t['function']['name']==name)
    automatic=copy.deepcopy(original);automatic.pop('tool_choice')
    envelope=copy.deepcopy(automatic)
    envelope['response_format']={'type':'json_object','schema':{
        'type':'object','additionalProperties':False,
        'properties':{'name':{'const':name},'arguments':copy.deepcopy(spec['parameters'])},
        'required':['name','arguments']}}
    return [('named',original),('auto',automatic),('envelope',envelope)]


def inspect_response(response,case,parse):
    choice=(response.get('choices') or [{}])[0]
    calls,_=parse(choice.get('message') or {},debug=False)
    expected=case['request']['tool_choice']['function']['name']
    result={'finish_reason':choice.get('finish_reason'),'calls':len(calls)}
    result['well_formed_call']=len(calls)==1 and calls[0]['name']==expected and not any(k.startswith('_') for k in calls[0]['arguments'])
    if calls:
        call=calls[0];args=call['arguments'];result['tool']=call['name']
        if '_raw' in args:
            result['argument_error']='invalid_json';result['raw_argument_chars']=len(args['_raw'])
        else:result['arguments']=args
        result['requested_project_matches']=args.get('name')==case['expected_project']
        if case['id']=='export_project':
            from project_store import _archive_filename
            result['requested_archive_matches_raw']=args.get('archive_name')=='qa_report.zip'
            result['requested_archive_matches']=_archive_filename(args.get('archive_name'),'qa_tools_round2.zip')=='qa_report.zip'
    else:result['argument_error']='no_tool_call'
    # These are observed syntactic/argument properties, not successful operations.
    return result


def console_observation(row):
    """Detailed inputs stay in artifacts; the notebook receives a small summary."""
    shown=copy.deepcopy(row)
    if 'arguments' in shown:
        text=json.dumps(shown['arguments'],ensure_ascii=False,sort_keys=True)
        if len(text)>500:
            shown.pop('arguments')
            shown['arguments_saved']={'chars':len(text),'sha256':hashlib.sha256(text.encode()).hexdigest()}
    if len(shown.get('inference_error',''))>250:shown['inference_error']=shown['inference_error'][:250]+'…'
    return json.dumps(shown,ensure_ascii=False)


def run_backend(backend,parse,output,fixture):
    """Audited inference boundary; backend may be a labelled fixture in local tests."""
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    rows=[];report={'protocol':fixture['protocol'],'status':'RUNNING','rows':rows,
        'scope':'Executor wire comparison only; handlers, downloads, project creation, plot/export execution are not run.',
        'live_task_acceptance':'NOT_EVALUATED','fixture_sha256':FIXTURE_SHA,
        'rendered_template_sha256':(fixture.get('backend_metadata') or {}).get('template_sha256')}
    def save():
        (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
    save();cache=getattr(backend,'cache',None);setter=getattr(backend,'set_cache',None)
    if cache is not None and not callable(setter):raise ValueError('External cache cannot be isolated')
    try:
        for case in fixture['cases']:
            for mode,kwargs in variants(case):
                index=len(rows)+1;tag=case['id']+'/'+mode
                print(str(index)+'/6 '+tag+' — вызов модели…',flush=True)
                path=output/('%02d_%s.json'%(index,mode))
                packet={'case':case['id'],'mode':mode,'request':kwargs,'status':'STARTED'}
                path.write_text(json.dumps(packet,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
                started=time.monotonic()
                try:
                    if cache is not None:setter(None)
                    backend.reset()
                    packet['response']=backend.create_chat_completion(**kwargs)
                    observation=inspect_response(packet['response'],case,parse)
                    packet['status']='RETURNED'
                except Exception as exc:
                    packet.update(status='ERROR',error=type(exc).__name__+': '+str(exc))
                    observation={'inference_error':packet['error']}
                finally:
                    try:backend.reset()
                    finally:
                        if cache is not None:setter(cache)
                        packet['elapsed_seconds']=round(time.monotonic()-started,3)
                        packet['cache_restored']=getattr(backend,'cache',None) is cache
                        path.write_text(json.dumps(packet,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
                row={'case':case['id'],'mode':mode,**observation,'elapsed_seconds':packet['elapsed_seconds']}
                rows.append(row);save()
                print(console_observation(row),flush=True)
        report['status']='RECORDED' if not any(r.get('inference_error') for r in rows) else 'INFERENCE_ERROR'
    except BaseException:
        report['status']='INTERRUPTED';raise
    finally:
        report['external_cache_unchanged']=getattr(backend,'cache',None) is cache
        save()
        archive=output.with_suffix('.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as bundle:
            for path in output.glob('*'):
                if path.is_file():bundle.write(path,path.name)
        print('Полные входы и ответы сохранены:',archive,flush=True)
    return {'run_dir':str(output),'archive':str(archive),'report':report}


def run(brain):
    import agent_core as ac
    import llama_cpp
    if not isinstance(brain,ac.LlamaBrain) or not isinstance(brain._llm,llama_cpp.Llama):
        raise TypeError('Нужен существующий brain с настоящими загруженными весами.')
    repository=Path(ac.__file__).resolve().parent
    remote=subprocess.check_output(['git','-C',str(repository),'remote','get-url','origin'],text=True).strip()
    if remote!='https://github.com/IgorCim/geomagnetic-agent-dev.git':raise ValueError('Only dev checkout is permitted')
    fixture=corpus();template=(getattr(brain._llm,'metadata',{}) or {}).get('tokenizer.chat_template','')
    expected=fixture['backend_metadata']['template_sha256']
    if hashlib.sha256(template.encode()).hexdigest()!=expected:raise ValueError('The active model chat template differs from the saved trace')
    if importlib.metadata.version('llama-cpp-python')!=fixture['backend_metadata']['llama_cpp_python']:
        raise ValueError('llama-cpp-python differs from the saved trace')
    parent=repository/'verification';parent.mkdir(exist_ok=True)
    output=Path(tempfile.mkdtemp(prefix='executor_wire_',dir=parent))/'run'
    original=(brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx)
    print('6 обращений: два сохранённых входа × три формата. Инструменты не исполняются.',flush=True)
    result=run_backend(brain._llm,ac.parse_tool_calls,output,fixture)
    assert (brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx)==original
    destination=next((p for p in (Path('/kaggle/working'),Path('/content')) if p.is_dir()),parent)
    import shutil
    fd,name=tempfile.mkstemp(prefix='executor_wire_evidence_',suffix='.zip',dir=destination);os.close(fd)
    shutil.copyfile(result['archive'],name)
    assert hashlib.sha256(Path(name).read_bytes()).digest()==hashlib.sha256(Path(result['archive']).read_bytes()).digest()
    print('ZIP для сохранения:',name,flush=True)
    print('Пришли только краткий вывод. Общий PASS агенту этим опытом не выдаётся.',flush=True)
    return result
