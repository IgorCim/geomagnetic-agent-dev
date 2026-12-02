"""Causal selection-only replay from saved inference arguments; never runs tools."""
from __future__ import annotations
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
import zipfile

TARGETS={'TOOL-03':('tool-03',{'fetch_many'}),
         'TOOL-18':('tool-18',{'group_stations_by_mlt'}),
         'CONTEXT-19':('context-19',{'get_statistics','plot_components'})}


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def load_cases(root):
    root=Path(root)
    found={}
    for path in sorted((root/'model_calls').glob('*.json')):
        row=json.loads(path.read_text(encoding='utf-8'))
        tag=row.get('tag','');kw=row.get('request',{})
        if 'response_format' not in kw:continue
        for case,(phase,expected) in TARGETS.items():
            for wording in ('original','natural'):
                if tag=='candidate/'+wording+'/'+phase+'/'+case:
                    key=(case,wording)
                    if key in found:raise ValueError('Ambiguous saved selection: '+tag)
                    found[key]=dict(case=case,wording=wording,tag=tag,expected=sorted(expected),
                        source_file=path.relative_to(root).as_posix(),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        recorded_response=row.get('response'),arguments=kw)
    expected={(c,w) for c in TARGETS for w in ('original','natural')}
    if set(found)!=expected:raise ValueError('Missing saved model inputs: '+repr(sorted(expected-set(found))))
    return [found[(c,w)] for c in TARGETS for w in ('original','natural')]


def alternative(arguments):
    value=copy.deepcopy(arguments)
    if value.get('tools') or 'tool_choice' in value:raise ValueError('Expected the saved JSON selection request')
    schema=value.pop('response_format')['schema']
    if set(schema.get('properties',{}))!={'tools','answer'}:raise ValueError('Wrong saved routing schema')
    description=value['messages'][0]['content'].split('\n',1)[0]
    value['tools']=[{'type':'function','function':{'name':'plan_request','description':description,'parameters':schema}}]
    value['tool_choice']={'type':'function','function':{'name':'plan_request'}}
    return value


def decode(response,mode,parser):
    choice=response['choices'][0]
    if choice.get('finish_reason')=='length':raise ValueError('truncated selection')
    message=choice['message']
    if mode=='json':value=json.loads(message.get('content') or '')
    else:
        calls,_=parser(message,debug=False)
        if len(calls)!=1 or calls[0].get('name')!='plan_request':raise ValueError('forced function was not returned')
        value=calls[0]['arguments']
    if (not isinstance(value,dict) or set(value)!={'tools','answer'}
            or not isinstance(value['tools'],list) or any(not isinstance(n,str) for n in value['tools'])
            or value['answer'] not in ('facts','explanation','plan')):
        raise ValueError('invalid selection arguments')
    return value


def invoke(backend,arguments):
    cache=getattr(backend,'cache',None);setter=getattr(backend,'set_cache',None)
    if not callable(getattr(backend,'reset',None)):raise RuntimeError('backend.reset required')
    if cache is not None and not callable(setter):raise RuntimeError('cache cannot be isolated')
    try:
        if cache is not None:setter(None)
        backend.reset()
        return backend.create_chat_completion(**copy.deepcopy(arguments))
    finally:
        try:backend.reset()
        finally:
            if cache is not None:setter(cache)


def inspect_exports(root):
    root=Path(root).resolve();report=json.loads((root/'report.json').read_text(encoding='utf-8'));rows=[]
    for job in report.get('jobs',[]):
        for phase in job.get('phases',[]):
            for turn in phase.get('turns',[]):
                if turn.get('id')!='TOOL-05':continue
                for event in turn.get('engine_results',[]):
                    for call in event.get('result',{}).get('tool_calls',[]):
                        payload=call.get('export_result') or {}
                        if not call.get('ok') or not payload.get('path'):continue
                        path=Path(payload['path']).resolve()
                        if not path.is_relative_to(root):raise ValueError('Saved export escapes run directory')
                        with zipfile.ZipFile(path) as archive:
                            manifest=json.loads(archive.read('export_manifest.json'))
                            rows.append(dict(source=job['source'],wording=job['wording'],file=str(path),
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                sort_by=manifest.get('sort_by'),members=archive.namelist()))
    return rows


def run(brain, run_dir, output_parent=None):
    import agent_core as ac
    root=Path(run_dir).resolve();cases=load_cases(root)
    backend=getattr(brain._llm,'backend',brain._llm)
    originals=(brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx,getattr(backend,'cache',None))
    output=Path(tempfile.mkdtemp(prefix='selection_transport_',dir=Path(output_parent or root.parent)))
    secret=os.environ.get('SUPERMAG_LOGON','')
    def save(path,data):
        text=json.dumps(data,ensure_ascii=False,indent=2,default=str)
        if secret:text=text.replace(secret,'[redacted]')
        path.write_text(text+'\n',encoding='utf-8')
    report=dict(status='RUNNING',scope='Selection only; no scientific handlers, downloads or pipeline acceptance',
        original_run=str(root),source_probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=[],executed_scientific_tools=0,release='NOT_ACCEPTED')
    try:report['llama_cpp_version']=importlib.metadata.version('llama-cpp-python')
    except importlib.metadata.PackageNotFoundError:report['llama_cpp_version']=None
    save(output/'report.json',report)
    print('Проверяю 6 сохранённых запросов × 2 способа передачи выбора. Инструменты не исполняются.',flush=True)
    print('Результаты сохраняются:',output,flush=True)
    try:
        for case in cases:
            row={k:v for k,v in case.items() if k!='arguments'};row['runs']=[]
            report['cases'].append(row)
            save(output/(case['case']+'_'+case['wording']+'_saved.json'),case)
            for mode in ('json','function'):
                args=copy.deepcopy(case['arguments']) if mode=='json' else alternative(case['arguments'])
                assert args['messages']==case['arguments']['messages']
                print(case['case'],case['wording'],mode,'— выбор…',flush=True)
                trial=dict(mode=mode,arguments=args,messages_sha256=digest(args['messages']))
                row['runs'].append(trial)
                try:
                    raw=invoke(backend,args);trial['response']=raw
                    selected=decode(raw,mode,ac.parse_tool_calls)
                    allowed=set(case['arguments']['response_format']['schema']['properties']['tools']['items']['enum'])
                    if len(selected['tools'])>8 or set(selected['tools'])-allowed:raise ValueError('unregistered capability selection')
                    trial['selection']=selected
                    trial['missing_capabilities']=sorted(set(case['expected'])-set(selected['tools']))
                    trial['status']='RECORDED'
                    print('  Выбрано:',selected,'; не выбрано:',trial['missing_capabilities'],flush=True)
                except Exception as exc:
                    trial.update(status='ERROR',error=type(exc).__name__+': '+str(exc))
                    print('  Ошибка протокола:',type(exc).__name__,flush=True)
                finally:save(output/'report.json',report)
        try:
            report['existing_exports']=inspect_exports(root)
            for item in report['existing_exports']:
                print('Сохранённый ZIP:',item['source'],item['wording'],'sort_by=',item['sort_by'],flush=True)
        except Exception as exc:report['export_inspection_error']=type(exc).__name__+': '+str(exc)
        report['status']='RECORDED_FOR_CAUSAL_REVIEW'
    finally:
        report['inference_calls']=sum(len(row['runs']) for row in report['cases'])
        report['source_files_changed']=[c['source_file'] for c in cases
            if not (root/c['source_file']).is_file() or hashlib.sha256((root/c['source_file']).read_bytes()).hexdigest()!=c['source_sha256']]
        if report['source_files_changed']:report['status']='SOURCE_CHANGED'
        report['model_parameters_unchanged']=(brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx,getattr(backend,'cache',None))==originals
        save(output/'report.json',report)
        archive=output.with_suffix('.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as bundle:
            for path in sorted(output.glob('*.json')):bundle.write(path,path.name)
        print('ZIP диагностики:',archive,flush=True)
    return {'run_dir':str(output),'archive':str(archive),'report':report}
