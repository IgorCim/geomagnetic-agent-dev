"""New isolated selection experiment when historical model_calls are unavailable.

Uses unchanged published exact/natural questions and the frozen old catalogue.
Does not reconstruct old inference inputs or execute scientific tools.
"""
from __future__ import annotations
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import tempfile
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
CORE=runpy.run_path(str(Path(__file__).with_name('probe_native_selection_transport.py')))
PINS={'tests/fixtures/testing_md_triplets_v2.json':'85e7b04b074a225b44d09d3fa9bd0dc2544c3bc9b491b109e37664413bf270da',
      'tests/fixtures/native_selection_schema_5d662d2.json':'70ed0b54cdd79f801c235d7e6f1e9cfbc83cc35f50a00cfcd53655a456eef917'}


def inputs(root=ROOT):
    root=Path(root);loaded={}
    for name,sha in PINS.items():
        data=(root/name).read_bytes().replace(b'\r\n',b'\n')
        if hashlib.sha256(data).hexdigest()!=sha:raise ValueError('Frozen input changed: '+name)
        loaded[name]=json.loads(data)
    corpus=loaded['tests/fixtures/testing_md_triplets_v2.json']
    spec=loaded['tests/fixtures/native_selection_schema_5d662d2.json']['function']
    pairs={row['id']:row for row in corpus['pairs']}
    cases=[]
    for name,(_,reference) in CORE['TARGETS'].items():
        pair=pairs[name]
        for wording in ('original','natural'):
            query=pair[wording]
            args={'messages':[{'role':'system','content':spec['description']},{'role':'user','content':query}],
                  'response_format':{'type':'json_object','schema':copy.deepcopy(spec['parameters'])},
                  'temperature':0.0,'max_tokens':256}
            cases.append({'id':name,'wording':wording,'prompt':query,'reference_tools':sorted(reference),
                'historical_reference':pair['historical'], 'arguments':args,
                'input_origin':'NEW_ISOLATED_CURRENT_REQUEST; NOT RECOVERED HISTORICAL MODEL_CALL'})
    return cases


def run(brain, output_parent=None):
    import agent_core as ac
    cases=inputs()  # A changed question/catalogue stops before inference.
    backend=getattr(brain._llm,'backend',brain._llm)
    originals=(brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx,getattr(backend,'cache',None))
    parent=Path(output_parent or Path(ac.__file__).resolve().parent/'verification');parent.mkdir(exist_ok=True,parents=True)
    directory=Path(tempfile.mkdtemp(prefix='fresh_selection_',dir=parent));secret=os.environ.get('SUPERMAG_LOGON','')
    watched={str(path):hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [Path(__file__),Path(__file__).with_name('probe_native_selection_transport.py')]+[ROOT/name for name in PINS]}
    report={'status':'RUNNING','input_origin':'NEW_EXPERIMENT_NOT_HISTORICAL_REPLAY',
        'scope':'Isolated current requests only, no session history or scientific execution. Not an end-to-end acceptance.',
        'unchanged_frozen_inputs':dict(PINS),'source_sha256':watched,
        'catalogue_source':'5d662d2837bdab6d41aadb1af20be2675d05abad',
        'cases':[],'scientific_tools_executed':0,'release':'NOT_ACCEPTED','science':'NOT_EVALUATED',
        'model_settings':{'temperature':brain._temperature,'max_tokens':brain._max_tokens,'n_ctx':brain._n_ctx}}
    try:report['llama_cpp_version']=importlib.metadata.version('llama-cpp-python')
    except importlib.metadata.PackageNotFoundError:report['llama_cpp_version']=None
    def save():
        text=json.dumps(report,ensure_ascii=False,indent=2,default=str)
        if secret:text=text.replace(secret,'[redacted]')
        (directory/'report.json').write_text(text+'\n',encoding='utf-8')
    print('НОВЫЙ ИЗОЛИРОВАННЫЙ ЭКСПЕРИМЕНТ: 3 прежних запроса × 2 формулировки × 2 формата = 12 обращений.',flush=True)
    print('Старые входы не восстановлены. История не передаётся. Инструменты не исполняются.',flush=True)
    print('Результаты сохраняются:',directory,flush=True)
    save()
    try:
        for case in cases:
            row={k:v for k,v in case.items() if k!='arguments'};row['runs']=[];report['cases'].append(row)
            print('\n'+case['id']+' '+case['wording']+' — '+case['prompt'],flush=True)
            for mode in ('json','function'):
                args=copy.deepcopy(case['arguments']) if mode=='json' else CORE['alternative'](case['arguments'])
                assert args['messages']==case['arguments']['messages']
                trial={'mode':mode,'arguments':args,'messages_sha256':CORE['digest'](args['messages']),'status':'STARTED'}
                row['runs'].append(trial);save()
                start=time.monotonic()
                print('Формат:',mode,'— выбор…',flush=True)
                try:
                    response=CORE['invoke'](backend,args);trial['response']=response
                    selected=CORE['decode'](response,mode,ac.parse_tool_calls)
                    allowed=set(case['arguments']['response_format']['schema']['properties']['tools']['items']['enum'])
                    if len(selected['tools'])>8 or set(selected['tools'])-allowed:raise ValueError('Unregistered capability selection')
                    trial.update(status='RECORDED',selection=selected,
                        reference_tools_not_selected=sorted(set(case['reference_tools'])-set(selected['tools'])))
                    print('Выбрано:',json.dumps(selected,ensure_ascii=False),flush=True)
                    print('Из контрольного набора не выбрано:',trial['reference_tools_not_selected'],flush=True)
                except Exception as exc:
                    trial.update(status='ERROR',error=type(exc).__name__+': '+str(exc))
                    print('Ошибка формата:',type(exc).__name__+': '+str(exc),flush=True)
                finally:
                    trial['elapsed_seconds']=round(time.monotonic()-start,3);save()
        report['status']='RECORDED_FOR_CAUSAL_REVIEW'
    except BaseException:
        report['status']='INTERRUPTED_OR_ABORTED';raise
    finally:
        report['model_parameters_unchanged']=(brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx,getattr(backend,'cache',None))==originals
        report['source_files_changed']=[name for name,sha in watched.items()
            if not Path(name).is_file() or hashlib.sha256(Path(name).read_bytes()).hexdigest()!=sha]
        if report['source_files_changed']:report['status']='SOURCE_CHANGED'
        report['inference_calls']=sum(len(row['runs']) for row in report['cases'])
        save();archive=directory.with_suffix('.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as bundle:
            bundle.write(directory/'report.json','report.json')
        print('\nZIP диагностики:',archive,flush=True)
        print('Общий PASS не выдаётся: это выбор инструментов без исполнения задачи.',flush=True)
    return {'run_dir':str(directory),'archive':str(archive),'report':report}
