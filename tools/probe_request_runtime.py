"""Review generic runtime correction on original and previously fixed new inputs."""
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import copy
import hashlib
import json
import os
import re
import runpy
import sys
import tempfile
import zipfile


def cases(root, scope_probe, holdout):
    result = scope_probe.cases(root)
    for original in holdout['cases']:
        case = copy.deepcopy(original)
        case.update(action='execute', context='', previous_handles=[])
        if case.get('ready'):
            handle = 'raw:' + case['stations'][0] + ':' + case['dates'][0]
            case['context'] = 'Diagnostic metadata fixture only: current session has ' + handle + '; X/Y/Z available. No new calculations have been made.'
            case['previous_handles'] = [handle]
        result.append(case)
    return result


def inputs_for(case, flow_probe):
    if not case.get('ready'):
        return flow_probe.inputs_for(case)
    return [dict(handle=case['previous_handles'][0], rows=1440, columns=['timestamp','X','Y','Z'],
                 start=case['dates'][0]+'T00:00:00+00:00', end=case['dates'][0]+'T23:59:00+00:00')]


def check_operations(case, intent_check, operations, selector, flow_probe):
    if 'required' not in case:
        return flow_probe.assess(case, intent_check, operations, selector)
    errors = []
    if intent_check['status'] != 'PASS':
        errors.append('intent check failed')
    if operations.get('status') != 'ok':
        errors.append('operation plan unavailable')
    selected = set(operations.get('required_operations', []))
    if set(case['required']) - selected:
        errors.append('required operation missing')
    if selected - set(case['allowed']) or operations.get('required_metrics'):
        errors.append('unrequested mandatory operation')
    if case['download'] == 'forbidden' and set(operations.get('offered_tools', [])) & selector.NETWORK_TOOLS:
        errors.append('download ban lost')
    return dict(status='FAIL' if errors else 'PASS', errors=errors,
                scope='Operation selection only; no real observations, arguments, files or scientific conclusions.')


def run(brain, runtime, scope, selector, policy, scope_probe, flow_probe, holdout, output_parent=None):
    import agent_core as ac
    if not isinstance(brain, ac.LlamaBrain) or isinstance(brain, ac.ScriptedBrain):
        raise TypeError('Нужен существующий настоящий brain.')
    root = Path(ac.__file__).resolve().parent
    helper = runpy.run_path(str(root/'tools/run_chat_acceptance.py'))
    helper['_verify_frozen_source'](root)
    old = (brain._llm, brain._temperature, brain._max_tokens, brain._n_ctx, getattr(brain._llm,'cache',None))
    aliases = dict(re.findall(r'([A-Z]{3})=([^,]+)', ac.STATION_HINT))
    parent = Path(output_parent or root/'verification')
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='request_runtime_', dir=parent))
    redact = helper['Redactor']([os.environ.get('SUPERMAG_LOGON','')])
    native = [scope_probe.native_check(root, value) for value in (scope.SCHEMA, selector.schema({'download':'allowed'}), selector.schema({'download':'forbidden'}))]
    report = dict(protocol='request-runtime-v1', status='RUNNING', native_grammar=native,
        started_utc=datetime.now(timezone.utc).isoformat(), installed_revision=ac.code_revision(),
        scope='Unchanged raw-model criteria and separate guarded-plan criteria. No execution or scientific validation.',
        prompt_sha256=dict(main=hashlib.sha256(ac.SYSTEM_PROMPT.encode()).hexdigest(), scope=hashlib.sha256(scope.SYSTEM.encode()).hexdigest(), operations=hashlib.sha256(selector.SYSTEM.encode()).hexdigest()),
        metadata_fixtures='Existing-input metadata only; no synthesized measurements.', cases=[])
    def save():
        (directory/'report.json').write_text(redact(json.dumps(report, ensure_ascii=False, indent=2, default=str))+'\n',encoding='utf-8')
    save()
    with (directory/'console.log').open('w',encoding='utf-8') as logfile:
        tee = helper['Tee'](sys.stdout,logfile,redact)
        try:
            with redirect_stdout(tee),redirect_stderr(tee):
                print('Семь исходных + четыре заранее закреплённых новых запроса. Промпты и описания прежние.',flush=True)
                if not all(n.get('accepted') and n.get('returncode')==0 for n in native):
                    report['status']='NATIVE_FAILED'
                    raise RuntimeError('native grammar rejected')
                for index,case in enumerate(cases(root,scope_probe,holdout)):
                    traces=[]
                    row=dict(id=case['id'],group='original' if index<7 else 'new',prompt=case['prompt'],context=case['context'],available_inputs=inputs_for(case,flow_probe),status='STARTED')
                    report['cases'].append(row)
                    save()
                    print('\nSTART',case['id'],'\n'+case['prompt'],flush=True)
                    def observe(backend):
                        recorder=scope_probe.Recorder(backend)
                        traces.append(recorder)
                        return recorder
                    def progress(value):
                        row.update(value)
                        save()
                    try:
                        plan=runtime.plan_request(brain,case['prompt'],case['context'],aliases,case['previous_handles'],inputs_for(case,flow_probe),
                            source_access={'supermag_logon_configured':bool(os.environ.get('SUPERMAG_LOGON','').strip())},
                            components=(scope,selector,policy),observer=observe,on_progress=progress)
                        row.update(plan)
                        row['model_check']=scope_probe.assess(case,plan['model_intent'])
                        row['effective_check']=scope_probe.assess(case,plan['effective_intent'] or {})
                        row['original_criteria_check']=check_operations(case,row['model_check'],plan['operations'],selector,flow_probe)
                        row['guarded_plan_check']=check_operations(case,row['effective_check'],plan['operations'],selector,flow_probe)
                        row['status']=row['original_criteria_check']['status']
                    finally:
                        row['backend_calls']=copy.deepcopy(traces[-1].calls) if traces else []
                        row['inference_audit']=copy.deepcopy(traces[-1].backend.audit) if traces else []
                        save()
                    print('RAW MODEL INTENT:',redact(json.dumps(row['model_intent'],ensure_ascii=False)),flush=True)
                    print('USER PERMISSION:',json.dumps(row['permission'],ensure_ascii=False),flush=True)
                    print('OPERATIONS:',redact(json.dumps(row['operations'],ensure_ascii=False)),flush=True)
                    print('MODEL CHECK:',json.dumps(row['model_check'],ensure_ascii=False),flush=True)
                    print('ORIGINAL CRITERIA:',json.dumps(row['original_criteria_check'],ensure_ascii=False),flush=True)
                    print('GUARDED PLAN:',json.dumps(row['guarded_plan_check'],ensure_ascii=False),flush=True)
                summary={}
                for group in ('original','new'):
                    rows=[r for r in report['cases'] if r['group']==group]
                    summary[group]=dict(total=len(rows),model_intent_passed=sum(r['model_check']['status']=='PASS' for r in rows),
                        original_criteria_passed=sum(r['original_criteria_check']['status']=='PASS' for r in rows),
                        guarded_plan_passed=sum(r['guarded_plan_check']['status']=='PASS' for r in rows))
                report['summary']=summary
                report['status']='PASS' if all(r['status']=='PASS' and r['guarded_plan_check']['status']=='PASS' for r in report['cases']) else 'FAIL'
                print('SUMMARY:',json.dumps(summary,ensure_ascii=False),flush=True)
                print('Статусы сырой модели не исправляются кодом и не скрываются. Выполнение научных инструментов ещё не проверялось.',flush=True)
        finally:
            tee.finish()
            if report['status']=='RUNNING':report['status']='INTERRUPTED'
            report['model_parameters_unchanged']=(brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx)==old[:4]
            report['cache_policy_restored']=getattr(brain._llm,'cache',None) is old[4]
            try:
                helper['_verify_frozen_source'](root)
                report['installed_source_unchanged']=True
            except Exception as exc:
                report.update(status='SOURCE_CHANGED',installed_source_unchanged=False,source_check_error=repr(exc))
            save()
            archive=directory.with_suffix('.zip')
            with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as bundle:
                for path in directory.iterdir():bundle.write(path,path.name)
            print('ZIP проверки:',archive,flush=True)
    return dict(run_dir=str(directory),archive=str(archive),report=report)
