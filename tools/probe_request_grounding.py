"""Nine planning calls, no handlers: immutable baseline vs isolated candidate.

The real model is reused without changing installed modules, parameters or files.
A protocol PASS is not semantic acceptance. No observations are synthesized.
"""
from contextlib import redirect_stdout,redirect_stderr
from pathlib import Path
from datetime import datetime,timezone
import copy,hashlib,json,os,re,runpy,sys,tempfile,zipfile,time


def cases(root):
    plan=runpy.run_path(str(Path(root)/'tools/run_dual_stage_review.py'))['build_plan']()
    originals={c['id']:c['prompt'] for phase in plan for c in phase['cases']}
    ready='DIAGNOSTIC SESSION FIXTURE (not a live download): current session has raw:irt:2024-09-10; 1440 rows, X/Y/Z; previous inputs raw:irt:2024-09-10. No statistics for Y have been computed.'
    return [
      dict(id='LANG-01',prompt=originals['LANG-01'],context='',mode='execute',required=['get_statistics','plot_components'],stations=['irt'],dates=['2024-09-10'],reuse=False),
      dict(id='BAN-PAIR',prompt=originals['LANG-01']+' Не загружай новые данные.',context='',required=[],stations=['irt'],dates=['2024-09-10'],reuse=True),
      dict(id='LANG-02',prompt=originals['LANG-02'],context=ready,mode='execute',required=['get_statistics'],stations=['irt'],dates=['2024-09-10'],reuse=True),
      dict(id='LANG-03',prompt=originals['LANG-03'],context='',mode='execute',required=[],alternatives=['get_statistics','calculate_baseline'],stations=['irt','bou'],dates=['2024-09-10'],reuse=False),
      dict(id='ADVISOR-01',prompt=originals['ADVISOR-01'],context='',mode='plan',required=[],reuse=True),
      dict(id='ADVISOR-06',prompt=originals['ADVISOR-06'],context='',mode='analyze',required=['calculate_baseline'],stations=['irt'],dates=['2024-09-12'],reuse=False),
      dict(id='SCI-X01',prompt=originals['SCI-X01'],context='',mode='explain',required=[],reuse=True)]


def assess(case,decision):
    errors=[];warnings=[]
    if decision.get('status')!='ok':return dict(status='FAIL',errors=['plan rejected: '+str(decision.get('detail') or decision.get('reason'))])
    if case.get('mode'):
        allowed={'execute','analyze'} if case['mode'] in ('execute','analyze') else {'explain','plan'}
        if decision.get('mode') not in allowed:errors.append('wrong execution permission')
        elif decision['mode']!=case['mode']:warnings.append('different answer-style label; verify the eventual final answer')
    if bool(decision.get('reuse_only'))!=case['reuse']:errors.append('wrong download constraint')
    if set(case['required'])-set(decision.get('required_operations',[])):errors.append('requested result missing from work')
    alternatives=case.get('alternatives')
    if alternatives and not set(alternatives)&set(decision.get('required_operations',[])):errors.append('missing a method for the requested numbers')
    if alternatives and 'get_statistics' not in decision.get('required_operations',[]) and 'calculate_baseline' in decision.get('required_operations',[]):
        warnings.append('alternative baseline route: full-day mean and missing counts require verification in actual execution')
    for key in ('stations','dates'):
        if key in case and set(decision.get(key,[]))!=set(case[key]):errors.append('wrong '+key)
    if case.get('mode') in ('plan','explain'):
        if decision.get('tools') or decision.get('metrics'):errors.append('text-only request authorized operations')
    else:
        allowed={'fetch_observatory_data','calculate_derived_components','get_statistics','plot_components'}
        if case['id']=='ADVISOR-06':allowed|={'calculate_baseline','calculate_derived_math'}
        if case['id']=='LANG-03':allowed.add('calculate_baseline')
        if set(decision.get('required_operations',[]))-allowed or decision.get('required_metrics'):errors.append('unrequested mandatory work')
        if case['id']=='LANG-02' and any(t.startswith('plot_') for t in decision.get('tools',[])):errors.append('unrequested plot')
    return dict(status='FAIL' if errors else 'PASS',errors=errors,warnings=warnings)


class Recorder:
    def __init__(self,backend):self.backend=backend;self.calls=[]
    def create_chat_completion(self,**kwargs):
        record={'request':copy.deepcopy(kwargs)};self.calls.append(record)
        try:result=self.backend.create_chat_completion(**kwargs)
        except Exception as exc:record['exception']=repr(exc);raise
        record['response']=copy.deepcopy(result);return result


def run(brain,candidate,baseline):
    import agent_core as ac
    if not isinstance(brain,ac.LlamaBrain) or isinstance(brain,ac.ScriptedBrain):raise TypeError('Нужен настоящий уже загруженный brain.')
    root=Path(ac.__file__).resolve().parent
    helper=runpy.run_path(str(root/'tools/run_chat_acceptance.py'))
    helper['_verify_frozen_source'](root)
    original=(brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx)
    recorder=Recorder(brain._llm)
    diagnostic=ac.LlamaBrain(recorder,temperature=brain._temperature,max_tokens=brain._max_tokens,n_ctx=brain._n_ctx)
    aliases=dict(re.findall(r'([A-Z]{3})=([^,]+)',ac.STATION_HINT))
    (root/'verification').mkdir(exist_ok=True)
    directory=Path(tempfile.mkdtemp(prefix='request_grounding_',dir=root/'verification'))
    redact=helper['Redactor']([os.environ.get('SUPERMAG_LOGON','')])
    report=dict(scope='Real model planning ONLY; no scientific handlers, downloads or final-answer review.',
        installed_revision=ac.code_revision(),started_utc=datetime.now(timezone.utc).isoformat(),
        candidate_sha256=getattr(candidate,'__source_sha256__',None),baseline_sha256=getattr(baseline,'__source_sha256__',None),
        status='RUNNING',cases=[])
    def save():
        (directory/'report.json').write_text(redact(json.dumps(report,ensure_ascii=False,indent=2,default=str))+'\n',encoding='utf-8')
    save();console=sys.stdout
    with (directory/'console.log').open('w',encoding='utf-8') as logfile:
        tee=helper['Tee'](console,logfile,redact)
        try:
            with redirect_stdout(tee),redirect_stderr(tee):
                print('Только мини-планировщик: 2 исходных контрольных вызова + 7 проверок кандидата. Никаких загрузок и расчётов.',flush=True)
                for arm,module in [('baseline',baseline),('candidate',candidate)]:
                    for case in (cases(root)[:1]+cases(root)[2:3] if arm=='baseline' else cases(root)):
                        start=len(recorder.calls);started=time.monotonic()
                        row=dict(arm=arm,id=case['id'],prompt=case['prompt'],context=case['context'],status='STARTED')
                        report['cases'].append(row);save()
                        print('\n'+arm+' '+case['id']+'\n'+case['prompt'],flush=True)
                        try:
                            decision=module.plan_request(diagnostic,case['prompt'],case['context'],ac.parse_tool_calls,aliases)
                            row.update(decision=decision,check=assess(case,decision),status='FINISHED')
                        finally:
                            row.update(backend_calls=recorder.calls[start:],elapsed_seconds=round(time.monotonic()-started,3));save()
                        print('RAW / PLAN:',redact(json.dumps(decision,ensure_ascii=False)),flush=True)
                        print('CHECK:',json.dumps(row['check'],ensure_ascii=False),flush=True)
                        if len(recorder.calls)-start!=1:
                            row['check']['status']='FAIL';row['check']['errors'].append('expected exactly one model call per case');save()
                selected=[r for r in report['cases'] if r['arm']=='candidate']
                report['candidate_passed']=sum(r['check']['status']=='PASS' for r in selected)
                report['candidate_total']=len(selected)
                report['status']='PASS' if report['candidate_passed']==len(selected)==7 else 'FAIL'
                print(f"Кандидат: {report['candidate_passed']}/7; {report['status']}. Это проверка понимания, не научных выводов.",flush=True)
        finally:
            tee.finish()
            if report['status']=='RUNNING':report['status']='INTERRUPTED'
            report['original_model_unchanged']=(brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx)==original
            helper['_verify_frozen_source'](root);save()
            archive=directory.with_suffix('.zip')
            with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as bundle:
                for path in directory.iterdir():bundle.write(path,path.name)
            print('ZIP диагностики:',archive,flush=True)
    return dict(run_dir=str(directory),archive=str(archive),report=report)
