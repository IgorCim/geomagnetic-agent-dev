"""Separate transport sanity from intent extraction. No tool catalogue/execution."""
from pathlib import Path
from contextlib import redirect_stdout,redirect_stderr
from datetime import datetime,timezone
import copy,hashlib,json,os,re,runpy,sys,tempfile,time,zipfile


def cases(root):
    phases=runpy.run_path(str(Path(root)/'tools/run_dual_stage_review.py'))['build_plan']()
    originals={c['id']:c['prompt'] for phase in phases for c in phase['cases']}
    base=dict(context='',previous_handles=[],download='allowed',explanation=False,previous_inputs=False)
    return [
      dict(base,id='LANG-01',prompt=originals['LANG-01'],action='execute',stations=['irt'],dates=['2024-09-10']),
      dict(base,id='BAN-PAIR',prompt=originals['LANG-01']+' Не загружай новые данные.',action='execute',stations=['irt'],dates=['2024-09-10'],download='forbidden'),
      dict(base,id='LANG-02',prompt=originals['LANG-02'],action='execute',stations=['irt'],dates=['2024-09-10'],download='forbidden',
           previous_inputs=True,context='Diagnostic fixture only: the previous operation used raw:irt:2024-09-10; X/Y/Z available; Y statistics not computed.',previous_handles=['raw:irt:2024-09-10']),
      dict(base,id='LANG-03',prompt=originals['LANG-03'],action='execute',stations=['irt','bou'],dates=['2024-09-10']),
      dict(base,id='ADVISOR-01',prompt=originals['ADVISOR-01'],action='discuss',download='forbidden',explanation=True),
      dict(base,id='ADVISOR-06',prompt=originals['ADVISOR-06'],action='execute',stations=['irt'],dates=['2024-09-12'],explanation=True),
      dict(base,id='SCI-X01',prompt=originals['SCI-X01'],action='discuss',download='forbidden',explanation=True)]


def assess(case,decision):
    core=[];details=[]
    if decision.get('status')!='ok':core.append('scope rejected: '+str(decision.get('reason')))
    else:
        for field in ('action','download'):
            if decision.get(field)!=case[field]:core.append('wrong '+field)
        for field in ('stations','dates'):
            if field in case and set(decision.get(field,[]))!=set(case[field]):core.append('wrong '+field)
        for field in ('explanation','previous_inputs'):
            if type(decision.get(field)) is not bool or decision[field]!=case[field]:details.append('wrong '+field)
        if decision.get('request_text')!=case['prompt']:details.append('original request not retained')
    errors=core+details
    return dict(status='FAIL' if errors else 'PASS',core_status='FAIL' if core else 'PASS',errors=errors,
                scope='Intent flags, download restriction, target resolution and original-request retention only; no tool choice or final answer is certified.')


class Recorder:
    def __init__(self,backend):self.backend=backend;self.calls=[]
    def create_chat_completion(self,**kwargs):
        row={'request':copy.deepcopy(kwargs)};self.calls.append(row)
        try:reply=self.backend.create_chat_completion(**kwargs)
        except BaseException as exc:row['exception']=repr(exc);raise
        row['response']=copy.deepcopy(reply);return reply


def native_check(root,schema):
    return runpy.run_path(str(root/'tools/check_review_grammar.py'))['probe'](schema)


def run(brain,scope,output_parent=None):
    import agent_core as ac
    if not isinstance(brain,ac.LlamaBrain) or isinstance(brain,ac.ScriptedBrain):raise TypeError('Нужен уже загруженный настоящий brain.')
    root=Path(ac.__file__).resolve().parent
    helper=runpy.run_path(str(root/'tools/run_chat_acceptance.py'));helper['_verify_frozen_source'](root)
    previous=(brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx)
    recorder=Recorder(brain._llm)
    diagnostic=ac.LlamaBrain(recorder,temperature=brain._temperature,max_tokens=brain._max_tokens,n_ctx=brain._n_ctx)
    aliases=dict(re.findall(r'([A-Z]{3})=([^,]+)',ac.STATION_HINT))
    parent=Path(output_parent or root/'verification');parent.mkdir(parents=True,exist_ok=True)
    directory=Path(tempfile.mkdtemp(prefix='request_scope_',dir=parent))
    redact=helper['Redactor']([os.environ.get('SUPERMAG_LOGON','')])
    native=native_check(root,scope.SCHEMA)
    metadata=getattr(brain._llm,'metadata',{}) or {}
    template=str(metadata.get('tokenizer.chat_template',''))
    report=dict(scope='Isolated intent extraction; no capability catalogue, handler calls, measurements or scientific answers.',
        protocol=getattr(scope,'PROTOCOL','legacy'),installed_revision=ac.code_revision(),candidate_sha256=getattr(scope,'__source_sha256__',None),
        started_utc=datetime.now(timezone.utc).isoformat(),status='RUNNING',native_grammar=native,
        model=dict(chat_format=getattr(brain._llm,'chat_format',None),name=metadata.get('general.name'),
                   architecture=metadata.get('general.architecture'),n_ctx=brain._n_ctx,
                   chat_template_sha256=hashlib.sha256(template.encode()).hexdigest(),chat_template=template if len(template)<8000 else '(omitted; see hash)'),
        cases=[])
    def save():
        (directory/'report.json').write_text(redact(json.dumps(report,ensure_ascii=False,indent=2,default=str))+'\n',encoding='utf-8')
    save();console=sys.stdout
    with (directory/'console.log').open('w',encoding='utf-8') as logfile:
        tee=helper['Tee'](console,logfile,redact)
        try:
            with redirect_stdout(tee),redirect_stderr(tee):
                print('Проверка смысла БЕЗ каталога: 2 проверки true/false + 7 исходных/контрастных случаев. Никаких научных инструментов.',flush=True)
                print('MODEL FORMAT:',report['model']['chat_format'],report['model']['name'],flush=True)
                if not native.get('accepted') or native.get('returncode')!=0:
                    report['status']='NATIVE_FAILED';raise RuntimeError('Новая грамматика не принята: '+str(native))
                for expected in (False,True):
                    key='sanity-'+str(expected).lower();start=len(recorder.calls)
                    row=dict(id=key,kind='transport',status='STARTED');report['cases'].append(row);save()
                    print('\nSTART',key,flush=True)
                    try:
                        schema=dict(type='object',additionalProperties=False,properties={'value':{'type':'boolean'}},required=['value'])
                        reply=scope.request_json(diagnostic,[dict(role='system',content='Return JSON whose value is exactly the boolean requested by the user.'),dict(role='user',content=str(expected).lower())],schema,16)
                        value=json.loads(reply['content'])
                        row.update(reply=reply,status='PASS' if value=={'value':expected} and type(value['value']) is bool else 'FAIL')
                    except Exception as exc:row.update(status='FAIL',error=repr(exc))
                    finally:row['backend_calls']=recorder.calls[start:];save()
                    print(key,row['status'],json.dumps(row.get('reply'),ensure_ascii=False),flush=True)
                for case in cases(root):
                    start=len(recorder.calls);clock=time.monotonic()
                    row=dict(id=case['id'],kind='scope',prompt=case['prompt'],context=case['context'],previous_handles=case['previous_handles'],status='STARTED')
                    report['cases'].append(row);save()
                    print('\nSTART',case['id'],'\n'+case['prompt'],flush=True)
                    try:
                        decision=scope.understand(diagnostic,case['prompt'],case['context'],aliases,case['previous_handles'])
                        check=assess(case,decision);row.update(decision=decision,check=check,status=check['status'])
                    finally:
                        row.update(backend_calls=recorder.calls[start:],elapsed_seconds=round(time.monotonic()-clock,3));save()
                    print('SCOPE:',redact(json.dumps(decision,ensure_ascii=False)),flush=True)
                    print('CHECK:',json.dumps(check,ensure_ascii=False),flush=True)
                transport=[r for r in report['cases'] if r['kind']=='transport'];semantic=[r for r in report['cases'] if r['kind']=='scope']
                report.update(transport_passed=sum(r['status']=='PASS' for r in transport),scope_passed=sum(r['status']=='PASS' for r in semantic),core_passed=sum(r['check']['core_status']=='PASS' for r in semantic))
                report['status']='PASS' if report['transport_passed']==2 and report['scope_passed']==7 else 'FAIL'
                print(f"Транспорт: {report['transport_passed']}/2. Прежний узкий контроль: {report['core_passed']}/7. Все флаги и сохранность запроса: {report['scope_passed']}/7; {report['status']}.",flush=True)
                print('Запрос сохранён полностью; модельный пересказ исключён. Выбор операций, инструментов и конечные ответы здесь не проверялись.',flush=True)
        finally:
            tee.finish()
            if report['status']=='RUNNING':report['status']='INTERRUPTED'
            report['original_model_unchanged']=(brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx)==previous
            helper['_verify_frozen_source'](root);save()
            archive=directory.with_suffix('.zip')
            with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as bundle:
                for path in directory.iterdir():bundle.write(path,path.name)
            print('ZIP диагностики:',archive,flush=True)
    return dict(run_dir=str(directory),archive=str(archive),report=report)
