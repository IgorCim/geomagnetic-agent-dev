"""Paired historical/current review using separate processes and one loaded Qwen.

Compare immutable historical and experimental source trees. A recorded comparison
is not release acceptance. No second model is loaded.
"""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import io
import importlib.metadata
import json
import os
from pathlib import Path, PureWindowsPath, PurePosixPath
import queue
import runpy
import secrets
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
BASELINE='9a9e21193cbdf9403e6526003effa17ff7b370a6'
FAILED_NATIVE='9526cbffc2a368d657216af89f13345b239c9488'
DEV='https://github.com/IgorCim/geomagnetic-agent-dev.git'


def extract_snapshot(repository, revision, destination):
    """Export an immutable Git tree without checkout, fetch, reset or deletion."""
    if not __import__('re').fullmatch(r'[0-9a-f]{40}',revision):raise ValueError('full revision required')
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    archive=subprocess.check_output(['git','-C',str(repository),'archive','--format=tar',revision])
    return extract_archive(archive,destination)


def extract_archive(archive, destination):
    destination=Path(destination).resolve();entries=[]
    with tarfile.open(fileobj=io.BytesIO(archive)) as source:
        for member in source.getmembers():
            target=(destination/member.name).resolve()
            if (PureWindowsPath(member.name).drive or member.name.startswith(('\\','/'))
                    or '..' in PurePosixPath(member.name.replace('\\','/')).parts
                    or not target.is_relative_to(destination) or not (member.isfile() or member.isdir())):
                raise ValueError('unsafe source archive member')
            entries.append((member,target))
        hashes={}
        for member,target in entries:
            if member.isdir():target.mkdir(parents=True,exist_ok=True);continue
            target.parent.mkdir(parents=True,exist_ok=True)
            stream=source.extractfile(member)
            if stream is None:raise ValueError('source member unreadable')
            data=stream.read();target.write_bytes(data)
            hashes[member.name]=hashlib.sha256(data).hexdigest()
    return hashes


def write_json(path, data, redact=lambda s:s):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(redact(json.dumps(data,ensure_ascii=False,indent=2,default=str))+'\n',encoding='utf-8')


@contextmanager
def model_server(backend, output, redact=lambda s:s, *, verbose=True):
    """Same isolation policy for both sources; restore external cache on errors."""
    token=secrets.token_hex(24);lock=threading.RLock();rows=[]
    output=Path(output)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            if self.path!='/completion' or self.headers.get('Authorization')!='Bearer '+token:
                self.send_error(403);return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<2_000_000:raise ValueError('invalid request length')
                request=json.loads(self.rfile.read(size));kwargs=request['arguments']
                if set(kwargs)-{'messages','tools','temperature','max_tokens','response_format','tool_choice','seed','stop','stream'}:
                    raise ValueError('unexpected inference argument')
                if kwargs.get('stream'):raise ValueError('streaming is not part of this replay')
                with lock:
                    row=dict(id=len(rows)+1,tag=request.get('tag'),request=kwargs,status='STARTED',
                             started_utc=datetime.now(timezone.utc).isoformat())
                    rows.append(row);write_json(output/('%04d.json'%row['id']),row,redact)
                    if verbose:print('[MODEL]',row['id'],row['tag'],'tools=',[t['function']['name'] for t in kwargs.get('tools') or []],flush=True)
                    cache=getattr(backend,'cache',None);setter=getattr(backend,'set_cache',None)
                    if not callable(getattr(backend,'reset',None)):raise RuntimeError('backend.reset required')
                    if cache is not None and not callable(setter):raise RuntimeError('external cache cannot be isolated')
                    start=time.monotonic()
                    try:
                        if cache is not None:setter(None)
                        backend.reset()
                        response=backend.create_chat_completion(**kwargs)
                        row.update(status='RETURNED',response=response)
                    except Exception as exc:
                        row.update(status='ERROR',error=repr(exc));raise
                    finally:
                        try:backend.reset()
                        finally:
                            if cache is not None:setter(cache)
                            row.update(elapsed_seconds=round(time.monotonic()-start,3),cache_restored=getattr(backend,'cache',None) is cache)
                            write_json(output/('%04d.json'%row['id']),row,redact)
                payload=dict(response=response)
            except Exception as exc:payload=dict(error=redact(repr(exc)))
            encoded=json.dumps(payload,ensure_ascii=False,default=str).encode()
            self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(encoded)));self.end_headers()
            try:self.wfile.write(encoded)
            except (BrokenPipeError,ConnectionResetError):pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:yield dict(endpoint='http://127.0.0.1:%d/completion'%server.server_port,token=token,audit=rows)
    finally:
        server.shutdown();server.server_close();thread.join(timeout=5)


def launch_worker(job, path, token, redact, scope='REAL_QWEN_COMPARISON', *, compact=False):
    """Only child stdout is forwarded. Existing notebook modules are untouched."""
    path=Path(path);write_json(path,job)
    output=Path(job['output']);output.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env.update(GEOMAG_REVIEW_RPC_TOKEN=token,PYTHONIOENCODING='utf-8',
        PYTHONDONTWRITEBYTECODE='1',GEOMAG_OFFLINE='0',GRADIO_ANALYTICS_ENABLED='False',
        GEOMAG_DEBUG_PARSER='0',GEOMAG_DEBUG_SCRATCHPAD='0',
        GEOMAG_REQUEST_FLOW='legacy' if job['source']=='accepted' else 'native',
        GEOMAG_REQUEST_PLANNER='0' if job['source']=='accepted' else '1')
    process=subprocess.Popen([sys.executable,'-B',str(ROOT/'tools/paired_language_worker.py'),'--job',str(path)],
        cwd=output,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    events=queue.Queue()
    def read():
        try:
            for line in process.stdout:events.put(line)
        finally:events.put(None)
    reader=threading.Thread(target=read,daemon=True);reader.start();last=time.monotonic()
    try:
        with (output/'console.log').open('w',encoding='utf-8') as console:
            while True:
                try:line=events.get(timeout=5)
                except queue.Empty:
                    if time.monotonic()-last>30:
                        print('Ожидание:',job['source'],job['wording'],'— процесс работает; журнал сохраняется.',flush=True);last=time.monotonic()
                    continue
                if line is None:break
                safe=redact(line);console.write(safe);console.flush()
                display=(not compact or safe.startswith('=== ') or
                         (safe.startswith('CHECK ') and not safe.startswith('CHECK SETUP-')) or
                         ' BLOCKED_INPUT:' in safe or safe.startswith('Traceback '))
                if display:print(safe,end='',flush=True);last=time.monotonic()
                elif time.monotonic()-last>30:
                    print('Ожидание:',job['source'],job['wording'],'— полный журнал сохраняется.',flush=True);last=time.monotonic()
        code=process.wait()
        report_path=output/'report.json'
        report=json.loads(report_path.read_text(encoding='utf-8')) if report_path.is_file() else dict(source=job['source'],wording=job['wording'],phases=[],status='NO_REPORT')
        report['process_exit_code']=code
        if code or report.get('source_files_changed'):report['status']='ERROR'
        return report
    finally:
        if process.poll() is None:
            process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)
        reader.join(timeout=5)


def input_comparison(jobs):
    seen={};differences=[]
    for job in jobs:
        for phase in job.get('phases',[]):
            for turn in phase['turns']:
                for handle,digest in turn.get('input_hashes',{}).items():
                    key=(turn['id'],handle)
                    previous=seen.get(key)
                    if previous and previous['sha256']!=digest:
                        differences.append(dict(case=turn['id'],handle=handle,first=previous,
                            second=dict(source=job['source'],wording=job['wording'],sha256=digest)))
                    seen[key]=dict(source=job['source'],wording=job['wording'],sha256=digest)
    return dict(status='DIFFERENT_INPUTS_REVIEW' if differences else 'NO_DIFFERENCE_IN_OVERLAPPING_RAW_INPUTS',differences=differences,
                scope='Compare only actual common raw station/day tables, not missing datasets or independent model interpretations.')


def bundle_evidence(directory, archive):
    """Keep the actual charts/exports with logs, excluding imported source trees."""
    directory=Path(directory)
    files=[]
    for path in sorted(directory.rglob('*')):
        relative=path.relative_to(directory)
        if (path.is_file() and not path.is_symlink() and 'sources' not in relative.parts
                and path.suffix in {'.json','.log','.csv','.md','.html','.zip'}):
            files.append((path,relative.as_posix()))
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as bundle:
        for path,name in files:bundle.write(path,name)
        bundle.writestr('evidence_files.json',json.dumps(
            {name:hashlib.sha256(path.read_bytes()).hexdigest() for path,name in files},
            ensure_ascii=False,indent=2))


def run(brain, *, repository=None, output_parent=None, corpus_kind='video', candidate_revision=None, only_pairs=None, compact=False, experiment=None):
    """Compare immutable baseline/candidate sources with both frozen wordings."""
    if experiment not in (None, 'single_executor_v1'):raise ValueError('unknown experiment')
    if experiment and candidate_revision is None:raise ValueError('experiment needs an explicit immutable candidate')
    candidate_name = 'candidate' if candidate_revision is not None else 'failed_native'
    compared_revision = FAILED_NATIVE if candidate_revision is None else candidate_revision
    if not isinstance(compared_revision,str) or not __import__('re').fullmatch(r'[0-9a-f]{40}', compared_revision):raise ValueError('full candidate revision required')
    repository=Path(repository or __import__('agent_core').__file__).resolve()
    if repository.is_file():repository=repository.parent
    remote=subprocess.check_output(['git','-C',str(repository),'remote','get-url','origin'],text=True).strip()
    if remote!=DEV:raise ValueError('Only geomagnetic-agent-dev checkout is allowed')
    import agent_core as ac
    if not isinstance(brain,ac.LlamaBrain):
        raise TypeError('Нужен уже загруженный LlamaBrain; новая модель не загружается.')
    import llama_cpp
    backend=getattr(brain._llm,'backend',brain._llm)
    if not isinstance(backend,llama_cpp.Llama):
        raise TypeError('Для живого сравнения нужны настоящие загруженные веса, не тестовый backend.')
    for revision in (BASELINE,compared_revision):
        found=subprocess.run(['git','-C',str(repository),'cat-file','-e',revision+'^{commit}'],capture_output=True)
        if found.returncode:
            raise RuntimeError('В dev-checkout нет полной истории для сравнения. Исходники загруженного агента не перезаписывай.')
    if corpus_kind not in ('video','testing_md'):raise ValueError('unknown corpus')
    criteria_path=ROOT/'tools'/('testing_md_cases.py' if corpus_kind=='testing_md' else 'paired_language_cases.py')
    criteria=runpy.run_path(str(criteria_path))
    corpus=criteria['corpus']()
    selected_ids=None
    if only_pairs is not None:
        if corpus_kind!='testing_md':raise ValueError('focused review requires historical triplets')
        selected_ids=list(dict.fromkeys(only_pairs))
        if not selected_ids or set(selected_ids)-{p['id'] for p in corpus['pairs']}:raise ValueError('unknown focused pair')
    helper=runpy.run_path(str(repository/'tools/run_chat_acceptance.py'))
    helper['_verify_frozen_source'](repository)
    watched={p.relative_to(repository).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
             for p in repository.glob('*.py')}
    redact=helper['Redactor']([os.environ.get('SUPERMAG_LOGON','')])
    parent=Path(output_parent or repository/'verification');parent.mkdir(parents=True,exist_ok=True)
    directory=Path(tempfile.mkdtemp(prefix='paired_language_',dir=parent))
    originals=(brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx,getattr(brain._llm,'cache',None))
    snapshot_root=directory/'sources';snapshot_root.mkdir()
    snapshots={}
    for name,revision in [('accepted',BASELINE),(candidate_name,compared_revision)]:
        target=snapshot_root/name
        hashes=extract_snapshot(repository,revision,target)
        snapshots[name]=dict(path=str(target),revision=revision,hashes=hashes)
    components={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in (
        'tools/run_paired_language_review.py','tools/paired_language_cases.py','tools/paired_language_worker.py',
        'tools/run_native_acceptance.py','tools/testing_md_cases.py','tests/fixtures/testing_md_triplets_v2.json','tests/fixtures/paired_language_v1.json')}
    if experiment:
        name='tools/single_executor_experiment.py'
        components[name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    model=dict(temperature=brain._temperature,max_tokens=brain._max_tokens,n_ctx=brain._n_ctx,
               name=(getattr(brain._llm,'metadata',{}) or {}).get('general.name'))
    versions={}
    for package in ('llama-cpp-python','gradio','numpy','pandas','plotly'):
        try:versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:versions[package]=None
    report=dict(protocol=corpus['protocol'],status='RUNNING',model=model,jobs=[],component_sha256=components,
        python=sys.version,versions=versions,
        inference_policy='One existing parent backend; identical reset and external-cache isolation for both historical source snapshots.',
        source_snapshots={k:dict(revision=v['revision'],source_sha256=v['hashes']) for k,v in snapshots.items()},
        console_mode='compact' if compact else 'full',
        candidate=('Unaccepted candidate '+compared_revision if candidate_revision else 'Previously rejected native control; NOT A NEW FIX'),science='NOT_EVALUATED')
    report['experiment']=experiment
    report['acceptance']='NOT_GRANTED'
    write_json(directory/'report.json',report,redact)
    targets=len(selected_ids) if selected_ids else len(corpus['pairs'])
    print('Парное сравнение:',targets,'точных запросов и их естественные эквиваленты × 2 снимка. Подготовка учитывается отдельно.',flush=True)
    print('Эталон 9a9e211 и',candidate_name,compared_revision[:7]+'. Приёмка ещё не выдана.',flush=True)
    try:
        with model_server(brain._llm,directory/'model_calls',redact,verbose=not compact) as server:
            for wording in ('original','natural'):
                for source in ('accepted',candidate_name):
                    snapshot=snapshots[source];output=directory/'runs'/source/wording
                    job=dict(source=source,wording=wording,revision=snapshot['revision'],snapshot=snapshot['path'],
                        output=str(output),endpoint=server['endpoint'],model=model,source_sha256=snapshot['hashes'],
                        criteria=str(criteria_path),archive_checker=str(ROOT/'tools/run_native_acceptance.py'),
                        plan=[p for p in criteria['plan'](wording) if selected_ids is None or p['id'] in {i.lower() for i in selected_ids}],scope='Real existing Qwen through model RPC; isolated complete Git source; unmodified production Gradio Python handler; no browser click.')
                    if experiment and source!='accepted':
                        job['experiment']=experiment
                        job['scope']+='; experimental advisory selection, no semantic completion certificate'
                    row=launch_worker(job,directory/'jobs'/(source+'_'+wording+'.json'),server['token'],redact,compact=compact)
                    report['jobs'].append(row);write_json(directory/'report.json',report,redact)
            report.update(criteria['summarize'](report['jobs'],only_ids=selected_ids) if selected_ids is not None
                          else criteria['summarize'](report['jobs']))
            report['input_comparison']=input_comparison(report['jobs'])
            report['inference_errors']=[dict(id=r['id'],tag=r['tag'],error=r.get('error')) for r in server['audit'] if r['status']=='ERROR']
            if report['inference_errors']:report['status']='INFERENCE_ERROR_REVIEW'
    except KeyboardInterrupt:
        report['status']='INTERRUPTED';raise
    except BaseException:
        report['status']='ABORTED';raise
    finally:
        report['model_parameters_unchanged']=(brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx,getattr(brain._llm,'cache',None))==originals
        report['source_files_changed_in_notebook']=[name for name,digest in watched.items()
            if not (repository/name).is_file() or hashlib.sha256((repository/name).read_bytes()).hexdigest()!=digest]
        report['comparison_components_changed']=[name for name,digest in components.items()
            if not (ROOT/name).is_file() or hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest]
        if report['comparison_components_changed'] or report['source_files_changed_in_notebook']:
            report['status']='SOURCE_CHANGED'
        write_json(directory/'report.json',report,redact)
        archive=directory.with_suffix('.zip')
        bundle_evidence(directory,archive)
        print('Результаты:',directory,'\nZIP журналов:',archive,flush=True)
    for case,row in report['matrix'].items():print(case,json.dumps(row,ensure_ascii=False),flush=True)
    print('Общий PASS не выдан. Нужны сравнение ответов, полная прежняя регрессия и стресс.',flush=True)
    return dict(run_dir=str(directory),archive=str(archive),report=report)
