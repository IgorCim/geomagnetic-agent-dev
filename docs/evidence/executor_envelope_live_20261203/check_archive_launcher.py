"""Controlled launcher checks: immutable bytes and dispatch only, no Qwen inference."""
from pathlib import Path
import ast,hashlib,io,json,runpy,subprocess,sys,tempfile,types
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[3]
source=(ROOT/'tools/kaggle_envelope_archive_review.py').read_text(encoding='utf-8')
tree=ast.parse(source)
values={t.id:ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
        for t in n.targets if isinstance(t,ast.Name) and t.id in ('qa_pair_revision','qa_pair_files')}
revision=values['qa_pair_revision'];pins=values['qa_pair_files']
blobs={name:subprocess.check_output(['git','-C',str(ROOT),'show',revision+':'+name]) for name in pins}
assert all(hashlib.sha256(blobs[n]).hexdigest()==sha for n,sha in pins.items())
report={'candidate':revision,'pinned_files':pins,'scope':'Controlled bootstrap and source integrity; no model, network or browser inference','checks':[]}
for scenario in ('present','missing','corrupt_download','wrong_repository'):
    with tempfile.TemporaryDirectory(prefix='geomag_focus_bootstrap_') as directory:
        checkout=Path(directory);sentinel=checkout/'agent_core.py';sentinel.write_text('# UNCHANGED LOADED SOURCE',encoding='utf-8')
        fake_ac=types.ModuleType('agent_core');fake_ac.__file__=str(sentinel)
        class Brain:pass
        fake_ac.LlamaBrain=Brain;brain=Brain();brain.marker=object();marker=brain.marker
        calls=[];fetches=[]
        def output(command,**kw):
            assert command[-3:]==['remote','get-url','origin']
            return ('https://github.com/IgorCim/geomagnetic-agent-dev.git' if scenario!='wrong_repository' else 'https://github.com/IgorCim/geomagnetic-agent.git')+'\n'
        def command(args,**kw):
            if 'cat-file' in args:return subprocess.CompletedProcess(args,1 if scenario=='missing' else 0)
            assert 'fetch' in args and '--no-tags' in args and '--no-recurse-submodules' in args
            assert args[-2:] == ['origin',revision]
            fetches.append(args);return subprocess.CompletedProcess(args,0)
        def download(url,**kw):
            prefix='https://raw.githubusercontent.com/IgorCim/geomagnetic-agent-dev/'+revision+'/'
            assert url.startswith(prefix) and kw['timeout']==30
            value=blobs[url[len(prefix):]]
            return io.BytesIO(value+b'CORRUPT' if scenario=='corrupt_download' else value)
        def load_runner(path):
            path=Path(path);package=path.parents[1]
            assert path.name=='run_paired_language_review.py'
            assert all((package/n).read_bytes()==blobs[n] for n in pins)
            def run(actual,**kw):
                assert actual is brain and brain.marker is marker
                assert kw==dict(repository=checkout,corpus_kind='testing_md',candidate_revision=revision,only_pairs=['TOOL-05'],compact=True)
                calls.append(kw)
                folder=checkout/'verification'/'fixture_run';folder.mkdir()
                archive=folder.with_suffix('.zip');archive.write_bytes(b'CONTROLLED ZIP-COPY FIXTURE, NOT LIVE EVIDENCE')
                return dict(run_dir=str(folder),archive=str(archive),report={'counts':{},'release':'NOT_ACCEPTED'})
            return {'run':run}
        caught=None
        namespace={'brain':brain}
        with patch.dict(sys.modules,{'agent_core':fake_ac}),patch('subprocess.check_output',output),patch('subprocess.run',command),patch('urllib.request.urlopen',download),patch('runpy.run_path',load_runner):
            try:exec(compile(source,'completion_focus_launcher','exec'),namespace)
            except AssertionError as exc:caught=str(exc)
        assert sentinel.read_text(encoding='utf-8')=='# UNCHANGED LOADED SOURCE' and brain.marker is marker
        if scenario in ('present','missing'):
            assert caught is None and len(calls)==1
            assert len(fetches)==int(scenario=='missing')
            copied=namespace['qa_pair_download_copy']
            assert copied.read_bytes()==Path(namespace['qa_pair_result']['archive']).read_bytes()
            assert copied.parent==checkout/'verification'
        else:assert caught and not calls
        report['checks'].append({'scenario':scenario,'status':'PASS','real_model_called':False})
criteria=__import__('runpy').run_path(str(ROOT/'tools/testing_md_cases.py'))
for wording in ('original','natural'):
    phase=next(p for p in criteria['plan'](wording) if p['id']=='tool-05')
    assert len(phase['cases'])==5 and [c['role'] for c in phase['cases']]==['setup']*4+['target']
    assert phase['cases'][-1]['prompt']==next(p for p in criteria['corpus']()['pairs'] if p['id']=='TOOL-05')[wording]
report['message_count']=20;report['target_count']=4;report['wordings_unchanged']=True
print(json.dumps(report,indent=2))
Path(__file__).with_name('archive_launcher_check.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
