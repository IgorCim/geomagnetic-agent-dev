"""Controlled download/runtime-gate checks; no Qwen inference or live grammar claim."""
from pathlib import Path
import ast,hashlib,io,json,runpy,subprocess,sys,tempfile,types,zipfile
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3]
source=(ROOT/'tools/kaggle_requested_outputs_review.py').read_text(encoding='utf-8')
tree=ast.parse(source)
values={t.id:ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
        for t in n.targets if isinstance(t,ast.Name) and t.id in ('qa_pair_revision','qa_pair_files')}
revision=values['qa_pair_revision'];pins=values['qa_pair_files']
blobs={name:subprocess.check_output(['git','-C',str(ROOT),'show',revision+':'+name]) for name in pins}
assert all(hashlib.sha256(blobs[n]).hexdigest()==sha for n,sha in pins.items())
report={'candidate':revision,'pinned_files':pins,'scope':'Controlled bootstrap, gate dispatch and source integrity only. Not runtime/grammar/model acceptance.','checks':[]}
for scenario in ('present','missing','corrupt_download','wrong_repository','grammar_failure','renderer_failure'):
    with tempfile.TemporaryDirectory(prefix='geomag_output_bootstrap_') as directory:
        checkout=Path(directory);sentinel=checkout/'agent_core.py';sentinel.write_text('# UNCHANGED LOADED SOURCE',encoding='utf-8')
        fake_ac=types.ModuleType('agent_core');fake_ac.__file__=str(sentinel)
        class Brain:pass
        fake_ac.LlamaBrain=Brain;brain=Brain();brain.marker=object();marker=brain.marker
        calls=[];fetches=[];renders=[];grammars=[]
        def output(command,**kw):
            assert command[-3:]==['remote','get-url','origin']
            return ('https://github.com/IgorCim/geomagnetic-agent-dev.git' if scenario!='wrong_repository' else 'https://github.com/IgorCim/geomagnetic-agent.git')+'\n'
        def command(args,**kw):
            if 'cat-file' in args:return subprocess.CompletedProcess(args,1 if scenario=='missing' else 0)
            if 'pytest' in args:
                renders.append(args)
                target=Path(next(a.split('=',1)[1] for a in args if a.startswith('--junitxml=')))
                child='<testcase name="a"/><testcase name="b"/>' if scenario!='renderer_failure' else '<testcase name="a"><skipped/></testcase><testcase name="b"><skipped/></testcase>'
                target.write_text('<testsuites><testsuite>'+child+'</testsuite></testsuites>',encoding='utf-8')
                return subprocess.CompletedProcess(args,0,stdout='CONTROLLED FORMATTER RESULT',stderr='')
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
            if path.name=='check_review_grammar.py':
                def probe(value,timeout):
                    grammars.append(value)
                    return {'accepted':scenario!='grammar_failure','returncode':0 if scenario!='grammar_failure' else 2}
                return {'probe':probe}
            assert path.name=='run_paired_language_review.py'
            assert all((package/n).read_bytes()==blobs[n] for n in pins)
            def run(actual,**kw):
                assert actual is brain and brain.marker is marker
                assert kw==dict(repository=checkout,corpus_kind='testing_md',candidate_revision=revision,only_pairs=['TOOL-14','TOOL-05','CONTEXT-19'],compact=True)
                calls.append(kw)
                folder=checkout/'verification'/'fixture_run';folder.mkdir()
                archive=folder.with_suffix('.zip')
                with zipfile.ZipFile(archive,'w') as bundle:bundle.writestr('model_calls/fixture.json','CONTROLLED ZIP FIXTURE; NO REAL MODEL')
                return dict(run_dir=str(folder),archive=str(archive),report={'counts':{},'release':'NOT_ACCEPTED'})
            return {'run':run}
        caught=None;namespace={'brain':brain}
        with patch.dict(sys.modules,{'agent_core':fake_ac}),patch('subprocess.check_output',output),patch('subprocess.run',command),patch('urllib.request.urlopen',download),patch('runpy.run_path',load_runner):
            try:exec(compile(source,'output_focus_launcher','exec'),namespace)
            except (AssertionError,RuntimeError) as exc:caught=str(exc)
        assert sentinel.read_text(encoding='utf-8')=='# UNCHANGED LOADED SOURCE' and brain.marker is marker
        if scenario in ('present','missing'):
            assert caught is None and len(calls)==1 and len(grammars)==4 and len(renders)==1
            assert len(fetches)==int(scenario=='missing')
            copied=namespace['qa_pair_download_copy']
            with zipfile.ZipFile(copied) as bundle:
                assert bundle.testzip() is None
                assert bundle.read('model_calls/fixture.json')==b'CONTROLLED ZIP FIXTURE; NO REAL MODEL'
                assert json.loads(bundle.read('runtime_preflight/report.json'))['status']=='PASS'
            assert copied.parent==checkout/'verification'
        else:
            assert caught and not calls
            if scenario.endswith('_failure'):
                runtime=namespace['qa_runtime_dir']
                assert json.loads((runtime/'report.json').read_text(encoding='utf-8'))['status']=='FAIL'
                assert runtime.with_suffix('.zip').is_file()
            else:assert not grammars and not renders
        report['checks'].append({'scenario':scenario,'status':'PASS','real_model_called':False})
criteria=runpy.run_path(str(ROOT/'tools/testing_md_cases.py'))
selected={'TOOL-14','TOOL-05','CONTEXT-19'}
for wording in ('original','natural'):
    phases=[p for p in criteria['plan'](wording) if p['id'].upper() in selected]
    assert sum(len(p['cases']) for p in phases)==12
    for phase in phases:
        case=phase['cases'][-1];pair=next(p for p in criteria['corpus']()['pairs'] if p['id']==case['id'])
        assert case['prompt']==pair[wording] and case['historical']['prompt']==pair['original']
report.update(message_count=48,target_count=12,wordings_unchanged=True)
Path(__file__).with_name('launcher_checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'status':'PASS','controls':len(report['checks']),'messages':48,'targets':12,'real_model_called':False}))
