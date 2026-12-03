"""Controlled download-only launcher guards; no real inference."""
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch
import ast,hashlib,io,json,subprocess,sys,tempfile,types
ROOT=Path(__file__).resolve().parents[3]
source=(ROOT/'tools/kaggle_executor_wire_probe.py').read_text(encoding='utf-8');tree=ast.parse(source)
values={t.id:ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) for t in n.targets if isinstance(t,ast.Name) and t.id in ('qa_wire_revision','qa_wire_files')}
revision=values['qa_wire_revision'];pins=values['qa_wire_files']
blobs={name:subprocess.check_output(['git','-C',str(ROOT),'show',revision+':'+name]) for name in pins}
assert all(hashlib.sha256(blobs[n]).hexdigest()==sha for n,sha in pins.items())
checks=[]
for scenario in ('normal','corrupt_script','corrupt_fixture','wrong_repository'):
    with tempfile.TemporaryDirectory(prefix='geomag_wire_launcher_') as directory:
        root=Path(directory);sentinel=root/'agent_core.py';sentinel.write_text('# LOADED SOURCE UNCHANGED',encoding='utf-8')
        fake_ac=types.ModuleType('agent_core');fake_ac.__file__=str(sentinel)
        class Brain:pass
        fake_ac.LlamaBrain=Brain;brain=Brain();brain.marker=object();marker=brain.marker;calls=[]
        def output(command,**kw):
            assert command[-3:]==['remote','get-url','origin']
            return 'https://github.com/IgorCim/'+('geomagnetic-agent.git' if scenario=='wrong_repository' else 'geomagnetic-agent-dev.git')+'\n'
        def download(url,**kw):
            prefix='https://raw.githubusercontent.com/IgorCim/geomagnetic-agent-dev/'+revision+'/'
            assert url.startswith(prefix) and kw['timeout']==30
            name=url[len(prefix):];blob=blobs[name]
            if (scenario=='corrupt_script' and name.endswith('.py')) or (scenario=='corrupt_fixture' and name.endswith('.json')):blob+=b'CORRUPT'
            return io.BytesIO(blob)
        def load_runner(path):
            package=Path(path).parents[1]
            assert all((package/n).read_bytes()==blobs[n] for n in pins)
            def run(actual):
                assert actual is brain and brain.marker is marker;calls.append(True)
                return {'scope':'CONTROLLED BOOTSTRAP ONLY, NO QWEN'}
            return {'run':run}
        caught=None
        with patch.dict(sys.modules,{'agent_core':fake_ac}),patch('subprocess.check_output',output),patch('urllib.request.urlopen',download),patch('runpy.run_path',load_runner),redirect_stdout(io.StringIO()):
            try:exec(compile(source,'wire_launcher','exec'),{'brain':brain})
            except AssertionError as exc:caught=str(exc)
        assert sentinel.read_text(encoding='utf-8')=='# LOADED SOURCE UNCHANGED' and brain.marker is marker
        assert (len(calls)==1 and caught is None) if scenario=='normal' else (not calls and caught)
        checks.append({'scenario':scenario,'status':'PASS','real_model_called':False})
result={'scope':'Controlled two-file bootstrap, immutable pins and original-repository refusal','probe_revision':revision,'checks':checks}
Path(__file__).with_name('launcher_check.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result,indent=2))
