"""Controlled complete probe lifecycle, including missing saved selections."""
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch
import copy,hashlib,io,json,runpy,sys,tempfile,types
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
import agent_core as ac
from test_request_boundary_probe import case
probe=runpy.run_path(str(ROOT/'tools/probe_request_boundary.py'))
class Backend:
    def __init__(self):self.cache=object();self.metadata={};self.requests=[]
    def reset(self):pass
    def set_cache(self,value):self.cache=value
    def create_chat_completion(self,**kwargs):
        assert self.cache is None;self.requests.append(copy.deepcopy(kwargs));return case()['source_packet']['response']
checks=[]
for scenario in ('normal','missing_selection','wrong_candidate','wrong_version','wrong_repository'):
    with tempfile.TemporaryDirectory(prefix='geomag_boundary_public_') as directory:
        root=Path(directory);source=root/'source';(source/'model_calls').mkdir(parents=True)
        repo=root/'repo';repo.mkdir();sentinel=repo/'agent_core.py';sentinel.write_text('# LOADED SOURCE UNCHANGED',encoding='utf-8')
        jobs=[]
        for index,c in enumerate([case(),case('natural','TOOL-05')],1):
            wording,phase,case_id=c['tag'].split('/')
            turn={'id':case_id,'role':'target','prompt':c['current_request'],'answer':'fixture','engine_results':[],'artifacts':{},'check':{'status':'FAIL'}}
            jobs.append({'source':'candidate','wording':wording,'phases':[{'id':phase,'turns':[turn]}]})
            if not (scenario=='missing_selection' and index==2):(source/'model_calls'/('%04d.json'%index)).write_text(json.dumps(c['source_packet']),encoding='utf-8')
        report={'source_snapshots':{'candidate':{'revision':'0'*40 if scenario=='wrong_candidate' else probe['EXPECTED']}},'versions':{'llama-cpp-python':'0.3.35'},'jobs':jobs}
        (source/'report.json').write_text(json.dumps(report),encoding='utf-8')
        before={p.relative_to(source).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*.json')}
        backend=Backend();brain=ac.LlamaBrain(backend);cache=backend.cache
        remote='https://github.com/IgorCim/'+('geomagnetic-agent.git' if scenario=='wrong_repository' else 'geomagnetic-agent-dev.git')
        caught=None;out=io.StringIO()
        with patch.object(ac,'__file__',str(sentinel)),patch.dict(sys.modules,{'llama_cpp':types.SimpleNamespace(Llama=Backend)}),patch('subprocess.check_output',return_value=remote+'\n'),patch('importlib.metadata.version',return_value='OTHER' if scenario=='wrong_version' else '0.3.35'),redirect_stdout(out):
            try:result=probe['run'](brain,source)
            except ValueError as exc:caught=str(exc)
        if scenario in ('normal','missing_selection'):
            assert caught is None
            assert len(backend.requests)==(4 if scenario=='normal' else 2)
            assert result['report']['status']==('RECORDED' if scenario=='normal' else 'INCOMPLETE_INPUTS')
            assert result['report']['task_acceptance']=='NOT_EVALUATED' and result['report']['model_parameters_unchanged']
            assert Path(result['archive']).is_file() and len(out.getvalue())<9000
        else:assert caught and not backend.requests
        after={p.relative_to(source).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*.json')}
        assert before==after and backend.cache is cache and sentinel.read_text(encoding='utf-8')=='# LOADED SOURCE UNCHANGED'
        checks.append({'scenario':scenario,'status':'PASS','real_model_called':False,'original_evidence_modified':False})
result={'scope':'Controlled probe lifecycle, not live language acceptance','checks':checks}
Path(__file__).with_name('public_probe_check.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result,indent=2))
