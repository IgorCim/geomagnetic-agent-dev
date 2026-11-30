"""Laboratory controls only: synthetic measurements/backend are explicitly fixtures."""
from pathlib import Path
import copy
import json
import os
import runpy
import zipfile
import pandas as pd
import pytest
import agent_core as ac
import request_runtime as runtime

ROOT=Path(__file__).parent
LAB=runpy.run_path(str(ROOT/'tools/probe_causal_executor.py'))
CASES=LAB['cases'](ROOT)


def test_prompts_are_verbatim_and_control_does_not_rewrite_contract():
    original=runpy.run_path(str(ROOT/'tools/probe_request_scope.py'))['cases'](ROOT)
    holdout=json.loads((ROOT/'tests/fixtures/planner_holdout_20261130.json').read_text(encoding='utf-8'))['cases']
    source={c['id']:c['prompt'] for c in original+holdout}
    assert [c['id'] for c in CASES]==['LANG-02','NEW-SUMMARY','NEW-MLT']
    assert all(source[c['id']]==c['prompt'] for c in CASES)
    sentinel=object()
    legacy=LAB['configuration']('legacy','statistics',ac.TOOL_SCHEMAS,sentinel)
    roster=LAB['configuration']('roster_control','statistics',ac.TOOL_SCHEMAS,sentinel)
    free=LAB['configuration']('contract_control','statistics',ac.TOOL_SCHEMAS,sentinel)
    assert legacy==dict(tools=None,contract=sentinel)
    assert roster['contract'] is sentinel and free['contract'] is None
    assert roster['tools']==free['tools']


def test_feature_switch_is_restored_even_on_interrupt(monkeypatch):
    monkeypatch.setenv('GEOMAG_REQUEST_PLANNER','custom-test-value')
    with pytest.raises(KeyboardInterrupt):
        with LAB['legacy_only']():
            assert os.environ['GEOMAG_REQUEST_PLANNER']=='0'
            raise KeyboardInterrupt()
    assert os.environ['GEOMAG_REQUEST_PLANNER']=='custom-test-value'


class FixtureBackend:
    metadata={'general.name':'TEST FIXTURE: NOT QWEN','general.architecture':'fixture'}
    cache=None
    n_tokens=0
    def __init__(self, interrupt=False): self.calls=[]; self.interrupt=interrupt
    def reset(self): self.n_tokens=0
    def create_chat_completion(self,**kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        if self.interrupt:raise KeyboardInterrupt()
        messages=kwargs['messages'];query=messages[1]['content']
        if any(m['role']=='tool' for m in messages):
            message={'content':'TEST FIXTURE: returned computed tool result.'}
        else:
            if 'двухчасовым' in query:
                name='group_stations_by_mlt';arguments=dict(stations=['IRT','BOU'],timestamp='2024-09-11T09:00:00Z',bin_hours=2)
            else:
                component='Z' if 'медиану Z' in query else 'Y'
                handle='raw:bou:2024-09-11' if component=='Z' else 'raw:irt:2024-09-10'
                name='get_statistics';arguments=dict(df_descriptor=handle,components=[component],digits=2)
            message={'content':'','tool_calls':[{'id':'fixture1','type':'function','function':{'name':name,'arguments':json.dumps(arguments)}}]}
        return {'choices':[{'message':message,'finish_reason':'stop'}]}


def setup(monkeypatch):
    monkeypatch.setattr(ac,'OFFLINE',False)
    def fetch(arguments,store):
        day=arguments['start_date'];handle='raw:'+arguments['station_code'].lower()+':'+day
        frame=pd.DataFrame(dict(timestamp=pd.date_range(day,periods=4,freq='min',tz='UTC'),X=[1.,2.,3.,4.],Y=[2.,3.,5.,float('nan')],Z=[4.,5.,6.,7.]))
        frame.attrs['source']='EXPLICIT UNIT TEST FIXTURE'
        store.put(handle,frame)
        return dict(frame_handle=handle,rows=4,source='EXPLICIT UNIT TEST FIXTURE'),'unit fixture setup'
    monkeypatch.setattr(ac,'_handle_fetch',fetch)
    monkeypatch.setattr(ac,'_handle_get_station_geomagnetic_coords',lambda args,store: (dict(geo_lon=10 if args['station_code'].upper()=='IRT' else -105),'UNIT FIXTURE'))


def test_three_arms_run_real_executor_and_keep_false_completion_visible(tmp_path,monkeypatch):
    setup(monkeypatch)
    backend=FixtureBackend();brain=ac.LlamaBrain(backend,temperature=.17)
    report=LAB['run'](brain,runtime,output_parent=tmp_path)['report']
    assert report['status']=='RECORDED' and len(report['cases'])==9
    assert report['model_parameters_unchanged'] and brain._temperature==.17
    for name in ('LANG-02','NEW-SUMMARY','NEW-MLT'):
        rows=[r for r in report['cases'] if r['id']==name]
        assert len({r['executor_query_sha256'] for r in rows})==1
        assert all(r['executor_query'].endswith(r['prompt']) and 'components=' not in r['executor_query'] and 'get_statistics' not in r['executor_query'] for r in rows)
        assert len({r['input_csv_sha256'] for r in rows})==1
        assert rows[1]['backend_calls'][0]['request']==rows[2]['backend_calls'][0]['request']
        assert all(r['status']=='RECORDED' for r in rows),rows
        assert rows[-1]['check']['status']=='CHECKED',rows[-1]
    # A correct statistics result is rejected only because the legacy contract invents a plot.
    rows=[r for r in report['cases'] if r['id']=='LANG-02']
    assert rows[0]['result']['error']=='request_incomplete'
    assert rows[1]['result']['error']=='request_incomplete'
    assert rows[2]['result']['ok'] is True
    assert all(r['check']['status']=='CHECKED' for r in report['cases'] if r['id']=='NEW-SUMMARY')
    assert all(c['temperature']==0 for c in backend.calls)
    assert 'TEST FIXTURE' in report['model_metadata']['general.name']


def test_source_failure_is_not_a_language_failure(tmp_path,monkeypatch):
    setup(monkeypatch)
    monkeypatch.setattr(ac,'_handle_fetch',lambda *_: ({'error':'source unavailable'},'fixture source outage'))
    report=LAB['run'](ac.LlamaBrain(FixtureBackend()),runtime,output_parent=tmp_path)['report']
    assert sum(r['status']=='NOT_RUN' for r in report['cases'])==6
    assert len([r for r in report['cases'] if r['status']=='RECORDED'])==3


def test_interrupt_archives_partial_evidence_and_restores_environment(tmp_path,monkeypatch):
    setup(monkeypatch);monkeypatch.setenv('GEOMAG_REQUEST_PLANNER','auto')
    with pytest.raises(KeyboardInterrupt):
        LAB['run'](ac.LlamaBrain(FixtureBackend(interrupt=True)),runtime,output_parent=tmp_path)
    assert os.environ['GEOMAG_REQUEST_PLANNER']=='auto'
    with zipfile.ZipFile(next(tmp_path.glob('*.zip'))) as archive:
        report=json.loads(archive.read('report.json'))
        assert report['status']=='INTERRUPTED' and report['model_parameters_unchanged']
        assert 'console.log' in archive.namelist()


def test_checker_rejects_empty_mlt_group_even_with_correct_arguments():
    case=next(c for c in CASES if c['id']=='NEW-MLT')
    result=dict(ok=True,text='fixture',stop_reason='no_tool_calls',plots=[],tool_calls=[dict(tool='group_stations_by_mlt',ok=True,arguments=dict(stations=['IRT','BOU'],timestamp='2024-09-11T09:00:00Z',bin_hours=2),note='grouped 0 stations by MLT')])
    assert LAB['check'](case,result)['status']=='FAIL'
