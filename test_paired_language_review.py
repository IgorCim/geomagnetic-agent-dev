"""Comparison infrastructure controls, not claims about Qwen language ability."""
from pathlib import Path
import copy
import hashlib
import io
import json
import runpy
import subprocess
import tarfile
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import pytest

ROOT=Path(__file__).parent
CASES=runpy.run_path(str(ROOT/'tools/paired_language_cases.py'))
RUN=runpy.run_path(str(ROOT/'tools/run_paired_language_review.py'))
WORKER=runpy.run_path(str(ROOT/'tools/paired_language_worker.py'))


def test_exact_old_video_prompts_and_chat_boundaries_are_preserved():
    import re
    blocks=[b.strip() for b in re.findall(r'```text\s*\n(.*?)```',(ROOT/'cases/long_prompts/video_1.md').read_text(encoding='utf-8'),re.S)]
    data=CASES['corpus']();assert [p['original'] for p in data['pairs'][:12]]==blocks
    old=CASES['plan']('original');new=CASES['plan']('natural')
    assert [len(p['cases']) for p in old]==[1,3,4,3,1,1,1]
    assert [p['id'] for p in old]==[p['id'] for p in new]
    assert sum(len(p['cases']) for p in old)==14
    for a,b in zip(old,new):
        for x,y in zip(a['cases'],b['cases']):
            assert x['expected']==y['expected'] and x['requires_frames']==y['requires_frames']
            assert x['prompt']!=y['prompt']
            assert not re.search(r'\b(?:raw|derived|math|formula):|export_project|plot_components|fetch_observatory_data|get_statistics|folder_layout',y['prompt'])


def test_changed_frozen_corpus_stops_instead_of_rewriting_success(tmp_path):
    path=tmp_path/'tests/fixtures/paired_language_v1.json';path.parent.mkdir(parents=True)
    path.write_text('{"pairs":[]}',encoding='utf-8')
    with pytest.raises(ValueError,match='Frozen'):CASES['corpus'](tmp_path)


def archive_bytes(name='agent.py',link=False):
    out=io.BytesIO()
    with tarfile.open(fileobj=out,mode='w') as t:
        item=tarfile.TarInfo(name)
        if link:item.type=tarfile.SYMTYPE;item.linkname='../outside'
        else:item.size=4
        t.addfile(item,None if link else io.BytesIO(b'code'))
    return out.getvalue()


@pytest.mark.parametrize('name,link',[('../outside',False),('/outside',False),('C:/outside',False),('..\\outside',False),('link',True)])
def test_source_archive_rejects_escaping_and_link_members(tmp_path,name,link):
    with pytest.raises(ValueError,match='unsafe'):RUN['extract_archive'](archive_bytes(name,link),tmp_path)
    assert not list(tmp_path.iterdir())


def test_source_archive_preserves_exact_file_bytes_and_manifest(tmp_path):
    hashes=RUN['extract_archive'](archive_bytes('source/agent.py'),tmp_path)
    assert hashes=={'source/agent.py':hashlib.sha256(b'code').hexdigest()}
    assert (tmp_path/'source/agent.py').read_bytes()==b'code'


class Backend:
    def __init__(self,fail=False):self.cache=object();self.reset_count=0;self.arguments=[];self.fail=fail
    def reset(self):self.reset_count+=1
    def set_cache(self,value):self.cache=value
    def create_chat_completion(self,**kwargs):
        assert self.cache is None
        self.arguments.append(copy.deepcopy(kwargs))
        if self.fail:raise ValueError('CONTROLLED FAILURE')
        return {'choices':[{'message':{'content':'CONTROLLED FIXTURE: no data in session.'}}]}


@pytest.mark.parametrize('fail',[False,True])
def test_one_parent_backend_forwards_exact_arguments_and_restores_cache_on_failure(tmp_path,fail):
    backend=Backend(fail);cache=backend.cache
    arguments=dict(messages=[dict(role='user',content='Unmodified fixture prompt')],tools=[],temperature=0.17,max_tokens=31)
    with RUN['model_server'](backend,tmp_path) as server:
        remote=WORKER['RemoteBackend'](server['endpoint'],server['token']);remote.tag='fixture'
        if fail:
            with pytest.raises(RuntimeError,match='CONTROLLED FAILURE'):remote.create_chat_completion(**arguments)
        else:assert remote.create_chat_completion(**arguments)['choices'][0]['message']['content'].startswith('CONTROLLED')
    assert backend.arguments==[arguments] and backend.cache is cache and backend.reset_count==2
    log=json.loads(next(tmp_path.glob('*.json')).read_text(encoding='utf-8'))
    assert log['cache_restored'] and log['status']==('ERROR' if fail else 'RETURNED')


def test_model_rpc_rejects_anonymous_and_non_chat_operations(tmp_path):
    backend=Backend()
    with RUN['model_server'](backend,tmp_path) as server:
        with pytest.raises(HTTPError) as error:
            urlopen(Request(server['endpoint'],data=b'{}'),timeout=5)
        assert error.value.code==403
        req=Request(server['endpoint'],data=json.dumps(dict(arguments={'command':'read_private_file'})).encode(),headers={'Authorization':'Bearer '+server['token']})
        with urlopen(req,timeout=5) as response:assert 'error' in json.load(response)
    assert not backend.arguments


def test_wire_evidence_redacts_secrets_without_changing_model_request(tmp_path):
    backend=Backend();secret='PRIVATE_FIXTURE_SECRET'
    with RUN['model_server'](backend,tmp_path,lambda s:s.replace(secret,'[REDACTED]')) as server:
        remote=WORKER['RemoteBackend'](server['endpoint'],server['token'])
        remote.create_chat_completion(messages=[dict(role='user',content=secret)],tools=[])
    assert backend.arguments[0]['messages'][0]['content']==secret
    assert secret not in next(tmp_path.glob('*.json')).read_text(encoding='utf-8')


def test_blocked_setup_is_not_an_independent_layout_failure_or_pass():
    card=CASES['plan']('original')[2]['cases'][1]
    verdict=CASES['assess'](card,dict(execution_status='BLOCKED_INPUT',missing_inputs=['raw:bou:2024-09-10']),{})
    assert verdict['status']=='BLOCKED_INPUT' and not verdict['errors']


def test_no_calls_and_invented_numbers_cannot_pass_statistics():
    card=CASES['plan']('natural')[1]['cases'][1]
    row=dict(execution_status='HANDLER_RETURNED',answer='Y median 18301.7 nT',engine_results=[dict(result=dict(ok=True,tool_calls=[]))])
    verdict=CASES['assess'](card,row,{})
    assert verdict['status']=='FAIL' and 'requested statistics not computed from the requested station/day' in verdict['errors']


def test_successful_handler_still_needs_saved_input_and_final_numbers():
    card=CASES['plan']('natural')[1]['cases'][1]
    event=dict(tool='get_statistics',ok=True,resolved_handles=['raw:bou:2024-09-10'],statistics=dict(Y=dict(min=-4,max=0,mean=-2,median=-2,missing=1)),arguments={})
    row=dict(execution_status='HANDLER_RETURNED',answer='готово',engine_results=[dict(result=dict(ok=True,tool_calls=[event]))])
    verdict=CASES['assess'](card,row,{})
    assert verdict['status']=='FAIL' and 'independent reference from saved input absent' in verdict['errors']
    row['answer']='BOU Y: minimum -4, maximum 0, mean -2, median -2, missing 1'
    values=dict(component='Y',station='bou',day='2024-09-10',min=-4,max=0,mean=-2,median=-2,missing=1)
    verdict=CASES['assess'](card,row,dict(statistics_reference=[values]))
    assert verdict['status']=='CHECKED' and verdict['final_prose_review']=='REQUIRED'
    values['median']=99
    assert CASES['assess'](card,row,dict(statistics_reference=[values]))['status']=='FAIL'


def test_recording_does_not_become_release_or_science_pass():
    out=CASES['summarize']([dict(source='accepted',wording='original',phases=[dict(turns=[dict(id='X',check=dict(status='CHECKED'))])])])
    assert out['release']=='NOT_ACCEPTED' and out['stress_300']=='PENDING' and out['full_previous_suites']=='PENDING'
    assert out['science']=='NOT_EVALUATED'


def test_different_actual_inputs_remain_visible_for_causal_review():
    jobs=[dict(source=source,wording='original',phases=[dict(turns=[dict(id='X',input_hashes={'raw:irt:2024-09-10':digest})])]) for source,digest in [('accepted','a'),('failed_native','b')]]
    assert RUN['input_comparison'](jobs)['status']=='DIFFERENT_INPUTS_REVIEW'


@pytest.mark.parametrize('source,revision,pin_name',[('accepted',RUN['BASELINE'],'paired_baseline.tar'),('failed_native',RUN['FAILED_NATIVE'],'paired_native.tar')])
def test_independent_sources_really_import_in_separate_child_processes(tmp_path,source,revision,pin_name):
    # Full frozen source is supplied by verify_offline; normal repo runs use Git archive.
    pin=ROOT/'tests/qa_pins'/pin_name;snapshot=tmp_path/'snapshot'
    if pin.exists():
        snapshot.mkdir();hashes=RUN['extract_archive'](pin.read_bytes(),snapshot)
    else:hashes=RUN['extract_snapshot'](ROOT,revision,snapshot)
    backend=Backend();output=tmp_path/'output';cache=backend.cache
    with RUN['model_server'](backend,tmp_path/'rpc') as server:
        job=dict(source=source,wording='original',revision=revision,snapshot=str(snapshot),output=str(output),
            endpoint=server['endpoint'],model=dict(temperature=0.17,max_tokens=31,n_ctx=16384),source_sha256=hashes,
            criteria=str(ROOT/'tools/paired_language_cases.py'),archive_checker=str(ROOT/'tools/run_native_acceptance.py'),
            plan=[dict(id='fixture',cases=[dict(id='FIXTURE',prompt='Please answer with one sentence.',historical=dict(case_id='HISTORICAL',line_start=1,prompt='OLD PROMPT',answer='NEVER_SEND_HISTORICAL_ANSWER_TO_MODEL'),expected=dict(kind='missing'))])],
            scope='CONTROLLED TEST FIXTURE; NOT QWEN OR LIVE ACCEPTANCE')
        result=RUN['launch_worker'](job,tmp_path/'job.json',server['token'],lambda s:s)
    assert result['status']=='RECORDED' and result['process_exit_code']==0 and not result['source_files_changed']
    assert result['revision']==revision and backend.cache is cache and len(backend.arguments)==1
    assert result['phases'][0]['turns'][0]['answer'].startswith('CONTROLLED FIXTURE')
    assert 'NEVER_SEND_HISTORICAL_ANSWER_TO_MODEL' not in json.dumps(backend.arguments)


@pytest.mark.parametrize('wrong_values,wrong_day',[(False,False),(True,False),(False,True)])
def test_actual_chart_data_and_time_are_checked_not_just_trace_names(tmp_path,wrong_values,wrong_day):
    import pandas as pd
    import plotly.graph_objects as go
    import agent_core as ac,project_store as ps,gradio_app as ga
    frame=pd.DataFrame(dict(timestamp=pd.date_range('2024-09-10',periods=3,freq='min',tz='UTC'),X=[10.,20.,30.]))
    store=ac.FrameStore(workspace=ps.Workspace(root=tmp_path/'projects'));store.put('raw:bou:2024-09-10',frame)
    times=frame.timestamp+pd.Timedelta(days=int(wrong_day));values=frame.X+int(wrong_values)
    path=tmp_path/'fixture.html';go.Figure(go.Scatter(x=times,y=values,name='X')).write_html(path,include_plotlyjs='cdn')
    card=dict(expected=dict(kind='chart',station='bou',day='2024-09-10',components=['X']))
    result=dict(tool_calls=[dict(ok=True,tool='plot_components',plot=str(path))])
    artifacts=WORKER['inspect_artifacts'](card,result,store,ga,lambda *a:None)
    chart=artifacts['charts'][0]
    assert chart['valid'] and chart['source_matches']==(not wrong_values and not wrong_day)
    assert chart['days']==['2024-09-11' if wrong_day else '2024-09-10']


def test_missing_entire_worker_cannot_look_like_complete_comparison():
    report=CASES['summarize']([])
    assert report['status']=='INCOMPLETE_COMPARISON' and len(report['missing_jobs'])==4


def test_mlt_without_requested_grouping_is_incomplete_even_when_both_values_present():
    card=CASES['plan']('natural')[-2]['cases'][0]
    row=dict(execution_status='HANDLER_RETURNED',answer='IRT 18.9387 BOU 4.5842 ABG 16.8935',engine_results=[dict(result=dict(ok=True,tool_calls=[]))])
    assert CASES['assess'](card,row,{})['status']=='FAIL'


@pytest.mark.parametrize('newline',[b'\n',b'\r\n'])
def test_frozen_corpus_is_identical_on_windows_and_kaggle(tmp_path,newline):
    data=(ROOT/'tests/fixtures/paired_language_v1.json').read_bytes().replace(b'\r\n',b'\n')
    path=tmp_path/'tests/fixtures/paired_language_v1.json';path.parent.mkdir(parents=True)
    path.write_bytes(data.replace(b'\n',newline))
    assert CASES['corpus'](tmp_path)==CASES['corpus']()


@pytest.mark.parametrize('answer',['IRT 18.9387 h','IRT 18.94 h','IRT 18:56','IRT 18:56 UTC-independent MLT'])
def test_valid_mlt_display_formats_are_not_misclassified_as_language_failure(answer):
    assert CASES['mlt_present'](18.9387,answer)


def test_wrong_mlt_value_is_not_accepted_as_rounding():
    assert not CASES['mlt_present'](18.9387,'IRT 8.94 h or 08:56')


def test_evidence_bundle_contains_real_files_and_excludes_snapshot_sources(tmp_path):
    import hashlib
    import zipfile
    import json
    import runpy
    module=runpy.run_path(str(Path(__file__).parent/'tools/run_paired_language_review.py'))
    directory=tmp_path/'run';directory.mkdir()
    (directory/'report.json').write_text('{}',encoding='utf-8')
    (directory/'chart.html').write_text('ACTUAL CHART FIXTURE',encoding='utf-8')
    (directory/'result.zip').write_bytes(b'ACTUAL EXPORT FIXTURE')
    (directory/'sources').mkdir()
    (directory/'sources'/'old.log').write_text('DO NOT INCLUDE',encoding='utf-8')
    archive=tmp_path/'evidence.zip'
    module['bundle_evidence'](directory,archive)
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())=={'report.json','chart.html','result.zip','evidence_files.json'}
        manifest=json.loads(z.read('evidence_files.json'))
        assert manifest['result.zip']==hashlib.sha256(b'ACTUAL EXPORT FIXTURE').hexdigest()
        assert z.read('chart.html')==b'ACTUAL CHART FIXTURE'


def test_candidate_child_really_uses_constrained_routing_before_executor(tmp_path):
    class RoutedBackend(Backend):
        def create_chat_completion(self,**kwargs):
            assert self.cache is None
            self.arguments.append(copy.deepcopy(kwargs))
            if kwargs.get('tool_choice'):
                message={'content':'','tool_calls':[{'function':{'name':'plan_request','arguments':{'tools':[],'action':'plan','outputs':['text']}}}]}
            else:message={'content':'CONTROLLED FIXTURE: research plan, no execution.'}
            return {'choices':[{'message':message}]}
    backend=RoutedBackend();cache=backend.cache
    import agent_core as ac
    hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in ROOT.glob('*.py')}
    with RUN['model_server'](backend,tmp_path/'rpc') as server:
        job=dict(source='candidate',wording='original',revision='0'*40,snapshot=str(ROOT),
            output=str(tmp_path/'output'),endpoint=server['endpoint'],
            model=dict(temperature=0.17,max_tokens=31,n_ctx=16384),source_sha256=hashes,
            criteria=str(ROOT/'tools/paired_language_cases.py'),archive_checker=str(ROOT/'tools/run_native_acceptance.py'),
            plan=[dict(id='fixture',cases=[dict(id='FIXTURE',prompt='Предложи план без вычислений.',expected=dict(kind='missing'))])],
            scope='CONTROLLED CURRENT-SOURCE WIRE TEST; NOT LIVE QWEN ACCEPTANCE')
        result=RUN['launch_worker'](job,tmp_path/'job.json',server['token'],lambda s:s)
    assert result['status']=='RECORDED' and not result['source_files_changed']
    assert len(backend.arguments)==2
    assert 'tool_choice' in backend.arguments[0] and 'tools' in backend.arguments[1]
    assert 'response_format' not in backend.arguments[0]
    assert result['phases'][0]['turns'][0]['answer'].startswith('CONTROLLED FIXTURE')
    assert backend.cache is cache


def test_candidate_summary_uses_distinct_labels_without_claiming_acceptance():
    jobs=[dict(source=s,wording=w,status='RECORDED',phases=[dict(turns=[
        dict(id=str(i),check=dict(status='CHECKED')) for i in range(14)])])
        for s in ('accepted','candidate') for w in ('original','natural')]
    result=CASES['summarize'](jobs)
    assert result['status']=='RECORDED_FOR_COMPARISON' and not result['missing_jobs']
    assert 'candidate/original' in result['counts'] and result['release']=='NOT_ACCEPTED'


def test_compact_console_preserves_all_wire_inputs_answers_and_full_file_log(tmp_path,capsys):
    hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')}
    requests=[];answers=[];sizes={}
    for compact in (False,True):
        capsys.readouterr();backend=Backend();output=tmp_path/str(compact)
        with RUN['model_server'](backend,tmp_path/('rpc_'+str(compact)),verbose=not compact) as server:
            job=dict(source='candidate',wording='original',revision='0'*40,snapshot=str(ROOT),output=str(output),
                endpoint=server['endpoint'],model=dict(temperature=.17,max_tokens=31,n_ctx=16384),source_sha256=hashes,
                criteria=str(ROOT/'tools/paired_language_cases.py'),archive_checker=str(ROOT/'tools/run_native_acceptance.py'),
                plan=[dict(id='fixture',cases=[dict(id='FIXTURE',prompt='What does H mean? No execution.',expected=dict(kind='missing'))])],
                scope='CONTROLLED OUTPUT TEST, NO LIVE QWEN ACCEPTANCE')
            result=RUN['launch_worker'](job,tmp_path/('job_'+str(compact)+'.json'),server['token'],lambda s:s,compact=compact)
        captured=capsys.readouterr().out;sizes[compact]=len(captured)
        full=(output/'console.log').read_text(encoding='utf-8')
        assert '[web]' in full and 'FINAL FIXTURE' in full and 'CHECK FIXTURE' in full
        assert 'CHECK FIXTURE' in captured
        if compact:assert '[web]' not in captured and 'FINAL FIXTURE' not in captured and '[MODEL]' not in captured
        requests.append(backend.arguments);answers.append(result['phases'][0]['turns'][0]['answer'])
    assert requests[0]==requests[1] and answers[0]==answers[1] and sizes[True]<sizes[False]
