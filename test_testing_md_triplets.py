"""Historical triplets and evidence-only corrections, not a model quality claim."""
from pathlib import Path
import hashlib,json,re,runpy
import pytest
ROOT=Path(__file__).parent
CASES=runpy.run_path(str(ROOT/'tools/testing_md_cases.py'))
BASE=runpy.run_path(str(ROOT/'tools/paired_language_cases.py'))


def test_every_target_and_setup_quotes_the_real_testing_md_card():
    blob=(ROOT/'docs/TESTING.md').read_bytes().replace(b'\r\n',b'\n');doc=blob.decode('utf-8-sig')
    corpus=CASES['corpus']();assert hashlib.sha256(blob).hexdigest()==corpus['source_sha256']
    for pair in corpus['pairs']:
        for old in [pair['historical'],*pair['setup']]:
            header='['+old['case_id']+'] ЗАПРОС:\n';start=doc.index(header)+len(header)
            tail=doc[start:];end=re.search(r'^\[[^\n]+\] ЗАПРОС:\n',tail,re.M)
            block=tail[:end.start()] if end else tail
            assert block.split('\n[web]',1)[0].strip()==old['prompt']
            assert block.split('ОТВЕТ:',1)[1].split('ЖУРНАЛ ИНСТРУМЕНТОВ:',1)[0].strip()==old['answer']
            assert old['tool_log'] and old['source_sha256']==corpus['source_sha256']
            assert hashlib.sha256(block.encode()).hexdigest()==old['record_sha256']
        assert pair['original']==pair['historical']['prompt']


def test_only_target_wording_changes_not_history_setup_or_result_criteria():
    first,second=CASES['plan']('original'),CASES['plan']('natural')
    assert len(first)==8
    for a,b in zip(first,second):
        assert a['cases'][:-1]==b['cases'][:-1]
        x,y=a['cases'][-1],b['cases'][-1]
        assert x['historical']==y['historical'] and x['expected']==y['expected'] and x['requires_frames']==y['requires_frames']
        assert x['prompt']==x['historical']['prompt'] and x['prompt']!=y['prompt']
        assert not re.search(r'raw:|derived:|get_statistics|fetch_observatory_data|plot_components|export_project|bin_hours',y['prompt'])
        assert x['historical']['answer'] not in y['prompt']


@pytest.mark.parametrize('answer',['Подтверждённых результатов для этого запроса нет.','Запрос выполнен не полностью. Не выполнено: получить статистику.'])
def test_generic_lack_of_results_is_not_a_missing_table_explanation(answer):
    card=dict(expected=dict(kind='missing',reuse=True))
    verdict=BASE['assess'](card,dict(execution_status='HANDLER_RETURNED',answer=answer,engine_results=[]),{})
    assert verdict['status']=='FAIL'


@pytest.mark.parametrize('answer',['unknown_frame: таблица raw:zzz:1900-01-01 отсутствует.','Данных этой станции в текущем чате нет.','В этой сессии нет загруженной таблицы.'])
def test_actual_missing_table_reason_is_accepted(answer):
    verdict=BASE['assess'](dict(expected=dict(kind='missing')),dict(execution_status='HANDLER_RETURNED',answer=answer,engine_results=[]),{})
    assert verdict['status']=='CHECKED'


def test_declared_service_index_is_checked_on_real_exports_before_reassessment(tmp_path,monkeypatch):
    import agent_core as ac
    previous=runpy.run_path(str(ROOT/'test_native_acceptance.py'))
    result=previous['real_export'](tmp_path,False,True)
    actual_members=list(result['tool_calls'][0]['export_result']['source_files'])
    directory=tmp_path/'saved';directory.mkdir()
    row=dict(id='ZIP-123',execution_status='HANDLER_RETURNED',answer='qa_zip_123.zip '+', '.join(actual_members),
             engine_results=[dict(result=dict(ok=True,tool_calls=result['tool_calls']))],artifacts={},check=dict(status='FAIL',errors=['wrong number of HTML members']))
    original=dict(protocol='paired-language-v1',jobs=[dict(source='accepted',wording='original',status='RECORDED',phases=[dict(id='zip123',turns=[row])])])
    path=directory/'report.json';path.write_text(json.dumps(original),encoding='utf-8');before=path.read_bytes()
    def forbidden(*args,**kwargs):pytest.fail('Reassessment attempted agent inference')
    monkeypatch.setattr(ac,'run_agent',forbidden)
    reassess=runpy.run_path(str(ROOT/'tools/reassess_paired_review.py'))['reassess']
    out=reassess(directory);checked=out['report']['changes'][0]
    assert checked['before']['status']=='FAIL' and checked['after']['status']=='CHECKED'
    assert out['report']['model_calls']==0 and path.read_bytes()==before
    assert checked['artifact_details']['service_html']==['index.html']
    updated=out['report']['jobs'][0]['phases'][0]['turns'][0]
    assert updated['historical_link']['status']=='NO_EXACT_TESTING_MD_CARD'


def test_regular_project_export_is_not_graded_as_the_three_folder_video_task(tmp_path):
    import pandas as pd,project_store as ps
    import plotly.graph_objects as go
    workspace=ps.Workspace(root=tmp_path/'projects');assert workspace.create('qa_tools_round2')['ok']
    for station in ('irt','bou'):
        frame=pd.DataFrame(dict(timestamp=pd.date_range('2024-09-10',periods=3,freq='min',tz='UTC'),X=[1.,2.,3.],Y=[4.,5.,6.],Z=[7.,8.,9.]))
        assert workspace.save(station,'2024-09-10',frame)['ok']
    path=tmp_path/'H.html';go.Figure(go.Scatter(x=frame.timestamp,y=[4.1,5.3,6.7],name='H')).write_html(path,include_plotlyjs='cdn')
    assert workspace.save_chart(path,['raw:irt:2024-09-10'])
    result=ps.export_project('qa_tools_round2',root=workspace.root,exports=tmp_path/'exports',archive_name='qa_report.zip',folders={'Stations':['irt','bou']},sort_by=['date','station'])
    assert result['ok']
    expected=next(p['expected'] for p in CASES['corpus']()['pairs'] if p['id']=='TOOL-05')
    errors,details=CASES['inspect_project_archive'](dict(tool_calls=[dict(ok=True,tool='export_project',export_result=result)]),expected)
    assert not errors,errors
    assert details['graphs']


def test_focused_pairs_keep_the_same_questions_preparation_and_conservative_scope():
    import runpy
    from pathlib import Path
    module=runpy.run_path(str(Path(__file__).parent/'tools/testing_md_cases.py'))
    selected=['TOOL-05','TOOL-18','CONTEXT-19'];jobs=[]
    for source in ('accepted','candidate'):
        for wording in ('original','natural'):
            plan=[p for p in module['plan'](wording) if p['id'] in {c.lower() for c in selected}]
            assert sum(len(p['cases']) for p in plan)==9
            phases=[{'id':p['id'],'turns':[{'id':c['id'],'role':c['role'],'check':{'status':'CHECKED'}} for c in p['cases']]} for p in plan]
            jobs.append({'source':source,'wording':wording,'status':'RECORDED','phases':phases})
    result=module['summarize'](jobs,only_ids=selected)
    assert result['status']=='RECORDED_FOCUSED_COMPARISON' and set(result['matrix'])==set(selected)
    assert result['full_triplet_comparison']=='PENDING' and result['release']=='NOT_ACCEPTED'
    assert all(row['total']==3 for row in result['counts'].values())
