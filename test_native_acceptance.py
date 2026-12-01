"""Acceptance harness controls use real Plotly/ZIP artifacts, labelled fixtures."""
from pathlib import Path
import json
import runpy
import zipfile
import plotly.graph_objects as go
import pytest

ROOT=Path(__file__).parent
RUN=runpy.run_path(str(ROOT/'tools/run_native_acceptance.py'))


def test_existing_prompts_and_assertions_are_preserved():
    old=runpy.run_path(str(ROOT/'tools/run_language_acceptance.py'))['build_plan']()
    new=RUN['build_plan'](ROOT)
    assert new[:len(old)]==old
    assert sum(len(p['cases']) for p in new)==20
    holdout={c['id']:c['prompt'] for c in json.loads((ROOT/'tests/fixtures/planner_holdout_20261130.json').read_text(encoding='utf-8'))['cases']}
    current={c['id']:c['prompt'] for p in new for c in p['cases']}
    assert all(current[name]==holdout[name] for name in ('NEW-SUMMARY','NEW-BASELINE','NEW-MLT'))


def archive(tmp_path,nested=False,wrong=False,empty_extra=False):
    triples=([('1','irt','2024-09-10','X'),('2','irt','2024-09-10','Y'),('3','irt','2024-09-10','Z')] if not nested else
             [('Обзор','irt','2024-09-10','X'),('Обзор','bou','2024-09-11','X'),
              ('Обзор/Детали','bou','2024-09-10','X'),('Обзор/Детали/Второй день','irt','2024-09-11','X')])
    path=tmp_path/'fixture.zip';sources={};folders={}
    with zipfile.ZipFile(path,'w') as bundle:
        bundle.writestr('manifest.json','{"source":"UNIT TEST FIXTURE"}')
        if empty_extra:bundle.writestr('unrequested/',b'')
        for i,(directory,station,day,component) in enumerate(triples):
            if wrong and i==1:day='2024-09-10'
            member=directory+'/'+str(i)+'.html';source=station+'/'+day+'/'+str(i)+'.html'
            sources[member]=source;folders.setdefault(directory,[]).append(source)
            figure=go.Figure(go.Scatter(x=[day+'T00:00:00Z'],y=[1.],name=component))
            bundle.writestr(member,figure.to_html(include_plotlyjs='cdn'))
    return dict(tool_calls=[dict(ok=True,tool='export_project',arguments=dict(folders=folders),export_result=dict(path=str(path),source_files=sources))])


@pytest.mark.parametrize('nested',[False,True])
def test_actual_archive_bytes_paths_traces_and_times_are_inspected(tmp_path,nested):
    errors,details=RUN['archive_check'](archive(tmp_path,nested),nested)
    assert not errors,errors
    assert len(details['graphs'])==(4 if nested else 3)


def test_duplicated_bou_day_and_extra_empty_user_directory_cannot_pass(tmp_path):
    errors,_=RUN['archive_check'](archive(tmp_path,nested=True,wrong=True),True)
    assert 'wrong station/day/component or direct directory placement' in errors
    errors,_=RUN['archive_check'](archive(tmp_path,empty_extra=True),False)
    assert 'unexpected user top-level folders' in errors



def real_export(tmp_path,nested,include_index=True):
    import pandas as pd
    import project_store as ps
    root=tmp_path/'projects';workspace=ps.Workspace(root=root)
    name='qa_zip_nested' if nested else 'qa_zip_123';assert workspace.create(name)['ok']
    targets=([('1','irt','2024-09-10','X'),('2','irt','2024-09-10','Y'),('3','irt','2024-09-10','Z')] if not nested else
             [('Обзор','irt','2024-09-10','X'),('Обзор','bou','2024-09-11','X'),('Обзор/Детали','bou','2024-09-10','X'),('Обзор/Детали/Второй день','irt','2024-09-11','X')])
    folders={}
    for number,(directory,station,day,component) in enumerate(targets):
        frame=pd.DataFrame(dict(timestamp=pd.date_range(day,periods=3,freq='min',tz='UTC'),X=[1.,2.,3.],Y=[4.,5.,6.],Z=[7.,8.,9.]))
        assert workspace.save(station,day,frame)['ok']
        path=tmp_path/(str(number)+'.html')
        go.Figure(go.Scatter(x=frame.timestamp,y=frame[component],name=component)).write_html(path,include_plotlyjs='cdn')
        written=workspace.save_chart(path,['raw:'+station+':'+day],metadata=dict(components=[component]))
        assert len(written)==1
        relative=Path(written[0]).relative_to(ps.project_dir(name,root)).as_posix()
        folders.setdefault(directory,[]).append(relative)
    payload=ps.export_project(name,root=root,exports=tmp_path/'exports',archive_name=name+'.zip',folders=folders,folder_layout='direct',include_index=include_index)
    assert payload['ok']
    return dict(tool_calls=[dict(ok=True,tool='export_project',arguments=dict(folders=folders),export_result=payload)])


@pytest.mark.parametrize('nested',[False,True])
@pytest.mark.parametrize('include_index',[False,True])
def test_validator_is_calibrated_against_real_export_engine_defaults(tmp_path,nested,include_index):
    result=real_export(tmp_path,nested,include_index)
    errors,details=RUN['archive_check'](result,nested)
    assert not errors,errors
    assert len(details['graphs'])==(4 if nested else 3)
    assert details['service_html']==(['index.html'] if include_index else [])


def test_extra_graph_cannot_hide_behind_declared_service_index(tmp_path):
    result=real_export(tmp_path,False,include_index=False)
    path=result['tool_calls'][0]['export_result']['path']
    # Declaring a service index does not excuse a fourth scientific graph.
    with zipfile.ZipFile(path,'a') as bundle:
        bundle.writestr('index.html',go.Figure(go.Scatter(x=['2024-09-10'],y=[1.],name='X')).to_html(include_plotlyjs='cdn'))
        original=json.loads(bundle.read('export_manifest.json'))
    # Rebuild metadata without duplicate ZIP members.
    replacement=tmp_path/'extra.zip'
    with zipfile.ZipFile(path) as old,zipfile.ZipFile(replacement,'w') as new:
        for item in old.infolist():
            if item.filename!='export_manifest.json':new.writestr(item,old.read(item))
        original['index']={'html':'index.html','csv':'index.csv'}
        new.writestr('export_manifest.json',json.dumps(original))
    result['tool_calls'][0]['export_result']['path']=str(replacement)
    errors,_=RUN['archive_check'](result,False)
    assert 'declared service index contains an extra graph' in errors
    assert 'wrong number of HTML members' in errors
