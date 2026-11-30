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
