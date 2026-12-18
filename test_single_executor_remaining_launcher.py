"""Launcher controls: corpus and candidate unchanged; previous evidence preserved."""
import ast,json,hashlib,subprocess,zipfile
from pathlib import Path
import pytest
ROOT=Path(__file__).parent
SCRIPT=ROOT/'tools/kaggle_single_executor_remaining_review.py'


def tree():return ast.parse(SCRIPT.read_text(encoding='utf-8-sig'))


def constants():
    return {n.targets[0].id:ast.literal_eval(n.value) for n in tree().body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('REVISION','FILES')}


def selected():
    calls=[n for n in ast.walk(tree()) if isinstance(n,ast.Call)]
    return next(ast.literal_eval(k.value) for c in calls for k in c.keywords if k.arg=='only_pairs')


def test_remaining_pairs_complete_frozen_corpus_without_repeating_first_two():
    corpus=json.loads((ROOT/'tests/fixtures/testing_md_triplets_v2.json').read_text(encoding='utf-8'))
    ids=selected();assert len(ids)==len(set(ids))==6
    assert set(ids).isdisjoint({'TOOL-09','TOOL-14'})
    assert set(ids)|{'TOOL-09','TOOL-14'}=={p['id'] for p in corpus['pairs']}
    assert 4*sum(1+len(p['setup']) for p in corpus['pairs'] if p['id'] in ids)==56
    assert constants()['REVISION']=='0521b29c9246da954a6bf21d7ab1df02b4f551f0'


def test_same_verified_components_as_successful_small_run():
    old=ast.parse((ROOT/'tools/kaggle_single_executor_review.py').read_text(encoding='utf-8-sig'))
    oldfiles=next(ast.literal_eval(n.value) for n in old.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='FILES')
    assert constants()['FILES']==oldfiles


def reuse_code():
    nodes=tree().body
    start=next(i for i,n in enumerate(nodes) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='qa_remaining_existing')
    return compile(ast.Module(body=nodes[start:start+2],type_ignores=[]),'reuse_remaining','exec')


def test_previous_small_result_cannot_be_overwritten_or_substituted(tmp_path):
    previous={'archive':'previous-small.zip'}
    class Runner:
        @staticmethod
        def run_path(path):
            return {'run':lambda *a,**kw:{'archive':'new-remaining.zip','pairs':kw['only_pairs']}}
    env={'qa_pair_result':previous,'Path':Path,'runpy':Runner,'qa_components':tmp_path,'qa_repo':tmp_path,'brain':object(),'REVISION':constants()['REVISION']}
    exec(reuse_code(),env)
    assert env['qa_pair_result'] is previous
    assert env['qa_remaining_result']['pairs']==selected()


def test_repeated_remaining_cell_reads_same_archive_without_model(tmp_path):
    archive=tmp_path/'saved.zip'
    with zipfile.ZipFile(archive,'w') as z:z.writestr('report.json',json.dumps({'source_snapshots':{'candidate':{'revision':constants()['REVISION']}},'selected_pairs':selected()}))
    env={'qa_remaining_result':{'archive':str(archive)},'Path':Path,'json':json,'REVISION':constants()['REVISION']}
    # No brain or runpy available: rerunning inference would fail this test.
    exec(reuse_code(),env)
    assert env['qa_remaining_result']['archive']==str(archive)
