import hashlib,json,zipfile
from pathlib import Path
import pytest
from tools.analyze_paired_zip import analyze,copy_with_review


def bundle(path,*,status='CHECKED',missing=False,bad_hash=False):
    jobs=[]
    for source in ('accepted','candidate'):
        for wording in ('original','natural'):
            if missing and source=='candidate' and wording=='natural':continue
            jobs.append({'source':source,'wording':wording,'phases':[{'turns':[
                {'id':'SETUP','role':'setup','check':{'status':'FAIL'}},
                {'id':'T1','role':'target','answer':'Результат получен.','check':{'status':status},'engine_results':[{'result':{'tool_calls':[{'tool':'x','ok':False,'error':'retry'},{'tool':'x','ok':True}]}}]}]}]})
    data=json.dumps({'selected_pairs':['T1'],'jobs':jobs}).encode()
    with zipfile.ZipFile(path,'w') as z:
        z.writestr('report.json',data)
        z.writestr('evidence_files.json',json.dumps({'report.json':'bad' if bad_hash else hashlib.sha256(data).hexdigest()}))


def test_reads_answers_preserves_source_and_never_grants_pass(tmp_path):
    p=tmp_path/'run.zip';bundle(p);before=p.read_bytes()
    result=copy_with_review(p,tmp_path/'delivery.zip')
    s=result['summary'];assert s['model_calls']==0 and s['acceptance']=='NOT_GRANTED'
    assert len(s['targets'])==4 and not s['issues'] and s['report_hash_verified']
    assert s['targets'][0]['intermediate_errors'] and p.read_bytes()==before
    with zipfile.ZipFile(tmp_path/'delivery.zip') as z:assert 'auto_review/summary.json' in z.namelist()


def test_incomplete_arm_not_reported_as_success(tmp_path):
    p=tmp_path/'run.zip';bundle(p,missing=True)
    assert analyze(p,display=False)['summary']['issues']


def test_failed_target_is_retained(tmp_path):
    p=tmp_path/'run.zip';bundle(p,status='FAIL')
    review=analyze(p,display=False)
    assert len(review['summary']['issues'])==4
    assert 'ДИАГНОСТИКА НЕПРОШЕДШИХ ЗАДАНИЙ' in review['text']
    assert 'retry' in review['text']


def test_wrong_hash_refuses_analysis(tmp_path):
    p=tmp_path/'run.zip';bundle(p,bad_hash=True)
    with pytest.raises(ValueError,match='hash mismatch'):analyze(p,display=False)


def test_original_cannot_be_overwritten(tmp_path):
    p=tmp_path/'run.zip';bundle(p)
    with pytest.raises(ValueError):copy_with_review(p,p)

def reuse_block():
    import ast
    source=Path('tools/kaggle_single_executor_review.py').read_text(encoding='utf-8-sig')
    tree=ast.parse(source)
    start=next(i for i,n in enumerate(tree.body) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='qa_existing')
    return compile(ast.Module(body=tree.body[start:start+2],type_ignores=[]),'launcher_reuse','exec')


def test_launcher_reuses_saved_run_without_model(tmp_path):
    p=tmp_path/'saved.zip'
    with zipfile.ZipFile(p,'w') as z:z.writestr('report.json',json.dumps({'source_snapshots':{'candidate':{'revision':'pinned'}},'selected_pairs':['TOOL-09','TOOL-14']}))
    env={'qa_pair_result':{'archive':str(p)},'Path':Path,'json':json,'REVISION':'pinned'}
    # No brain/runpy/executor is provided: any attempt to rerun must fail.
    exec(reuse_block(),env)
    assert env['qa_pair_result']['archive']==str(p)


def test_missing_saved_run_never_silently_reexecutes(tmp_path):
    env={'qa_pair_result':{'archive':str(tmp_path/'missing.zip')},'Path':Path,'json':json,'REVISION':'pinned'}
    with pytest.raises(FileNotFoundError):exec(reuse_block(),env)


def test_wrong_candidate_saved_run_is_not_substituted(tmp_path):
    p=tmp_path/'saved.zip'
    with zipfile.ZipFile(p,'w') as z:z.writestr('report.json',json.dumps({'source_snapshots':{'candidate':{'revision':'other'}},'selected_pairs':['TOOL-09','TOOL-14']}))
    env={'qa_pair_result':{'archive':str(p)},'Path':Path,'json':json,'REVISION':'pinned'}
    with pytest.raises(ValueError):exec(reuse_block(),env)
