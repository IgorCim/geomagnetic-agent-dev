"""Saved-input discovery never infers, overwrites evidence or extracts source trees."""
import hashlib,json,runpy,zipfile
from pathlib import Path
import pytest
ROOT=Path(__file__).parent
FIND=runpy.run_path(str(ROOT/'tools/recover_selection_inputs.py'))
FIXTURE=runpy.run_path(str(ROOT/'test_selection_transport_probe.py'))
PROBE=FIXTURE['PROBE']


def saved(tmp_path):
    root=FIXTURE['saved_run'](tmp_path)
    (root/'report.json').write_text(json.dumps({'source_snapshots':{'candidate':{'revision':FIND['REVISION']}}}),encoding='utf-8')
    return root


def bundle(path,root,prefix='',damage=False):
    data={p.relative_to(root).as_posix():p.read_bytes() for p in root.rglob('*.json')}
    checks={n:hashlib.sha256(b).hexdigest() for n,b in data.items()}
    if damage:checks['report.json']='0'*64
    with zipfile.ZipFile(path,'w') as archive:
        for name,raw in data.items():archive.writestr(prefix+name,raw)
        archive.writestr(prefix+'evidence_files.json',json.dumps(checks))
        archive.writestr(prefix+'sources/untrusted.py','raise RuntimeError("never extract or execute")')
        archive.writestr(prefix+'runs/extra.html','unnecessary chart for selection-only probe')
    return path


def find(roots,out,hints=()):return FIND['find_inputs'](roots,out,PROBE['load_cases'],hints)


def test_finds_run_when_stale_hint_and_another_checkout_path_are_used(tmp_path):
    root=saved(tmp_path/'new-checkout')
    hashes={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*.json')}
    result=find([tmp_path],tmp_path/'recovered',[tmp_path/'lost-run'])
    assert result['status']=='FOUND' and result['selected']['path']==str(root.resolve())
    assert not (tmp_path/'recovered').exists()
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==sha for p,sha in hashes.items())


@pytest.mark.parametrize('prefix',['','wrapper/'])
def test_recovers_exact_inputs_from_zip_without_source_or_chart_extraction(tmp_path,prefix):
    root=saved(tmp_path/'source');archive=bundle(tmp_path/'paired_language_demo.zip',root,prefix)
    before=hashlib.sha256(archive.read_bytes()).hexdigest()
    result=find([],tmp_path/'recovered',[archive])
    recovered=Path(result['selected']['path'])
    assert result['status']=='FOUND' and result['selected']['kind']=='zip'
    assert PROBE['load_cases'](recovered)==PROBE['load_cases'](root)
    assert not (recovered/'sources').exists() and not list(recovered.rglob('*.html'))
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==before


def test_wrong_revision_and_incomplete_inputs_do_not_become_a_success(tmp_path):
    first=saved(tmp_path/'wrong');p=first/'report.json';p.write_text('{}',encoding='utf-8')
    second=saved(tmp_path/'incomplete');next((second/'model_calls').glob('*.json')).unlink()
    result=find([tmp_path],tmp_path/'recovered')
    assert result['status']=='NOT_FOUND' and len(result['diagnostics'])==2


def test_checksum_mismatch_is_rejected_before_restore(tmp_path):
    root=saved(tmp_path/'source');archive=bundle(tmp_path/'paired_language_bad.zip',root,damage=True)
    result=find([],tmp_path/'recovered',[archive])
    assert result['status']=='NOT_FOUND' and 'checksum mismatch' in result['diagnostics'][0]['error']
    assert not (tmp_path/'recovered').exists()


def test_two_different_runs_require_explicit_selection(tmp_path):
    first=saved(tmp_path/'first');second=saved(tmp_path/'second')
    p=next((second/'model_calls').glob('*.json'));row=json.loads(p.read_text(encoding='utf-8'))
    row['request']['messages'][1]['content']+=' DIFFERENT';p.write_text(json.dumps(row),encoding='utf-8')
    result=find([tmp_path],tmp_path/'recovered')
    assert result['status']=='AMBIGUOUS' and len(result['matches'])==2
    chosen=find([tmp_path],tmp_path/'recovered',[second])
    assert chosen['status']=='FOUND' and chosen['selected']['path']==str(second.resolve())


@pytest.mark.parametrize('name',['model_calls/C:stream.json','model_calls/..\\escape.json'])
def test_zip_paths_cannot_write_outside_new_evidence_folder(tmp_path,name):
    root=saved(tmp_path/'source');archive=bundle(tmp_path/'paired_language_unsafe.zip',root)
    with zipfile.ZipFile(archive,'a') as z:z.writestr(name,'{}')
    result=find([],tmp_path/'recovered',[archive])
    assert result['status']=='NOT_FOUND' and not (tmp_path/'escape.json').exists()
    assert not (tmp_path/'recovered').exists()


def test_no_saved_inputs_returns_explanation_without_creating_files(tmp_path):
    result=find([tmp_path],tmp_path/'recovered')
    assert result['status']=='NOT_FOUND' and 'console text' in result['message']
    assert not (tmp_path/'recovered').exists()
