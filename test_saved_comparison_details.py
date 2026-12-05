"""Read-only diagnosis controls, not language-model acceptance."""
import copy
import hashlib
import io
import json
from pathlib import Path
import runpy
import zipfile
import pytest

READER=runpy.run_path(str(Path(__file__).parent/'tools/print_candidate_failure_details.py'))


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')


def fixture(root, *, plot=True, filed=True, selected=True):
    revision='a'*40
    report={'source_snapshots':{'candidate':{'revision':revision}},'jobs':[]}
    for source in ('accepted','candidate'):
        for wording in ('original','natural'):
            prefix='runs/'+source+'/'+wording+'/tool-05/'
            calls=[{'tool':'create_project','ok':True,'arguments':{'name':'research'}}]
            if plot:calls.append({'tool':'plot_components','ok':True,'plot':'/old/session/H.html','arguments':{'df_descriptor':'derived:irt:2024-09-10','components':['H']}})
            calls.append({'tool':'export_project','ok':True,'arguments':{'name':'research','archive_name':'report.zip','folders':{'Stations':['irt']},'supermag_logon':'SECRET_DO_NOT_PRINT'},'export_result':{'path':'/old/session/exports/report.zip'}})
            turn={'id':'TOOL-05','engine_results':[{'result':{'ok':True,'request_plan':{'outputs':['archive']},'tool_calls':calls}}]}
            report['jobs'].append({'source':source,'wording':wording,'phases':[{'id':'tool-05','turns':[turn]}]})
            if plot:
                target=root/prefix/'plots/H.html';target.parent.mkdir(parents=True);target.write_text('CHART')
            if filed:
                target=root/prefix/'projects/research/irt/2024-09-10/H.html';target.parent.mkdir(parents=True);target.write_text('CHART')
            target=root/prefix/'exports/report.zip';target.parent.mkdir(parents=True)
            members=['Stations/irt/2024-09-10/raw.csv']+(['Stations/irt/2024-09-10/H.html'] if selected else [])
            with zipfile.ZipFile(target,'w') as archive:
                for member in members:archive.writestr(member,'DATA')
                archive.writestr('export_manifest.json',json.dumps({'project':'research','sort_by':['start_date','station'],'source_files':{n:n.removeprefix('Stations/') for n in members}}))
            feedback={'ok':True,'path':'/old/session/H.html','filed_into_project':['/old/projects/research/irt/2024-09-10/H.html'] if filed else []}
            packet={'tag':'/'.join([source,wording,'tool-05','SETUP-H']), 'request':{'messages':[{'role':'system','content':'DO_NOT_PRINT_SYSTEM_PROMPT'},{'role':'tool','content':json.dumps({'input_provenance':[], 'result':json.dumps(feedback)})}]}}
            write_json(root/'model_calls'/(source+'_'+wording+'.json'),packet)
    write_json(root/'report.json',report)
    return revision


def bundle(root,target):
    hashes={}
    with zipfile.ZipFile(target,'w') as archive:
        for p in sorted(root.rglob('*')):
            if p.is_file():
                relative=p.relative_to(root).as_posix();data=p.read_bytes()
                archive.writestr(relative,data);hashes[relative]=hashlib.sha256(data).hexdigest()
        archive.writestr('evidence_files.json',json.dumps(hashes))


@pytest.mark.parametrize('plot,filed,selected',[(True,True,False),(True,False,False),(False,False,False),(True,True,True)])
def test_directory_and_zip_show_distinct_pipeline_states_without_model_inference(tmp_path,plot,filed,selected):
    root=tmp_path/'run';revision=fixture(root,plot=plot,filed=filed,selected=selected)
    before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
    result=READER['inspect'](root,expected_revision=revision)
    target=tmp_path/'evidence.zip';bundle(root,target)
    zipped=READER['inspect'](target,expected_revision=revision)
    assert result['chains']==zipped['chains'] and len(result['chains'])==4
    for chain in result['chains']:
        assert bool(chain['standalone_html']['total']) is plot
        assert bool(chain['project_html']['total']) is filed
        archived=chain['archives'][0]
        assert archived['present'] and archived['export_manifest.json']['sort_by']==['start_date','station']
        assert any(n.endswith('H.html') for n in archived['members']['items']) is selected
        assert chain['filing_receipts'][0]['payload']['filed_into_project']==(['/old/projects/research/irt/2024-09-10/H.html'] if filed else [])
    assert result['new_model_calls']==0 and zipped['manifest_available']
    assert before=={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in before}
    assert 'SECRET_DO_NOT_PRINT' not in json.dumps(result) and 'DO_NOT_PRINT_SYSTEM_PROMPT' not in json.dumps(result)


def test_wrong_revision_missing_phase_and_missing_project_archive_are_visible(tmp_path):
    revision=fixture(tmp_path)
    with pytest.raises(ValueError,match='another candidate'):READER['inspect'](tmp_path,expected_revision='b'*40)
    with pytest.raises(ValueError,match='absent'):READER['inspect'](tmp_path,phases=['missing'])
    (tmp_path/'runs/candidate/original/tool-05/exports/report.zip').unlink()
    result=READER['inspect'](tmp_path)
    chain=next(c for c in result['chains'] if c['source']=='candidate' and c['wording']=='original')
    assert chain['archives'][0]['present'] is False


def test_manifest_hash_mismatch_is_not_accepted_as_live_evidence(tmp_path):
    root=tmp_path/'run';fixture(root)
    write_json(root/'evidence_files.json',{'report.json':'0'*64})
    with pytest.raises(ValueError,match='SHA256 mismatch'):READER['inspect'](root)


def test_reader_does_not_extract_traversal_or_accept_duplicate_members(tmp_path):
    fixture(tmp_path/'run')
    with READER['Evidence'](tmp_path/'run') as source:
        for name in ('../outside.txt','/etc/passwd','C:/outside','x\\y'):
            with pytest.raises(ValueError,match='Unsafe'):source.read(name)
    target=tmp_path/'duplicate.zip'
    with zipfile.ZipFile(target,'w') as archive:
        archive.writestr('report.json','{}')
        with pytest.warns(UserWarning):archive.writestr('report.json','{}')
    with pytest.raises(ValueError,match='Duplicate'):READER['inspect'](target)


def test_compact_console_never_reprints_model_prompts_or_secrets(tmp_path,capsys):
    fixture(tmp_path)
    READER['run'](tmp_path)
    output=capsys.readouterr().out
    assert len(output)<18000 and output.count('ЦЕПОЧКА ')==4
    assert 'SECRET_DO_NOT_PRINT' not in output and 'DO_NOT_PRINT_SYSTEM_PROMPT' not in output
    assert 'new_model_calls' in output


@pytest.mark.parametrize('value',[{},None,'not JSON',{'input_provenance':[],'result':'truncated JSON {'}])
def test_nonreceipt_feedback_is_not_invented(value):
    assert READER['filing_payload'](value) is None
