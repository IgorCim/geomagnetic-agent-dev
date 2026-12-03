"""Trace-reader controls; no model inference and no production-agent import."""
from pathlib import Path
from contextlib import redirect_stdout
import hashlib,io,json,tempfile,zipfile
ROOT=Path(__file__).resolve().parents[3]
source=(ROOT/'tools/print_completion_candidate_details.py').read_text(encoding='utf-8')
expected='ca2e71153a3c1f95712e6f4c17ba1ddfc1d3449a'
checks=[]
with tempfile.TemporaryDirectory(prefix='geomag_trace_reader_') as directory:
    root=Path(directory);(root/'model_calls').mkdir()
    report={'source_snapshots':{'candidate':{'revision':expected}},'jobs':[]}
    packets={
        'report.json':report,
        'model_calls/0001.json':{'tag':'candidate/original/tool-05/SETUP-1-TOOL-02','status':'RETURNED','request':{'messages':[{'role':'user','content':'EXACT ORIGINAL USER PROMPT'}],'tool_choice':{'type':'function','function':{'name':'plan_request'}}},'response':{'value':'SELECTION RESPONSE'}},
        'model_calls/0002.json':{'tag':'candidate/original/tool-05/SETUP-1-TOOL-02','status':'RETURNED','request':{'messages':[{'role':'system','content':'EXACT EXECUTOR PROMPT'}],'tool_choice':{'type':'function','function':{'name':'create_project'}}},'response':{'value':'RAW NAMED EXECUTOR RESPONSE'}},
        'model_calls/0003.json':{'tag':'accepted/original/tool-05/SETUP-1-TOOL-02','status':'RETURNED','request':{'messages':[]},'response':{'value':'MUST NOT PRINT OTHER SOURCE'}}}
    for name,value in packets.items():(root/name).write_text(json.dumps(value),encoding='utf-8')
    archive=root/'evidence.zip'
    with zipfile.ZipFile(archive,'w') as bundle:
        for name in packets:bundle.write(root/name,name)
    before={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
    class Backend:
        metadata={'tokenizer.chat_template':'CONTROLLED TEMPLATE'}
        chat_format='fixture';chat_handler=None
        def create_chat_completion(self,*a,**kw):raise AssertionError('reader called a model')
    class Brain:_llm=Backend()
    for mode in ('directory','zip','verbose','wrong_revision'):
        ns={'brain':Brain(),'qa_evidence_dir':str(root if mode!='zip' else root/'absent'),'qa_evidence_zip':str(archive),'qa_trace_verbose':mode=='verbose'}
        if mode=='wrong_revision':
            value=dict(report,source_snapshots={'candidate':{'revision':'0'*40}})
            (root/'report.json').write_text(json.dumps(value),encoding='utf-8')
        out=io.StringIO();caught=None
        with redirect_stdout(out):
            try:exec(compile(source,'trace_reader','exec'),ns)
            except AssertionError as exc:caught=str(exc)
        text=out.getvalue()
        if mode=='wrong_revision':
            assert caught and 'другого кандидата' in caught
            (root/'report.json').write_text(json.dumps(report),encoding='utf-8')
        else:
            assert caught is None
            assert 'RAW NAMED EXECUTOR RESPONSE' in text and 'SELECTION RESPONSE' in text
            assert ('EXACT EXECUTOR PROMPT' in text)==(mode=='verbose')
            assert ('CONTROLLED TEMPLATE' in text)==(mode=='verbose')
            assert 'MUST NOT PRINT OTHER SOURCE' not in text
            assert ns['qa_trace_count']==2 and ns['qa_trace_found']=={('original','tool-05','SETUP-1-TOOL-02')}
        after={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
        assert before==after,mode
        checks.append({'mode':mode,'status':'PASS','new_model_calls':0,'files_modified_by_reader':[]})
result={'scope':'Controlled trace-reader IO and filtering, not language acceptance','checks':checks}
Path(__file__).with_name('trace_reader_check.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result,indent=2))
