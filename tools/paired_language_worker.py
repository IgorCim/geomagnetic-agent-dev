"""Separate-process replay of immutable agent snapshots; one parent model.

No production module replacement, planner hints, oracle roster or second model.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import traceback
from urllib.request import Request, urlopen


def _array(values):
    import numpy as np
    if isinstance(values,dict) and 'bdata' in values:
        import base64
        dtype=np.dtype(values['dtype'])
        if dtype.kind not in 'fiu':raise ValueError('unexpected Plotly array type')
        return np.frombuffer(base64.b64decode(values['bdata']),dtype=dtype)
    return np.asarray(values)


def inspect_artifacts(card, result, store, ga, archive_check):
    import numpy as np
    import pandas as pd
    expected=card['expected'];calls=result.get('tool_calls',[])
    artifacts=dict(charts=[],statistics_reference=[],frame_inventory={})
    for handle in store.names():
        frame=store.get(handle)
        if frame is None:continue
        dates=sorted(set(pd.to_datetime(frame.timestamp,utc=True,errors='coerce').dropna().dt.strftime('%Y-%m-%d'))) if 'timestamp' in frame else []
        artifacts['frame_inventory'][handle]=dict(rows=len(frame),days=dates,source=frame.attrs.get('source'))
    for call in calls:
        if not call.get('ok'):continue
        for component in call.get('statistics',{}):
            for handle in call.get('resolved_handles',[]):
                parts=handle.split(':')
                if len(parts)!=3:continue
                frame=store.get(handle)
                if frame is None:continue
                if component in frame:values=pd.to_numeric(frame[component],errors='coerce')
                elif component=='H' and {'X','Y'}<=set(frame):values=np.hypot(frame.X,frame.Y)
                else:continue
                values=pd.Series(values).replace([np.inf,-np.inf],np.nan)
                artifacts['statistics_reference'].append(dict(station=parts[1],day=parts[2],component=component,
                    min=float(values.min()),max=float(values.max()),mean=float(values.mean()),median=float(values.median()),
                    count=int(values.count()),missing=int(values.isna().sum())))
        path=call.get('plot')
        if not path:continue
        chart=dict(filename=Path(path).name,path=path,valid=False,traces=[],days=[],source_matches=False)
        artifacts['charts'].append(chart)
        figure=ga.figure_from_plot_file(str(path))
        if figure is None:continue
        chart['valid']=True;dates=set();matches=[]
        target='raw:'+expected.get('station','')+':'+expected.get('day','')
        frame=store.get(target)
        for trace in figure.data:
            chart['traces'].append(dict(name=str(trace.name),axis=getattr(trace,'yaxis',None) or 'y'))
            x=pd.to_datetime(_array(trace.x),utc=True,errors='coerce')
            dates|={str(t.date()) for t in x if not pd.isna(t)}
            component=next((c for c in expected.get('components',[]) if __import__('re').search(r'\b'+c+r'\b',str(trace.name))),None)
            if frame is None or not component or 'timestamp' not in frame:matches.append(False);continue
            if component in frame:values=pd.to_numeric(frame[component],errors='coerce').to_numpy()
            elif component=='H' and {'X','Y'}<=set(frame):values=np.hypot(frame.X,frame.Y)
            else:matches.append(False);continue
            reference=pd.to_datetime(frame.timestamp,utc=True,errors='coerce')
            y=_array(trace.y)
            matches.append(len(x)==len(reference) and np.array_equal(x.asi8,reference.array.asi8)
                           and len(y)==len(values) and np.allclose(y.astype(float),values,rtol=1e-10,atol=1e-7,equal_nan=True))
        chart['days']=sorted(dates);chart['source_matches']=bool(matches) and all(matches)
    if expected['kind'] in ('archive','project_archive'):
        errors,details=archive_check(result,expected if expected['kind']=='project_archive' else expected['nested'])
        if 'manifest_sort_by' in details:
            artifacts['manifest_sort_by'] = details['manifest_sort_by']
        artifacts['archive_errors']=errors
        artifacts['archive_members']=[row['member'] for row in details.get('graphs',[])]
    return artifacts


class RemoteBackend:
    """Only transport: forward the exact model call to the parent's loaded model."""
    def __init__(self, endpoint, token):
        self.endpoint,self.token=endpoint,token
        self.cache=None
        self.metadata={}
        self.n_tokens=0
        self.tag=''
    def reset(self):
        pass  # actual reset happens at the parent, equally for both snapshots
    def set_cache(self,value):
        self.cache=value
    def create_chat_completion(self,**kwargs):
        request=Request(self.endpoint,data=json.dumps(dict(tag=self.tag,arguments=kwargs),ensure_ascii=False).encode(),
                        headers={'Content-Type':'application/json','Authorization':'Bearer '+self.token})
        with urlopen(request,timeout=3600) as response:payload=json.load(response)
        if 'error' in payload:raise RuntimeError(payload['error'])
        return payload['response']


def run_job(job):
    snapshot=Path(job['snapshot']).resolve();output=Path(job['output']).resolve();output.mkdir(parents=True,exist_ok=True)
    # No installed agent is imported before this point. Every source has its own process.
    sys.path.insert(0,str(snapshot))
    import agent_core as ac
    import gradio_app as ga
    import project_store as ps
    experiment=job.get('experiment')
    if experiment not in (None,'single_executor_v1'):raise ValueError('unknown worker experiment')
    if experiment:
        if job['source']=='accepted':raise ValueError('accepted baseline cannot be modified')
        from tools.single_executor_experiment import as_agent
        ga.run_agent=as_agent  # process-local, disposable worker only
    helper=runpy.run_path(str(snapshot/'tools/run_chat_acceptance.py'))
    criteria=runpy.run_path(job['criteria'])
    archive_check=runpy.run_path(job['archive_checker'])['archive_check']
    remote=RemoteBackend(job['endpoint'],os.environ['GEOMAG_REVIEW_RPC_TOKEN'])
    brain=ac.LlamaBrain(remote,max_tokens=job['model']['max_tokens'],temperature=job['model']['temperature'],n_ctx=job['model']['n_ctx'])
    # Metadata labels only: a source archive has no .git directory.
    ac.code_revision=lambda:job['revision']
    ps.agent_commit=lambda:job['revision']
    redact=helper['Redactor']([os.environ.get('SUPERMAG_LOGON','')])
    report=dict(source=job['source'],revision=job['revision'],wording=job['wording'],status='RUNNING',
                scope=job['scope'],metadata_override=['code_revision','agent_commit'],phases=[])
    report['experiment']=experiment
    report['semantic_completion']='EXTERNAL_REVIEW_REQUIRED' if experiment else 'UNCHANGED'
    def save():helper['_write'](output/'report.json',report,redact)
    save()
    try:
        for phase in job['plan']:
            phase_dir=output/phase['id'];state=dict(id=phase['id'],turns=[]);report['phases'].append(state)
            with helper['_environment'](phase_dir,ga,ac,ps):
                store=ac.FrameStore(workspace=ps.Workspace(root=phase_dir/'projects'))
                if os.environ.get('SUPERMAG_LOGON'):store=ga._apply_session_logon(store,os.environ['SUPERMAG_LOGON'])
                handler=ga.make_chat_handler(brain);history=[];shown=[]
                print('\n===',job['source'],job['wording'],'CHAT',phase['id'],'===',flush=True)
                for index,card in enumerate(phase['cases'],1):
                    remote.tag='/'.join([job['source'],job['wording'],phase['id'],card['id']])
                    row=dict(id=card['id'],prompt=card['prompt'],execution_status='STARTED',engine_results=[],role=card.get('role','target'),historical=card.get('historical'))
                    state['turns'].append(row);save()
                    directory=phase_dir/('%03d_'%index+card['id']);directory.mkdir()
                    missing=[h for h in card.get('requires_frames',[]) if store.get(h) is None]
                    if missing:
                        row.update(execution_status='BLOCKED_INPUT',missing_inputs=missing)
                        row['check']=criteria['assess'](card,row,{})
                        print(card['id'],'BLOCKED_INPUT:',missing,flush=True);save();continue
                    if card.get('historical') and card.get('role')=='target':
                        old=card['historical']
                        print('HISTORY FROM TESTING.MD',old['case_id'],'line',old['line_start'],'\n'+old['prompt']+'\nHISTORICAL ANSWER:\n'+old['answer'],flush=True)
                    print('\nREQUEST',card['id'],'\n'+card['prompt'],flush=True)
                    results=[]
                    try:
                        with helper['_record_results'](ga,ac,results):
                            response=handler(card['prompt'],history,shown,store)
                        history,slots,log,shown,files,box=ga.split_result(response)
                        row.update(execution_status='HANDLER_RETURNED',answer=history[-1]['content'],tool_log=log,
                                   download_files=files,engine_results=results)
                        print('FINAL',card['id'],'\n'+row['answer'],flush=True)
                    except Exception:
                        row.update(execution_status='RUNNER_EXCEPTION',exception=traceback.format_exc(),engine_results=results)
                        print(row['exception'],flush=True)
                    # Result files and references are inspected in the same isolated process.
                    final=next((e['result'] for e in reversed(results) if e.get('result')), {})
                    try:
                        artifacts=inspect_artifacts(card,final,store,ga,criteria.get('inspect_project_archive') if card['expected']['kind']=='project_archive' else archive_check)
                        row['artifacts']=artifacts;row['check']=criteria['assess'](card,row,artifacts)
                    except Exception:
                        row['check']=dict(status='FAIL',errors=['artifact inspection failed'],exception=traceback.format_exc())
                    all_calls=[c for r in results for c in r.get('result',{}).get('tool_calls',[])]
                    row['tables']=helper['_snapshot'](store,all_calls,directory)
                    # Hash raw tables independently of the model's reported handle use.
                    row['input_hashes']={}
                    for handle in store.names():
                        if not handle.startswith('raw:'):continue
                        frame=store.get(handle)
                        if frame is not None:row['input_hashes'][handle]=hashlib.sha256(frame[[c for c in ('timestamp','X','Y','Z','F') if c in frame]].to_csv(index=False).encode()).hexdigest()
                    helper['_write'](directory/'turn.json',row,redact);save()
                    print('CHECK',card['id'],row['check']['status'],row['check'].get('errors',[]),flush=True)
        report['status']='RECORDED'
    except KeyboardInterrupt:
        report['status']='INTERRUPTED';raise
    except BaseException:
        report['status']='ABORTED';raise
    finally:
        changed=[name for name,digest in job['source_sha256'].items()
                 if not (snapshot/name).is_file() or hashlib.sha256((snapshot/name).read_bytes()).hexdigest()!=digest]
        report['source_files_changed']=changed
        if changed:report['status']='SOURCE_CHANGED'
        save()
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);args=parser.parse_args()
    run_job(json.loads(Path(args.job).read_text(encoding='utf-8')))
