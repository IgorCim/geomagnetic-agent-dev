"""Isolated-process experiment, NOT a production route or acceptance verdict.

No expected results, oracle roster or case identifiers enter run(). Run only in
an otherwise idle disposable worker. Temporary bindings are restored even on error.
"""
from contextlib import contextmanager
import copy
import threading
import native_request_flow as nf
import request_planner as registry

_LOCK=threading.Lock()


class AdvisoryFlow(nf.Flow):
    def select(self,args,schemas,prompt,budget):
        if not isinstance(args,dict) or set(args)!={'action','work'}:
            raise ValueError('invalid capability proposal')
        work=args['work']
        if args['action'] not in ('execute','explain','plan') or not isinstance(work,list) or len(work)>8:
            raise ValueError('invalid capability proposal')
        if any(not isinstance(w,dict) or set(w)!={'tool','required'} or not isinstance(w['tool'],str)
               or w['tool'] not in registry.CAPABILITIES or type(w['required']) is not bool for w in work):
            raise ValueError('invalid proposed work')
        names=[w['tool'] for w in work]
        if len(set(names))!=len(names):raise ValueError('duplicate capability')
        self.proposal=copy.deepcopy(args)
        # The old adapter path already budgets, expands dependencies and filters
        # explicit download bans, without promoting names into obligations.
        selected,result=super().select({'tools':names,'answer':'explanation'},schemas,prompt,budget)
        # action remains None. Original prose is available to the executor.
        # Important: this also removes action-gated first-call forcing; the
        # experiment records that change rather than claiming transport identity.
        return selected,result

    def missing_chart_delivery(self, draft, log, retry_pending):
        """Check an execution draft that presents a filesystem path as its result."""
        import re
        from pathlib import Path

        proposal = getattr(self, 'proposal', {})
        if proposal.get('action') != 'execute':
            return False
        requested = [item['tool'] for item in proposal['work'] if item['required']]
        if 'chart' not in nf.result_kinds(requested):
            return False
        # Also catches a truncated absolute path without an HTML extension.
        if not retry_pending and not re.search(r"(?:^|[\s`(])(?:/[\w.-]+/|[A-Za-z]:[\\/])", draft or ""):
            return False
        return not any(entry.get('ok') and entry.get('plot') and Path(entry['plot']).is_file()
                       for entry in log)

    def add(self,name,schemas,prompt,budget):
        names=list(dict.fromkeys(self.offered+[name]))
        return self.select({'action':'execute','work':[{'tool':n,'required':False} for n in names]},schemas,prompt,budget)

    def result(self):
        value=super().result()
        value.update(experiment='single-executor-v1',proposal=copy.deepcopy(getattr(self,'proposal',None)),
                     completeness='NOT_CERTIFIED',first_call_transport='ordinary_existing_chat',
                     requirements_origin='explicit_api_and_bindings_only')
        return value


@contextmanager
def isolated_bindings():
    if not _LOCK.acquire(blocking=False):raise RuntimeError('experiment already running')
    previous=nf.Flow
    try:
        nf.Flow=AdvisoryFlow
        yield
    finally:
        nf.Flow=previous
        _LOCK.release()


def run(request,brain,store,*,max_rounds=12):
    """Record execution; callers must assess the ORIGINAL request independently.

    No fabricated semantic completeness flag. engine_result is preserved as raw
    diagnostics; its legacy ok field is NOT an acceptance decision.
    """
    import os
    import agent_core as ac
    if os.environ.get('GEOMAG_REQUEST_FLOW')!='native':
        raise ValueError('use a disposable native worker')
    with isolated_bindings():
        contract=nf.prepare_contract(request,store)
        result=ac.run_agent(request,brain=brain,store=store,contract=contract,
                            routing_query=request,verbose=False,max_rounds=max_rounds)
    store.conversation.record(result.get('tool_calls') or [],store)
    return {'status':'RECORDED','completion':'NOT_ASSESSED','request':request,
            'answer':result.get('text',''),'engine_result':result,
            'model_final_draft':result.get('draft_text'),
            'execution_error':result.get('error'),
            'constraints':'existing explicit guards; unresolved natural prohibitions remain a known limitation'}


def as_agent(*args, **kwargs):
    """Disposable Gradio worker hook; no semantic acceptance is asserted here."""
    import agent_core as ac
    with isolated_bindings():
        result=ac.run_agent(*args,**kwargs)
    result['experiment_completion']='NOT_ASSESSED'
    return result
