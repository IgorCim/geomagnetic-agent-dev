"""Coordinate intent, explicit policy and operations with independent inference.

The production agent entry point is not switched until real-model review.
Prompts and operation descriptions are owned by the unchanged stage modules.
"""
from __future__ import annotations
import copy
import hashlib
import json
import threading
from types import SimpleNamespace
import weakref

_LOCKS = weakref.WeakKeyDictionary()
_LOCKS_GUARD = threading.Lock()


class IndependentJSONBackend:
    """One stateless request at a time per backend, without changing arguments."""
    def __init__(self, backend):
        self.backend = backend
        self.audit = []
        with _LOCKS_GUARD:
            self.lock = _LOCKS.setdefault(backend, threading.RLock())

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def create_chat_completion(self, **kwargs):
        backend = self.backend
        if not callable(getattr(backend, 'reset', None)):
            raise RuntimeError('independent inference requires backend.reset')
        with self.lock:
            cache = getattr(backend, 'cache', None)
            setter = getattr(backend, 'set_cache', None)
            if cache is not None and not callable(setter):
                raise RuntimeError('cannot isolate explicit backend cache')
            row = dict(request_sha256=hashlib.sha256(json.dumps(kwargs, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest(),
                       prefix_before=getattr(backend, 'n_tokens', None), external_cache=cache is not None,
                       reset_before=False, reset_after=False, cache_restored=False)
            self.audit.append(row)
            switched = False
            try:
                if cache is not None:
                    setter(None)
                    switched = True
                backend.reset()
                row['reset_before'] = True
                return backend.create_chat_completion(**kwargs)
            finally:
                try:
                    backend.reset()
                    row['reset_after'] = True
                finally:
                    if switched:
                        setter(cache)
                    row['cache_restored'] = getattr(backend, 'cache', None) is cache


def plan_request(brain, query, context='', station_aliases=None, previous_handles=(), available_inputs=(),
                 source_access=None, private_values=(), components=None, observer=None, on_progress=None):
    """One general entry: raw intent is audited separately from enforced policy."""
    if not isinstance(query, str) or not query.strip():
        return dict(status='error', model_intent=dict(status='error', reason='invalid_query'), effective_intent=None, permission=None, operations=dict(status='not_run', reason='intent_rejected'), inference_audit=[])
    if components is None:
        import request_scope
        import request_operations
        import request_policy
        components = (request_scope, request_operations, request_policy)
    scope, selector, policy = components
    transport = IndependentJSONBackend(brain._llm)
    inference_backend = observer(transport) if observer is not None else transport
    temporary = SimpleNamespace(_llm=inference_backend)
    raw = scope.understand(temporary, query, context, station_aliases, previous_handles, private_values)
    if raw.get('status') != 'ok':
        return dict(status='error', model_intent=raw, effective_intent=None, permission=None,
                    operations=dict(status='not_run', reason='intent_rejected'), inference_audit=copy.deepcopy(transport.audit))
    effective, permission = policy.enforce(raw, query)
    if on_progress is not None:
        on_progress(copy.deepcopy(dict(model_intent=raw, effective_intent=effective, permission=permission)))
    selected = selector.select(temporary, effective, available_inputs, source_access, private_values)
    return dict(status=selected['status'], model_intent=raw, effective_intent=effective, permission=permission,
                operations=selected, inference_audit=copy.deepcopy(transport.audit))
