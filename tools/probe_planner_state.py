"""Causal state probe with frozen model requests, not a planner repair or PASS gate."""
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import copy
import hashlib
import importlib.metadata
import inspect
import json
import os
import re
import runpy
import sys
import tempfile
import time
import zipfile


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()


def semantic_value(kind, decision):
    fields = ('status', 'data_work', 'download', 'explanation', 'previous_inputs', 'stations', 'dates', 'date_scope') if kind == 'scope' else ('status', 'selected_work', 'required_metrics')
    return {key: sorted(decision[key]) if isinstance(decision.get(key), list) else decision.get(key) for key in fields}


def summarize(rows):
    summary = {}
    for kind in ('scope', 'operations'):
        selected = [r for r in rows if r['kind'] == kind and 'decision' in r]
        groups = {}
        for arm in ('warm', 'cold'):
            group = [r for r in selected if r['arm'] == arm]
            groups[arm] = dict(trials=len(group), correct=sum(r['check']['status'] == 'PASS' for r in group),
                               semantic_agreement=len({digest(semantic_value(kind, r['decision'])) for r in group}) == 1 if group else None)
        hashes = {r['request_sha256'] for r in selected if r.get('request_sha256')}
        summary[kind] = dict(arms=groups, identical_requests=len(hashes) == 1 and len(selected) == 4,
                             semantic_variants=len({digest(semantic_value(kind, r['decision'])) for r in selected}))
    return summary


def run(brain, scope, selector, scope_probe, flow_probe, recorded_failure, output_parent=None):
    import agent_core as ac
    if not isinstance(brain, ac.LlamaBrain) or isinstance(brain, ac.ScriptedBrain):
        raise TypeError('Нужен существующий настоящий brain.')
    root = Path(ac.__file__).resolve().parent
    helper = runpy.run_path(str(root / 'tools/run_chat_acceptance.py'))
    helper['_verify_frozen_source'](root)
    cases = {c['id']: c for c in scope_probe.cases(root)}
    anchor, operation_case = cases['LANG-02'], cases['LANG-03']
    upstream = copy.deepcopy(next(r['intent'] for r in recorded_failure['cases'] if r['id'] == 'LANG-03'))
    upstream_check = scope_probe.assess(operation_case, upstream)
    if upstream_check['status'] != 'PASS' or upstream['request_text'] != operation_case['prompt']:
        raise ValueError('recorded upstream intent differs from the original request')
    backend = brain._llm
    original = (backend, brain._temperature, brain._max_tokens, brain._n_ctx)
    original_cache = getattr(backend, 'cache', None)
    recorder = scope_probe.Recorder(backend)
    diagnostic = ac.LlamaBrain(recorder, temperature=brain._temperature, max_tokens=brain._max_tokens, n_ctx=brain._n_ctx)
    aliases = dict(re.findall(r'([A-Z]{3})=([^,]+)', ac.STATION_HINT))
    parent = Path(output_parent or root / 'verification')
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='planner_state_', dir=parent))
    redact = helper['Redactor']([os.environ.get('SUPERMAG_LOGON', '')])
    native = [scope_probe.native_check(root, value) for value in (scope.SCHEMA, selector.schema(upstream))]
    metadata = getattr(backend, 'metadata', {}) or {}
    try:
        library = importlib.metadata.version('llama-cpp-python')
    except importlib.metadata.PackageNotFoundError:
        library = None
    methods = {}
    for name in ('reset', 'generate', 'create_chat_completion'):
        try:
            methods[name] = hashlib.sha256(inspect.getsource(getattr(type(backend), name)).encode()).hexdigest()
        except (AttributeError, OSError, TypeError):
            methods[name] = None
    report = dict(protocol='planner-state-v1', status='RUNNING', acceptance='NOT_EVALUATED',
        started_utc=datetime.now(timezone.utc).isoformat(), native_grammar=native, cases=[],
        scope='Eight measured calls with identical prompts and arguments. Only prefix/cache reuse changes. No handlers or scientific conclusions.',
        library=library, backend_methods_sha256=methods, model=dict(name=metadata.get('general.name'), chat_format=getattr(backend, 'chat_format', None), n_ctx=brain._n_ctx),
        prompt_sha256=dict(main=hashlib.sha256(ac.SYSTEM_PROMPT.encode()).hexdigest(), scope=hashlib.sha256(scope.SYSTEM.encode()).hexdigest(), operations=hashlib.sha256(selector.SYSTEM.encode()).hexdigest()),
        recorded_upstream_note='Operation input is the unchanged, correct LANG-03 intent from the failed real run; this isolates step two, not repairs step one.',
        candidate_sha256=dict(scope=getattr(scope, '__source_sha256__', None), operations=getattr(selector, '__source_sha256__', None)))
    def state():
        return dict(n_tokens=getattr(backend, 'n_tokens', None), seed=getattr(backend, '_seed', None), cache_class=type(backend.cache).__name__ if getattr(backend, 'cache', None) is not None else None)
    def save():
        (directory / 'report.json').write_text(redact(json.dumps(report, ensure_ascii=False, indent=2, default=str)) + '\n', encoding='utf-8')
    cold_started = False
    save()
    with (directory / 'console.log').open('w', encoding='utf-8') as logfile:
        tee = helper['Tee'](sys.stdout, logfile, redact)
        try:
            with redirect_stdout(tee), redirect_stderr(tee):
                print('Измерение состояния: 8 вызовов. Промпты, схемы, параметры и критерии НЕ меняются.', flush=True)
                if not all(g.get('accepted') and g.get('returncode') == 0 for g in native):
                    report['status'] = 'NATIVE_FAILED'
                    raise RuntimeError('native grammar rejected')
                if not callable(getattr(backend, 'reset', None)) or (original_cache is not None and not callable(getattr(backend, 'set_cache', None))):
                    report['status'] = 'UNSUPPORTED_COLD'
                    raise RuntimeError('public reset/cache API unavailable')
                for arm in ('warm', 'cold'):
                    if arm == 'cold':
                        cold_started = True
                        if callable(getattr(backend, 'set_cache', None)):
                            backend.set_cache(None)
                    for repeat in (1, 2):
                        for kind in ('scope', 'operations'):
                            if arm == 'cold':
                                backend.reset()
                            start = len(recorder.calls)
                            row = dict(arm=arm, repeat=repeat, kind=kind, status='STARTED', backend_before=state())
                            report['cases'].append(row)
                            save()
                            print('START', arm, repeat, kind, flush=True)
                            clock = time.monotonic()
                            try:
                                if kind == 'scope':
                                    decision = scope.understand(diagnostic, anchor['prompt'], anchor['context'], aliases, anchor['previous_handles'])
                                    check = scope_probe.assess(anchor, decision)
                                else:
                                    decision = selector.select(diagnostic, upstream, [], source_access={'supermag_logon_configured': bool(os.environ.get('SUPERMAG_LOGON', '').strip())})
                                    check = flow_probe.assess(operation_case, upstream_check, decision, selector)
                                row.update(decision=decision, check=check, status='FINISHED')
                            finally:
                                row.update(backend_calls=recorder.calls[start:], backend_after=state(), elapsed_seconds=round(time.monotonic()-clock, 3))
                                calls = row['backend_calls']
                                row['request_sha256'] = digest(calls[0]['request']) if len(calls) == 1 else None
                                save()
                            print('RESULT:', redact(json.dumps({key: row[key] for key in ('arm','repeat','kind','request_sha256','backend_before','backend_after','decision','check')}, ensure_ascii=False)), flush=True)
                report['summary'] = summarize(report['cases'])
                report['status'] = 'FINISHED' if all(v['identical_requests'] for v in report['summary'].values()) else 'INPUTS_DIFFER'
                print('SUMMARY:', json.dumps(report['summary'], ensure_ascii=False), flush=True)
                print('Это проверка повторяемости, НЕ приёмка планировщика. Все ошибочные решения сохранены.', flush=True)
        finally:
            tee.finish()
            if report['status'] == 'RUNNING':
                report['status'] = 'INTERRUPTED'
            if cold_started:
                if callable(getattr(backend, 'set_cache', None)):
                    backend.set_cache(original_cache)
                backend.reset()
            report['cache_policy_restored'] = getattr(backend, 'cache', None) is original_cache
            report['model_parameters_unchanged'] = (brain._llm, brain._temperature, brain._max_tokens, brain._n_ctx) == original
            report['prefix_state_note'] = 'Cold arm and final cleanup intentionally invalidate inference prefix; application tables and conversation state are untouched.'
            try:
                helper['_verify_frozen_source'](root)
                report['installed_source_unchanged'] = True
            except Exception as exc:
                report.update(status='SOURCE_CHANGED', installed_source_unchanged=False, source_check_error=repr(exc))
            save()
            archive = directory.with_suffix('.zip')
            with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
                for path in directory.iterdir():
                    bundle.write(path, path.name)
            print('ZIP измерения:', archive, flush=True)
    return dict(run_dir=str(directory), archive=str(archive), report=report)
