"""Causal diagnostic, not a new production route or an acceptance certificate.

Compare the same executor/query/data while changing one code layer at a time.
The oracle roster is laboratory input. Disabling the contract is diagnostic only.
"""
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from datetime import datetime, timezone
from pathlib import Path
import copy
import hashlib
import json
import os
import re
import runpy
import sys
import tempfile
import time
import zipfile

ARMS = ('legacy', 'roster_control', 'contract_control')
ROSTERS = {
    'statistics': ('get_statistics', 'calculate_derived_components', 'plot_components',
                   'calculate_baseline', 'calculate_derived_math'),
    'mlt': ('get_station_geomagnetic_coords', 'calculate_mlt',
            'group_stations_by_mlt', 'calculate_local_time'),
}


def cases(root):
    original = runpy.run_path(str(root / 'tools/probe_request_scope.py'))['cases'](root)
    holdout = json.loads((root / 'tests/fixtures/planner_holdout_20261130.json').read_text(encoding='utf-8'))['cases']
    selected = {c['id']: c for c in original + holdout}
    result = []
    for name, station, day, component in (
        ('LANG-02', 'irt', '2024-09-10', 'Y'),
        ('NEW-SUMMARY', 'bou', '2024-09-11', 'Z'),
        ('NEW-MLT', None, None, None),
    ):
        item = copy.deepcopy(selected[name])
        item.update(station=station, day=day, component=component,
                    family='statistics' if station else 'mlt')
        result.append(item)
    return result


@contextmanager
def legacy_only():
    """Use the existing public feature switch; restore even on interruption."""
    key = 'GEOMAG_REQUEST_PLANNER'
    previous = os.environ.get(key)
    os.environ[key] = '0'
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def configuration(arm, family, schemas, contract):
    if arm not in ARMS:
        raise ValueError('unknown arm')
    roster = set(ROSTERS[family])
    chosen = [copy.deepcopy(s) for s in schemas if s['function']['name'] in roster]
    if {s['function']['name'] for s in chosen} != roster:
        raise ValueError('installed tool catalogue differs')
    return dict(tools=None if arm == 'legacy' else chosen,
                contract=None if arm == 'contract_control' else contract)


def check(case, result, frame=None):
    """Check actual arguments/results/files; preserve final prose for human review."""
    import pandas as pd
    events = result.get('tool_calls') or []
    errors = []
    forbidden = {'fetch_observatory_data', 'fetch_many', 'fetch_supermag_data',
                 'fetch_solar_wind', 'fetch_geomagnetic_indices', 'process_matrix_batch'}
    if any(e.get('tool') in forbidden for e in events):
        errors.append('unrequested download attempted')
    if result.get('plots') or any(e.get('plot') for e in events):
        errors.append('unrequested plot produced')
    if not result.get('text', '').strip():
        errors.append('empty final answer')
    if result.get('ok') is False or result.get('error') or result.get('stop_reason') not in (None, 'completed', 'no_tool_calls'):
        errors.append('executor did not finish normally: ' + str(result.get('stop_reason') or result.get('error')))
    if case['family'] == 'statistics':
        component = case['component']
        stats = [e for e in events if e.get('ok') and e.get('tool') == 'get_statistics'
                 and component in (e.get('statistics') or {})]
        handle = 'raw:' + case['station'] + ':' + case['day']
        bound = [e for e in stats if handle in e.get('resolved_handles', [])]
        if not bound:
            errors.append('statistics absent or not bound to requested actual table')
        elif frame is not None:
            measured = bound[-1]['statistics'][component]
            values = pd.to_numeric(frame[component], errors='coerce')
            expected = dict(median=float(values.median()), missing=int(values.isna().sum()))
            # The handler rounds by digits. Verify the tool's documented rounding.
            digits = int(bound[-1].get('arguments', {}).get('digits', 2))
            tolerance = 0.51 * 10 ** (-digits)
            if abs(float(measured.get('median', float('inf'))) - expected['median']) > tolerance:
                errors.append('tool median differs from identical saved input')
            if measured.get('missing') != expected['missing']:
                errors.append('tool missing count differs from identical saved input')
    else:
        groups = [e for e in events if e.get('ok') and e.get('tool') == 'group_stations_by_mlt']
        valid = []
        for event in groups:
            arguments = event.get('arguments') or {}
            stamp = pd.to_datetime(arguments.get('timestamp'), utc=True, errors='coerce')
            if ({str(s).lower() for s in arguments.get('stations', [])} == {'irt', 'bou'}
                    and stamp == pd.Timestamp('2024-09-11T09:00:00Z')
                    and arguments.get('bin_hours', 1) == 2
                    and event.get('note') == 'grouped 2 stations by MLT'):
                valid.append(event)
        if not valid:
            errors.append('both stations at requested UTC and bin width were not grouped')
    return dict(status='FAIL' if errors else 'CHECKED', errors=errors,
                final_answer_review='REQUIRED: full final prose retained; CHECKED is not scientific or universal PASS')


def run(brain, runtime, output_parent=None):
    import agent_core as ac
    import gradio_app as ga
    import project_store as ps
    if not isinstance(brain, ac.LlamaBrain) or isinstance(brain, ac.ScriptedBrain):
        raise TypeError('Нужен существующий LlamaBrain; веса повторно не загружаются.')
    if ac.OFFLINE:
        raise RuntimeError('Нужны реальные входы: GEOMAG_OFFLINE должен быть выключен.')
    root = Path(ac.__file__).resolve().parent
    helper = runpy.run_path(str(root / 'tools/run_chat_acceptance.py'))
    helper['_verify_frozen_source'](root)
    specifications = cases(root)
    parent = Path(output_parent or root / 'verification')
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='causal_executor_', dir=parent))
    redact = helper['Redactor']([os.environ.get('SUPERMAG_LOGON', '')])
    original = (brain._llm, brain._temperature, brain._max_tokens, brain._n_ctx,
                getattr(brain._llm, 'cache', None))
    report = dict(protocol='causal-executor-v1', status='RUNNING',
                  started_utc=datetime.now(timezone.utc).isoformat(),
                  installed_revision=ac.code_revision(), temperature_control=0,
                  model_metadata={k: (getattr(brain._llm, 'metadata', {}) or {}).get(k)
                                  for k in ('general.name', 'general.architecture')},
                  model_parameters_changed=False,
                  scope='Same current dev executor with raw human query + factual session recap in every arm; legacy contract.query hints omitted. Not a historical revision or exact Gradio-path benchmark. No scientific-advisor certification.',
                  arms=dict(legacy='Keyword roster + legacy contract, experimental planner disabled.',
                            roster_control='Oracle tool-family roster + SAME legacy contract.',
                            contract_control='SAME oracle roster and query, contract omitted ONLY in this laboratory.'),
                  sources=[], cases=[])
    def save():
        helper['_write'](directory / 'report.json', report, redact)
    save()
    with (directory / 'console.log').open('w', encoding='utf-8') as log:
        tee = helper['Tee'](sys.stdout, log, redact)
        try:
            with redirect_stdout(tee), redirect_stderr(tee), legacy_only():
                print('Причинная проверка: 3 прежних человеческих запроса × 3 пути. Никаких новых подсказок модели.', flush=True)
                print('Это диагностика: oracle-список и отключение контракта не предлагаются как исправление.', flush=True)
                frames = {}
                for item in specifications:
                    if not item['station']:
                        continue
                    key = item['station'] + ':' + item['day']
                    print('РЕАЛЬНЫЕ ВХОДЫ:', key, flush=True)
                    source = dict(key=key, status='STARTED')
                    report['sources'].append(source); save()
                    try:
                        setup_store = ac.FrameStore(workspace=ps.Workspace(root=directory / 'setup' / item['id']))
                        answer, note = ac._handle_fetch(dict(station_code=item['station'].upper(),
                                                            start_date=item['day'], end_date=item['day']), setup_store)
                        frame = setup_store.get('raw:' + key)
                        if frame is None or frame.empty or not {'timestamp', 'X', 'Y', 'Z'} <= set(frame.columns):
                            raise ValueError(str(answer))
                        destination = directory / (item['id'] + '_actual.csv')
                        frame.to_csv(destination, index=False)
                        frames[key] = frame.copy(deep=True)
                        source.update(status='READY', rows=len(frame), result=answer, note=note,
                                      file=destination.name, sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
                        print('Сохранены настоящие измерения:', len(frame), 'строк;', destination.name, flush=True)
                    except Exception as exc:
                        source.update(status='SOURCE_BLOCKED', error=repr(exc))
                        print('Входы недоступны; связанные запросы будут NOT_RUN, а не ошибкой понимания:', repr(exc), flush=True)
                    save()
                for case in specifications:
                    key = case['station'] + ':' + case['day'] if case['station'] else None
                    for arm in ARMS:
                        row = dict(id=case['id'], arm=arm, prompt=case['prompt'], status='STARTED')
                        report['cases'].append(row); save()
                        if key and key not in frames:
                            row.update(status='NOT_RUN', reason='SOURCE_BLOCKED'); save(); continue
                        output = directory / case['id'] / arm
                        with helper['_environment'](output, ga, ac, ps):
                            store = ac.FrameStore(workspace=ps.Workspace(root=output / 'projects'))
                            history = []
                            if key:
                                frame = frames[key].copy(deep=True)
                                handle = store.put('raw:' + key, frame)
                                # True setup provenance only; no precomputed answer, no invented dialogue result.
                                store.conversation.record([dict(ok=True, tool='fetch_observatory_data', frame_handle=handle)], store)
                                history = [dict(role='assistant', content=f'Загружена таблица {handle}: {len(frame)} строк. Статистика ещё не рассчитывалась.')]
                            contract = store.conversation.prepare(case['prompt'], store, None)
                            # Keep the human request verbatim in EVERY arm. Do not forward
                            # the legacy parser's added API/component instructions to the model.
                            query = ga._context_from_history(history, store) + case['prompt']
                            row.update(executor_query=query, executor_query_sha256=hashlib.sha256(query.encode()).hexdigest(),
                                       legacy_plot_goal=contract.wants_plot,
                                       legacy_stats_goal=contract.wants_stats,
                                       input_csv_sha256=next((r['sha256'] for r in report['sources'] if r['key']==key and r['status']=='READY'), None))
                            transport = runtime.IndependentJSONBackend(brain._llm)
                            calls = []
                            class Recorder:
                                def create_chat_completion(self, **kwargs):
                                    entry = dict(request=copy.deepcopy(kwargs)); calls.append(entry)
                                    save()
                                    try:
                                        reply = transport.create_chat_completion(**kwargs)
                                        entry['response'] = copy.deepcopy(reply)
                                        return reply
                                    except BaseException as exc:
                                        entry['error'] = repr(exc); raise
                            diagnostic = ac.LlamaBrain(Recorder(), temperature=0, max_tokens=brain._max_tokens, n_ctx=brain._n_ctx)
                            arguments = configuration(arm, case['family'], ac.TOOL_SCHEMAS, contract)
                            row['offered_tools'] = (ac.explain_tool_selection(case['prompt'])['tools'] if arguments['tools'] is None
                                                    else [s['function']['name'] for s in arguments['tools']])
                            row['backend_calls'] = calls
                            print('\nSTART', case['id'], arm, '\n' + case['prompt'], flush=True)
                            started = time.monotonic()
                            try:
                                result = ac.run_agent(query, brain=diagnostic, store=store, routing_query=case['prompt'],
                                                      max_rounds=6, max_tool_calls=10, verbose=True, **arguments)
                                row.update(result=result, check=check(case, result, frames.get(key)), status='RECORDED')
                                print('FINAL:', result.get('text'), flush=True)
                                print('CHECK:', json.dumps(row['check'], ensure_ascii=False), flush=True)
                            except Exception as exc:
                                row.update(status='ERROR', error=repr(exc)); print('ERROR:', repr(exc), flush=True)
                            finally:
                                row.update(elapsed_seconds=round(time.monotonic()-started, 3), inference_audit=transport.audit)
                                save()
                report['status'] = 'RECORDED'
                print('Все исходы записаны. Сравниваем причины и конечные ответы; общего PASS этот опыт не выдаёт.', flush=True)
        finally:
            tee.finish()
            if report['status'] == 'RUNNING': report['status'] = 'INTERRUPTED'
            report['model_parameters_unchanged'] = (brain._llm, brain._temperature, brain._max_tokens, brain._n_ctx) == original[:4]
            report['cache_policy_restored'] = getattr(brain._llm, 'cache', None) is original[4]
            try:
                helper['_verify_frozen_source'](root); report['installed_source_unchanged'] = True
            except Exception as exc:
                report.update(status='SOURCE_CHANGED', source_error=repr(exc))
            save()
            archive = directory.with_suffix('.zip')
            with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
                for path in directory.rglob('*'):
                    if path.is_file(): bundle.write(path, path.relative_to(directory).as_posix())
            print('Результаты:', directory, '\nZIP доказательств:', archive, flush=True)
    return dict(run_dir=str(directory), archive=str(archive), report=report)
