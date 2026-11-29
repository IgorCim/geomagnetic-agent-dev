"""Review both short planning steps on an existing model; never execute tools."""
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import hashlib
import json
import os
import re
import runpy
import sys
import tempfile
import time
import zipfile


def inputs_for(case):
    if case['id'] != 'LANG-02':
        return []
    return [dict(handle='raw:irt:2024-09-10', rows=1440, columns=['timestamp', 'X', 'Y', 'Z'],
                 start='2024-09-10T00:00:00+00:00', end='2024-09-10T23:59:00+00:00')]


def assess(case, intent_check, operations, selector):
    errors = []
    if intent_check['status'] != 'PASS':
        errors.append('first phase failed')
    expected_status = 'blocked' if case['id'] == 'BAN-PAIR' else 'ok'
    if operations.get('status') != expected_status:
        errors.append('wrong operation readiness: ' + str(operations.get('reason')))
    requested = {
        'LANG-01': {'get_statistics', 'plot_components'},
        'BAN-PAIR': {'get_statistics', 'plot_components'},
        'LANG-02': {'get_statistics'},
        'LANG-03': {'get_statistics'},
        'ADVISOR-06': {'calculate_baseline'},
    }.get(case['id'], set())
    selected = set(operations.get('required_operations', []))
    if requested - selected:
        errors.append('requested operation missing: ' + ','.join(sorted(requested - selected)))
    if operations.get('required_metrics'):
        errors.append('unrequested mandatory physical metric')
    allowed = requested | {'fetch_observatory_data', 'calculate_derived_components'}
    if case['id'] == 'ADVISOR-06':
        allowed.add('calculate_derived_math')
    if selected - allowed:
        errors.append('unrequested mandatory operation')
    offered = set(operations.get('offered_tools', []))
    if case['download'] == 'forbidden' and offered & selector.NETWORK_TOOLS:
        errors.append('download ban lost in dependency expansion')
    if case['id'] == 'LANG-02' and any(name.startswith('plot_') for name in offered):
        errors.append('unrequested plot offered')
    if case['action'] == 'discuss' and (selected or offered or operations.get('model_called')):
        errors.append('text-only task entered executor selection')
    if case['id'] == 'BAN-PAIR' and not operations.get('missing_input_markers'):
        errors.append('missing existing input not reported')
    snapshot = operations.get('intent', {})
    for name in ('download', 'explanation', 'previous_inputs'):
        if snapshot.get(name) != case[name]:
            errors.append('request constraint not respected: ' + name)
    if snapshot.get('request_text') != case['prompt']:
        errors.append('original request changed')
    for name in ('stations', 'dates'):
        if name in case and set(snapshot.get(name, [])) != set(case[name]):
            errors.append('target ownership changed: ' + name)
    return dict(status='FAIL' if errors else 'PASS', errors=errors,
                scope='Intent, operation choice, dependency offering and expected missing-input refusal only; no measurements, execution, files or scientific conclusions.')


def run(brain, scope, selector, scope_probe, output_parent=None):
    import agent_core as ac
    if not isinstance(brain, ac.LlamaBrain) or isinstance(brain, ac.ScriptedBrain):
        raise TypeError('Нужен уже загруженный настоящий brain.')
    root = Path(ac.__file__).resolve().parent
    helper = runpy.run_path(str(root / 'tools/run_chat_acceptance.py'))
    helper['_verify_frozen_source'](root)
    previous = (brain._llm, brain._temperature, brain._max_tokens, brain._n_ctx)
    recorder = scope_probe.Recorder(brain._llm)
    diagnostic = ac.LlamaBrain(recorder, temperature=brain._temperature, max_tokens=brain._max_tokens, n_ctx=brain._n_ctx)
    aliases = dict(re.findall(r'([A-Z]{3})=([^,]+)', ac.STATION_HINT))
    parent = Path(output_parent or root / 'verification')
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='request_flow_', dir=parent))
    redact = helper['Redactor']([os.environ.get('SUPERMAG_LOGON', '')])
    native = [scope_probe.native_check(root, value) for value in
              (scope.SCHEMA, selector.schema({'download': 'allowed'}), selector.schema({'download': 'forbidden'}))]
    metadata = getattr(brain._llm, 'metadata', {}) or {}
    report = dict(model=dict(name=metadata.get('general.name'), architecture=metadata.get('general.architecture'), chat_format=getattr(brain._llm, 'chat_format', None), n_ctx=brain._n_ctx), protocol='request-flow-v1', status='RUNNING', started_utc=datetime.now(timezone.utc).isoformat(),
                  installed_revision=ac.code_revision(), native_grammar=native,
                  candidate_sha256=dict(scope=getattr(scope, '__source_sha256__', None), operations=getattr(selector, '__source_sha256__', None)),
                  scope='Two planning steps only. LANG-02 uses labelled metadata, not a new download. No handlers, observations or final answers.', cases=[])
    def save():
        (directory / 'report.json').write_text(redact(json.dumps(report, ensure_ascii=False, indent=2, default=str)) + '\n', encoding='utf-8')
    save()
    with (directory / 'console.log').open('w', encoding='utf-8') as logfile:
        tee = helper['Tee'](sys.stdout, logfile, redact)
        try:
            with redirect_stdout(tee), redirect_stderr(tee):
                print('Два шага: смысл → операции и зависимости. Те же 7 запросов; обработчики и загрузки не запускаются.', flush=True)
                if not all(n.get('accepted') and n.get('returncode') == 0 for n in native):
                    report['status'] = 'NATIVE_FAILED'
                    raise RuntimeError('Native grammar rejected')
                for case in scope_probe.cases(root):
                    start = len(recorder.calls)
                    clock = time.monotonic()
                    row = dict(id=case['id'], prompt=case['prompt'], context=case['context'], previous_handles=case['previous_handles'],
                               available_inputs=inputs_for(case), fixture_note='LANG-02 input metadata is a diagnostic fixture, not a real new download.', status='STARTED')
                    report['cases'].append(row)
                    save()
                    print('\nSTART ' + case['id'] + '\n' + case['prompt'], flush=True)
                    try:
                        row['intent'] = scope.understand(diagnostic, case['prompt'], case['context'], aliases, case['previous_handles'])
                        row['intent_check'] = scope_probe.assess(case, row['intent'])
                        row['scope_backend_calls'] = recorder.calls[start:]
                        save()
                        print('INTENT:', redact(json.dumps(row['intent'], ensure_ascii=False)), flush=True)
                        operation_start = len(recorder.calls)
                        row['operations'] = selector.select(diagnostic, row['intent'], inputs_for(case),
                            source_access={'supermag_logon_configured': bool(os.environ.get('SUPERMAG_LOGON', '').strip())})
                        row['operation_backend_calls'] = recorder.calls[operation_start:]
                        row['check'] = assess(case, row['intent_check'], row['operations'], selector)
                        row['status'] = row['check']['status']
                    finally:
                        row.update(backend_calls=recorder.calls[start:], elapsed_seconds=round(time.monotonic() - clock, 3))
                        save()
                    print('OPERATIONS:', redact(json.dumps(row['operations'], ensure_ascii=False)), flush=True)
                    print('CHECK:', json.dumps(row['check'], ensure_ascii=False), flush=True)
                report['intent_passed'] = sum(r['intent_check']['status'] == 'PASS' for r in report['cases'])
                report['flow_passed'] = sum(r['status'] == 'PASS' for r in report['cases'])
                report['status'] = 'PASS' if report['flow_passed'] == 7 else 'FAIL'
                print(f"Первый шаг: {report['intent_passed']}/7. Двухшаговый разбор: {report['flow_passed']}/7; {report['status']}.", flush=True)
                print('BAN-PAIR должен честно сообщить отсутствие прежнего входа. Данные, графики и конечные ответы здесь не создаются.', flush=True)
        finally:
            tee.finish()
            if report['status'] == 'RUNNING':
                report['status'] = 'INTERRUPTED'
            report['original_model_unchanged'] = (brain._llm, brain._temperature, brain._max_tokens, brain._n_ctx) == previous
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
            print('ZIP диагностики:', archive, flush=True)
    return dict(run_dir=str(directory), archive=str(archive), report=report)
