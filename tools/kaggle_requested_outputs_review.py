# Existing dev brain only. Registered requested work; frozen historical triplets; compact console.
from pathlib import Path
from urllib.request import urlopen
import hashlib
import json
import runpy
import subprocess
import shutil
import os
import tempfile
import agent_core as ac

assert 'brain' in globals() and isinstance(brain, ac.LlamaBrain), 'Сначала загрузи brain обычными ячейками.'
qa_pair_root = Path(ac.__file__).resolve().parent
qa_pair_remote = subprocess.check_output(['git', '-C', str(qa_pair_root), 'remote', 'get-url', 'origin'], text=True).strip()
assert qa_pair_remote == 'https://github.com/IgorCim/geomagnetic-agent-dev.git', 'Нужен dev-checkout; оригинал не используем.'
qa_pair_revision = '406a24ad62fa664a23e0066570afc5eb5f5c3eab'
qa_pair_candidate = qa_pair_revision
qa_pair_files = {'tools/run_paired_language_review.py': '5f312bb4b46475c872f23f44e68d945bc0c8ac1b54be79c4be0fc08de48e8737', 'tools/paired_language_cases.py': '5a0ca7b7e59681959990165d52e752dc61cf7175aa5d0c243b0cca30c6adf4e5', 'tools/paired_language_worker.py': '1696630aeabbdb0a0835e434ed24d79b201f08cc3daf7d96398df02089ab388b', 'tools/run_native_acceptance.py': '2ef3e5817ebd99c7b10d5da2960778b0fbe92987c89777d6a6a0acb1fbde0c50', 'tools/testing_md_cases.py': '81ff691c3f1f07e4eb40e732013ed38a72747fa0749b8cb054a084bd1b4e7ed3', 'tools/reassess_paired_review.py': 'b29b17cdad639976877177b8034524b2fd01f98fb2bc63ce3b6bcf5e3fbcebf5', 'tests/fixtures/paired_language_v1.json': '32d7c2f2b281724d4b4d04388eb6fd703796990de3a00b2116b676490e138986', 'tests/fixtures/testing_md_triplets_v2.json': '85e7b04b074a225b44d09d3fa9bd0dc2544c3bc9b491b109e37664413bf270da', 'tools/check_review_grammar.py': '10715bc523b17529986717b8bbf88dce339b2634d78867e2e22533295d085334', 'test_executor_envelope_probe.py': 'd374d8dfe58055c044e56b5e7bbd1539ebf984c9210c75e1cdbefe10b8ae5209', 'tools/probe_executor_envelope.py': 'e2dbca963a89972f3bd1f4eba85834c22ea742bedeaa769dc2e28a27d625ee09', 'tests/fixtures/executor_envelope_v1.json': 'a026a803b2536e796f27a7d217932894a93958e4e2f6d0f19fd83aea15f69b42', 'tests/fixtures/registered_work_runtime_schemas.json': '59a2c8de68891e0355db2298eeff97b4c5d73a0aa5f17a76c84cd04a9395cb60'}
# Fetch Git objects only; do not checkout or replace loaded Python files.
if subprocess.run(['git','-C',str(qa_pair_root),'cat-file','-e',qa_pair_candidate+'^{commit}'],
                  capture_output=True).returncode:
    print('Получаю Git-снимок кандидата; установленные файлы агента не меняются.', flush=True)
    subprocess.run(['git','-C',str(qa_pair_root),'fetch','--no-tags','--no-recurse-submodules',
                    'origin',qa_pair_candidate], check=True)
qa_pair_parent = qa_pair_root / 'verification'
qa_pair_parent.mkdir(exist_ok=True)
qa_pair_components = Path(tempfile.mkdtemp(prefix='paired_candidate_components_', dir=qa_pair_parent))
print('Скачиваю отдельный сравнитель. Исходники установленного агента и веса не заменяются.', flush=True)
for qa_pair_name, qa_pair_sha in qa_pair_files.items():
    qa_pair_url = 'https://raw.githubusercontent.com/IgorCim/geomagnetic-agent-dev/' + qa_pair_revision + '/' + qa_pair_name
    with urlopen(qa_pair_url, timeout=30) as qa_pair_response:
        qa_pair_code = qa_pair_response.read()
    assert hashlib.sha256(qa_pair_code).hexdigest() == qa_pair_sha, 'SHA256 не совпал: ' + qa_pair_name
    qa_pair_path = (qa_pair_components / qa_pair_name).resolve()
    assert qa_pair_path.is_relative_to(qa_pair_components.resolve())
    qa_pair_path.parent.mkdir(parents=True, exist_ok=True)
    qa_pair_path.write_bytes(qa_pair_code)
    if qa_pair_path.suffix == '.py':
        compile(qa_pair_code, str(qa_pair_path), 'exec')
# No model calls: check the changed grammar and the two runtime tests blocked on Windows.
import xml.etree.ElementTree as qa_xml
import zipfile as qa_zip
qa_runtime_dir = Path(tempfile.mkdtemp(prefix='requested_outputs_runtime_', dir=qa_pair_parent))
qa_native_probe = runpy.run_path(str(qa_pair_components / 'tools/check_review_grammar.py'))['probe']
qa_grammar_schemas = json.loads((qa_pair_components / 'tests/fixtures/registered_work_runtime_schemas.json').read_text(encoding='utf-8'))
qa_runtime_report = {'candidate': qa_pair_candidate, 'scope': 'Native parser and frozen formatter controls; zero model calls.', 'grammars': {}}
for qa_grammar_name, qa_grammar_schema in qa_grammar_schemas.items():
    qa_grammar_result = qa_native_probe(qa_grammar_schema, timeout=30)
    qa_runtime_report['grammars'][qa_grammar_name] = qa_grammar_result
    print('Грамматика:', qa_grammar_name, 'PASS' if qa_grammar_result.get('accepted') and qa_grammar_result.get('returncode') == 0 else 'FAIL', flush=True)
qa_runtime_env = os.environ.copy()
qa_runtime_env.update(PYTHONPATH=str(qa_pair_root), PYTHONDONTWRITEBYTECODE='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', GRADIO_ANALYTICS_ENABLED='False')
try:
    qa_renderer = subprocess.run([__import__('sys').executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider', str(qa_pair_components / 'test_executor_envelope_probe.py') + '::test_actual_llama_chat_renderer_preserves_prompt_but_changes_argument_boundary', '--junitxml=' + str(qa_runtime_dir / 'renderer.xml')], cwd=qa_pair_components, env=qa_runtime_env, capture_output=True, text=True, timeout=120)
    (qa_runtime_dir / 'renderer.log').write_text(qa_renderer.stdout + qa_renderer.stderr, encoding='utf-8')
    qa_renderer_cases = qa_xml.parse(qa_runtime_dir / 'renderer.xml').findall('.//testcase')
    qa_renderer_passed = qa_renderer.returncode == 0 and len(qa_renderer_cases) == 2 and all(c.find('failure') is None and c.find('error') is None and c.find('skipped') is None for c in qa_renderer_cases)
    qa_runtime_report['renderer'] = {'passed': qa_renderer_passed, 'returncode': qa_renderer.returncode, 'tests': len(qa_renderer_cases)}
except (subprocess.TimeoutExpired, OSError, qa_xml.ParseError) as qa_runtime_error:
    qa_runtime_report['renderer'] = {'passed': False, 'error': str(qa_runtime_error)}
qa_runtime_ok = all(v.get('accepted') and v.get('returncode') == 0 for v in qa_runtime_report['grammars'].values()) and qa_runtime_report['renderer']['passed']
qa_runtime_report['status'] = 'PASS' if qa_runtime_ok else 'FAIL'
(qa_runtime_dir / 'report.json').write_text(json.dumps(qa_runtime_report, ensure_ascii=False, indent=2), encoding='utf-8')
print('Нативный форматтер:', 'PASS' if qa_runtime_report['renderer']['passed'] else 'FAIL', flush=True)
if not qa_runtime_ok:
    qa_runtime_archive = shutil.make_archive(str(qa_runtime_dir), 'zip', qa_runtime_dir)
    print('Проверка остановлена до модели; сохрани ZIP:', qa_runtime_archive, flush=True)
    raise RuntimeError('Нативная проверка не прошла. Вызовов модели: 0. Журнал: ' + str(qa_runtime_dir))

for qa_pair_ui_name in ('demo', 'qa_download'):
    qa_pair_ui = globals().get(qa_pair_ui_name)
    if qa_pair_ui is not None:
        print('Закрываю интерфейс:', qa_pair_ui_name, flush=True)
        qa_pair_ui.close()
qa_pair_module = runpy.run_path(str(qa_pair_components / 'tools/run_paired_language_review.py'))
print('Полное сравнение восьми пар по TESTING.md: 84 сообщения, 32 целевых. Текущая просьба отделена от истории; обязательные результаты связаны с операциями. Системный промпт и научные схемы прежние. Точные прежние запросы и разговорный эквивалент; эталон и новый кандидат.', flush=True)
qa_pair_result = qa_pair_module['run'](brain, repository=qa_pair_root, corpus_kind='testing_md', candidate_revision=qa_pair_candidate, compact=True)
print('Все результаты:', qa_pair_result['run_dir'], flush=True)
print('ZIP журналов, HTML и проектных архивов:', qa_pair_result['archive'], flush=True)

# A distinct copy in the notebook's output root is easier to download and survives
# closing the UI; the user must still download it before discarding the session.
qa_pair_download_root=next((p for p in (Path('/kaggle/working'),Path('/content')) if p.is_dir()),qa_pair_parent)
try:
    qa_pair_fd,qa_pair_download_name=tempfile.mkstemp(prefix='geomag_qa_evidence_',suffix='.zip',dir=qa_pair_download_root)
    os.close(qa_pair_fd)
    qa_pair_download_copy=Path(qa_pair_download_name)
    shutil.copyfile(qa_pair_result['archive'],qa_pair_download_copy)
    assert hashlib.sha256(qa_pair_download_copy.read_bytes()).hexdigest()==hashlib.sha256(Path(qa_pair_result['archive']).read_bytes()).hexdigest()
    with qa_zip.ZipFile(qa_pair_download_copy, 'a', compression=qa_zip.ZIP_DEFLATED) as qa_bundle:
        for qa_runtime_file in sorted(qa_runtime_dir.iterdir()):
            if qa_runtime_file.is_file():
                qa_bundle.write(qa_runtime_file, 'runtime_preflight/' + qa_runtime_file.name)
    print('СКАЧАЙ ЭТОТ ZIP ДО ЗАВЕРШЕНИЯ СЕАНСА:',qa_pair_download_copy,flush=True)
except OSError as qa_pair_copy_error:
    print('Дополнительная копия не создана; основной ZIP сохранён:',qa_pair_result['archive'],type(qa_pair_copy_error).__name__,flush=True)

print('Итоги по целевым сообщениям:', json.dumps(qa_pair_result['report']['counts'], ensure_ascii=False), flush=True)
print('Сравнение восьми пар не заменяет полную приёмку. Пришли вывод ячейки и сохрани ZIP.', flush=True)

for qa_archive_job in qa_pair_result['report'].get('jobs',[]):
    for qa_archive_phase in qa_archive_job.get('phases',[]):
        for qa_archive_turn in qa_archive_phase.get('turns',[]):
            if qa_archive_turn.get('role')!='target':continue
            if 'archive_errors' not in (qa_archive_turn.get('artifacts') or {}):continue
            qa_archive_receipts=[c['export_result'] for e in qa_archive_turn.get('engine_results',[])
                                 for c in (e.get('result') or {}).get('tool_calls',[])
                                 if c.get('ok') and c.get('export_result')]
            print('Доставка:',json.dumps({'source':qa_archive_job['source'],'wording':qa_archive_job['wording'],
                'check':qa_archive_turn.get('check'),
                'ZIP':[{k:r.get(k) for k in ('project','filename')} for r in qa_archive_receipts],
                'graphs_in_archive':(qa_archive_turn.get('artifacts') or {}).get('archive_members',[]),
                'missing_inputs':qa_archive_turn.get('missing_inputs',[])},ensure_ascii=False),flush=True)

for qa_job in qa_pair_result['report'].get('jobs', []):
    for qa_phase in qa_job.get('phases', []):
        for qa_turn in qa_phase.get('turns', []):
            if qa_turn.get('role') != 'target':
                continue
            qa_engines = [(e.get('result') or {}) for e in qa_turn.get('engine_results', [])]
            print('Результат:', json.dumps({'source': qa_job['source'], 'wording': qa_job['wording'], 'case': qa_turn.get('id'), 'required_tools': [(e.get('request_plan') or {}).get('required_tools') for e in qa_engines], 'outputs': [(e.get('request_plan') or {}).get('outputs') for e in qa_engines], 'actual_tools': [[c.get('tool') for c in e.get('tool_calls', []) if c.get('executed', True)] for e in qa_engines], 'check': qa_turn.get('check')}, ensure_ascii=False), flush=True)

# Preparation is visible when a target fails, so a missed plot cannot be
# mistaken for a ZIP-writer failure. This changes console diagnostics only.
for qa_job in qa_pair_result['report'].get('jobs', []):
    for qa_phase in qa_job.get('phases', []):
        qa_failed = any(t.get('role') == 'target' and (t.get('check') or {}).get('status') in ('FAIL','BLOCKED_INPUT') for t in qa_phase.get('turns', []))
        qa_setup = []
        if not qa_failed:
            continue
        for qa_turn in qa_phase.get('turns', []):
            if qa_turn.get('role') != 'setup':
                continue
            qa_engines = [(e.get('result') or {}) for e in qa_turn.get('engine_results', [])]
            qa_setup.append({'case': qa_turn.get('id'), 'ok': [e.get('ok') for e in qa_engines], 'required_tools': [(e.get('request_plan') or {}).get('required_tools') for e in qa_engines], 'outputs': [(e.get('request_plan') or {}).get('outputs') for e in qa_engines], 'actual_tools': [[c.get('tool') for c in e.get('tool_calls', []) if c.get('executed', True)] for e in qa_engines], 'plot_count': sum(len(e.get('plots') or []) for e in qa_engines)})
        if qa_setup:
            print('Подготовка:', json.dumps({'source': qa_job['source'], 'wording': qa_job['wording'], 'phase': qa_phase.get('id'), 'steps': qa_setup}, ensure_ascii=False), flush=True)
