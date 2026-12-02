# Selection-only diagnosis on the already-loaded dev brain and actual saved inputs.
from pathlib import Path
from urllib.request import urlopen
import hashlib
import json
import runpy
import subprocess
import tempfile
import agent_core as ac

assert isinstance(globals().get('brain'), ac.LlamaBrain), 'Нужен уже загруженный dev-brain.'
qa_selection_repo = Path(ac.__file__).resolve().parent
qa_selection_origin = subprocess.check_output(
    ['git','-C',str(qa_selection_repo),'remote','get-url','origin'], text=True).strip()
assert qa_selection_origin == 'https://github.com/IgorCim/geomagnetic-agent-dev.git', 'Работаем только с dev-копией.'

qa_selection_previous = globals().get('qa_pair_result') or {}
qa_selection_run = Path(qa_selection_previous.get('run_dir') or
    '/kaggle/working/geomagnetic_dev_ojx_wbxb/verification/paired_language_pvaipeh4').resolve()
assert (qa_selection_run/'model_calls').is_dir() and (qa_selection_run/'report.json').is_file(), (
    'Нужны сохранённые model_calls и report.json последнего сравнительного прогона. '
    'Не перезапускай большой тест: сначала проверь наличие его папки или ZIP.'
)
qa_selection_report = json.loads((qa_selection_run/'report.json').read_text(encoding='utf-8'))
assert qa_selection_report.get('source_snapshots',{}).get('candidate',{}).get('revision') == (
    '5d662d2837bdab6d41aadb1af20be2675d05abad'
), 'Выбрана папка другого прогона; нужен кандидат 5d662d2.'

qa_selection_url = 'https://raw.githubusercontent.com/IgorCim/geomagnetic-agent-dev/2bfd69c6271bf40017cd669721e11978958185a8/tools/probe_native_selection_transport.py'
with urlopen(qa_selection_url, timeout=60) as qa_selection_response:
    qa_selection_code = qa_selection_response.read()
assert hashlib.sha256(qa_selection_code).hexdigest() == '5a2c73910dd0c429e60b69d1317e310f6b187aebce72d83b146b03228914027e', 'SHA256 диагностики не совпал.'
compile(qa_selection_code, 'probe_native_selection_transport.py', 'exec')
qa_selection_parent = qa_selection_repo/'verification'
qa_selection_parent.mkdir(exist_ok=True)
qa_selection_component = Path(tempfile.mkdtemp(prefix='selection_probe_component_',dir=qa_selection_parent))
qa_selection_script = qa_selection_component/'probe_native_selection_transport.py'
qa_selection_script.write_bytes(qa_selection_code)
qa_selection_module = runpy.run_path(str(qa_selection_script))
qa_selection_module['load_cases'](qa_selection_run)  # all actual inputs must exist before inference
for qa_selection_ui_name in ('demo','qa_download'):
    qa_selection_ui = globals().get(qa_selection_ui_name)
    if qa_selection_ui is not None:
        qa_selection_ui.close()
print('Читаю реальные сохранённые входы. Промпты, каталог, исходники агента и веса не меняются.', flush=True)
qa_selection_result = qa_selection_module['run'](brain, qa_selection_run)
print('Результаты:', qa_selection_result['run_dir'], flush=True)
print('ZIP диагностики:', qa_selection_result['archive'], flush=True)
