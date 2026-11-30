# Existing dev brain only. Installs a diagnostic package, never replaces agent modules.
from pathlib import Path
from urllib.request import urlopen
import hashlib
import json
import runpy
import subprocess
import tempfile
import agent_core as ac

assert 'brain' in globals() and isinstance(brain, ac.LlamaBrain), 'Сначала загрузи brain обычными ячейками.'
qa_pair_root = Path(ac.__file__).resolve().parent
qa_pair_remote = subprocess.check_output(['git', '-C', str(qa_pair_root), 'remote', 'get-url', 'origin'], text=True).strip()
assert qa_pair_remote == 'https://github.com/IgorCim/geomagnetic-agent-dev.git', 'Нужен dev-checkout; оригинал не используем.'
qa_pair_revision = 'e541d40643945522171f1c8a6deed19769320b10'
qa_pair_files = {'tools/run_paired_language_review.py': 'ac5d215944f7d4cc283fff490a39134685e2d2f095bdf4a2c7429ffddc7b1294', 'tools/paired_language_cases.py': 'b399ca472be2ed68da6be3f2c46ad0284e63c28f3d0d9971eefb24d197a4202b', 'tools/paired_language_worker.py': '3b3fc27b2024311768a1b08bd680f57aed20598275e123029d98a2264fc1cf80', 'tools/run_native_acceptance.py': '73393efb018ebc5ddaadb30e55eab44a9a55560b4fc08922fe15df495763be19', 'tests/fixtures/paired_language_v1.json': '32d7c2f2b281724d4b4d04388eb6fd703796990de3a00b2116b676490e138986'}
qa_pair_parent = qa_pair_root / 'verification'
qa_pair_parent.mkdir(exist_ok=True)
qa_pair_components = Path(tempfile.mkdtemp(prefix='paired_review_components_', dir=qa_pair_parent))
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
for qa_pair_ui_name in ('demo', 'qa_download'):
    qa_pair_ui = globals().get(qa_pair_ui_name)
    if qa_pair_ui is not None:
        print('Закрываю интерфейс:', qa_pair_ui_name, flush=True)
        qa_pair_ui.close()
qa_pair_module = runpy.run_path(str(qa_pair_components / 'tools/run_paired_language_review.py'))
qa_pair_result = qa_pair_module['run'](brain, repository=qa_pair_root)
print('Все результаты:', qa_pair_result['run_dir'], flush=True)
print('ZIP журналов:', qa_pair_result['archive'], flush=True)
