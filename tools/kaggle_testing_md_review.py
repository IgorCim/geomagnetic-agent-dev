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
qa_pair_revision = '3419a2245fd4cf9e3859327bf0d11bcfbcb45d09'
qa_pair_files = {'tools/run_paired_language_review.py': 'e0d7aaecd76d54e8da0e77b82b30c447ba20703318c37a811907ddffc932293c', 'tools/paired_language_cases.py': '9f6bfb8280eef06a3f5cdbf1761f67330646091ffa4adf2a40862ab96b6a4e58', 'tools/paired_language_worker.py': '1696630aeabbdb0a0835e434ed24d79b201f08cc3daf7d96398df02089ab388b', 'tools/run_native_acceptance.py': '2ef3e5817ebd99c7b10d5da2960778b0fbe92987c89777d6a6a0acb1fbde0c50', 'tools/testing_md_cases.py': '8e47cb313ba0b6726c271aa204f1a05c087d1af3c47d809bb64802b7cbcc1c00', 'tools/reassess_paired_review.py': 'b29b17cdad639976877177b8034524b2fd01f98fb2bc63ce3b6bcf5e3fbcebf5', 'tests/fixtures/paired_language_v1.json': '32d7c2f2b281724d4b4d04388eb6fd703796990de3a00b2116b676490e138986', 'tests/fixtures/testing_md_triplets_v2.json': '85e7b04b074a225b44d09d3fa9bd0dc2544c3bc9b491b109e37664413bf270da'}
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
qa_pair_result = qa_pair_module['run'](brain, repository=qa_pair_root, corpus_kind='testing_md')
print('Все результаты:', qa_pair_result['run_dir'], flush=True)
print('ZIP журналов:', qa_pair_result['archive'], flush=True)
