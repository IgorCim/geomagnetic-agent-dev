# Existing dev brain only. Focused historical/current comparison; no source or weight replacement.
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
qa_pair_revision = 'ca2e71153a3c1f95712e6f4c17ba1ddfc1d3449a'
qa_pair_candidate = qa_pair_revision
qa_pair_files = {'tools/run_paired_language_review.py': '9598490fc211f0d7354c167dbe184d4667390a1f2590eb8d6aee89e927676547', 'tools/paired_language_cases.py': '5a0ca7b7e59681959990165d52e752dc61cf7175aa5d0c243b0cca30c6adf4e5', 'tools/paired_language_worker.py': '1696630aeabbdb0a0835e434ed24d79b201f08cc3daf7d96398df02089ab388b', 'tools/run_native_acceptance.py': '2ef3e5817ebd99c7b10d5da2960778b0fbe92987c89777d6a6a0acb1fbde0c50', 'tools/testing_md_cases.py': '81ff691c3f1f07e4eb40e732013ed38a72747fa0749b8cb054a084bd1b4e7ed3', 'tools/reassess_paired_review.py': 'b29b17cdad639976877177b8034524b2fd01f98fb2bc63ce3b6bcf5e3fbcebf5', 'tests/fixtures/paired_language_v1.json': '32d7c2f2b281724d4b4d04388eb6fd703796990de3a00b2116b676490e138986', 'tests/fixtures/testing_md_triplets_v2.json': '85e7b04b074a225b44d09d3fa9bd0dc2544c3bc9b491b109e37664413bf270da'}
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
for qa_pair_ui_name in ('demo', 'qa_download'):
    qa_pair_ui = globals().get(qa_pair_ui_name)
    if qa_pair_ui is not None:
        print('Закрываю интерфейс:', qa_pair_ui_name, flush=True)
        qa_pair_ui.close()
qa_pair_module = runpy.run_path(str(qa_pair_components / 'tools/run_paired_language_review.py'))
print('Короткое сравнение: 36 сообщений, 12 целевых. Три прежних задания × точный/разговорный текст × эталон/кандидат.', flush=True)
qa_pair_result = qa_pair_module['run'](brain, repository=qa_pair_root, corpus_kind='testing_md', candidate_revision=qa_pair_candidate, only_pairs=['TOOL-05','TOOL-18','CONTEXT-19'])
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
    print('СКАЧАЙ ЭТОТ ZIP ДО ЗАВЕРШЕНИЯ СЕАНСА:',qa_pair_download_copy,flush=True)
except OSError as qa_pair_copy_error:
    print('Дополнительная копия не создана; основной ZIP сохранён:',qa_pair_result['archive'],type(qa_pair_copy_error).__name__,flush=True)

print('Итоги по целевым сообщениям:', json.dumps(qa_pair_result['report']['counts'], ensure_ascii=False), flush=True)
print('Короткая проверка не заменяет полную приёмку. Пришли вывод ячейки и сохрани ZIP.', flush=True)
