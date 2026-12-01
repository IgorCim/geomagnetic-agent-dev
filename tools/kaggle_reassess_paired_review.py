# Saved-file reassessment only: no brain, model loading or data downloads.
from pathlib import Path
from urllib.request import urlopen
import hashlib
import os
import subprocess
import sys
import tempfile

qa_regrade_run = Path(globals().get('QA_REVIEW_RUN_DIR', '/kaggle/working/geomagnetic_dev_hi5upxcm/verification/paired_language__lbquh8r')).resolve()
assert (qa_regrade_run / 'report.json').is_file(), 'Не найден сохранённый report.json. Укажи QA_REVIEW_RUN_DIR из предыдущего прогона.'
qa_regrade_root = qa_regrade_run.parent.parent
qa_regrade_remote = subprocess.check_output(['git','-C',str(qa_regrade_root),'remote','get-url','origin'],text=True).strip()
assert qa_regrade_remote == 'https://github.com/IgorCim/geomagnetic-agent-dev.git', 'Нужны результаты dev-копии.'
qa_regrade_revision = '3419a2245fd4cf9e3859327bf0d11bcfbcb45d09'
qa_regrade_files = {'tools/run_paired_language_review.py': 'e0d7aaecd76d54e8da0e77b82b30c447ba20703318c37a811907ddffc932293c', 'tools/paired_language_cases.py': '9f6bfb8280eef06a3f5cdbf1761f67330646091ffa4adf2a40862ab96b6a4e58', 'tools/paired_language_worker.py': '1696630aeabbdb0a0835e434ed24d79b201f08cc3daf7d96398df02089ab388b', 'tools/run_native_acceptance.py': '2ef3e5817ebd99c7b10d5da2960778b0fbe92987c89777d6a6a0acb1fbde0c50', 'tools/testing_md_cases.py': '8e47cb313ba0b6726c271aa204f1a05c087d1af3c47d809bb64802b7cbcc1c00', 'tools/reassess_paired_review.py': 'b29b17cdad639976877177b8034524b2fd01f98fb2bc63ce3b6bcf5e3fbcebf5', 'tests/fixtures/paired_language_v1.json': '32d7c2f2b281724d4b4d04388eb6fd703796990de3a00b2116b676490e138986', 'tests/fixtures/testing_md_triplets_v2.json': '85e7b04b074a225b44d09d3fa9bd0dc2544c3bc9b491b109e37664413bf270da'}
qa_regrade_components = Path(tempfile.mkdtemp(prefix='regrade_components_',dir=qa_regrade_root / 'verification'))
print('Переоценка сохранённых файлов. Новых вызовов Qwen не будет.',flush=True)
for qa_regrade_name,qa_regrade_sha in qa_regrade_files.items():
    with urlopen('https://raw.githubusercontent.com/IgorCim/geomagnetic-agent-dev/'+qa_regrade_revision+'/'+qa_regrade_name,timeout=30) as qa_regrade_response:
        qa_regrade_code = qa_regrade_response.read()
    assert hashlib.sha256(qa_regrade_code).hexdigest()==qa_regrade_sha, 'SHA256 не совпал: '+qa_regrade_name
    qa_regrade_path = (qa_regrade_components / qa_regrade_name).resolve()
    assert qa_regrade_path.is_relative_to(qa_regrade_components.resolve())
    qa_regrade_path.parent.mkdir(parents=True,exist_ok=True)
    qa_regrade_path.write_bytes(qa_regrade_code)
    if qa_regrade_path.suffix=='.py':compile(qa_regrade_code,str(qa_regrade_path),'exec')
qa_regrade_environment = os.environ.copy()
qa_regrade_environment.update(PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1',GRADIO_ANALYTICS_ENABLED='False')
qa_regrade_entry = "import sys,runpy;sys.path.insert(0,sys.argv[1]);runpy.run_path(sys.argv[2])['reassess'](sys.argv[3])"
qa_regrade_process = subprocess.Popen([sys.executable,'-B','-u','-c',qa_regrade_entry,str(qa_regrade_root),str(qa_regrade_components/'tools/reassess_paired_review.py'),str(qa_regrade_run)],env=qa_regrade_environment,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
for qa_regrade_line in qa_regrade_process.stdout:print(qa_regrade_line,end='',flush=True)
assert qa_regrade_process.wait()==0, 'Переоценка остановлена: смотри причину выше.'
