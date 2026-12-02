# New isolated selection experiment. No historical run directory is needed.
from pathlib import Path
from urllib.request import urlopen
import hashlib
import runpy
import subprocess
import tempfile
import agent_core as ac

assert isinstance(globals().get('brain'),ac.LlamaBrain), 'Сначала загрузи dev-brain обычными ячейками.'
qa_fresh_repo=Path(ac.__file__).resolve().parent
qa_fresh_origin=subprocess.check_output(['git','-C',str(qa_fresh_repo),'remote','get-url','origin'],text=True).strip()
assert qa_fresh_origin=='https://github.com/IgorCim/geomagnetic-agent-dev.git', 'Работаем только с dev-копией.'
qa_fresh_revision='20cd4e8947c6081b52551425fa46f2a1dd172375'
qa_fresh_files={'tools/probe_fresh_selection_transport.py': 'bf8161a9cb225b6784b2c31ec7807175f134a754a8e81240852332df0c86e059', 'tools/probe_native_selection_transport.py': '5a2c73910dd0c429e60b69d1317e310f6b187aebce72d83b146b03228914027e', 'tests/fixtures/testing_md_triplets_v2.json': '85e7b04b074a225b44d09d3fa9bd0dc2544c3bc9b491b109e37664413bf270da', 'tests/fixtures/native_selection_schema_5d662d2.json': '70ed0b54cdd79f801c235d7e6f1e9cfbc83cc35f50a00cfcd53655a456eef917'}
qa_fresh_parent=qa_fresh_repo/'verification'
qa_fresh_parent.mkdir(exist_ok=True)
qa_fresh_components=Path(tempfile.mkdtemp(prefix='fresh_selection_components_',dir=qa_fresh_parent))
for qa_fresh_name,qa_fresh_sha in qa_fresh_files.items():
    qa_fresh_url='https://raw.githubusercontent.com/IgorCim/geomagnetic-agent-dev/'+qa_fresh_revision+'/'+qa_fresh_name
    with urlopen(qa_fresh_url,timeout=60) as qa_fresh_response:
        qa_fresh_code=qa_fresh_response.read()
    assert hashlib.sha256(qa_fresh_code).hexdigest()==qa_fresh_sha, 'SHA256 не совпал: '+qa_fresh_name
    qa_fresh_path=qa_fresh_components/qa_fresh_name
    qa_fresh_path.parent.mkdir(parents=True,exist_ok=True)
    qa_fresh_path.write_bytes(qa_fresh_code)
    if qa_fresh_path.suffix=='.py':compile(qa_fresh_code,str(qa_fresh_path),'exec')
qa_fresh_module=runpy.run_path(str(qa_fresh_components/'tools/probe_fresh_selection_transport.py'))
qa_fresh_module['inputs']()  # frozen questions and catalogue must validate before inference
for qa_fresh_ui_name in ('demo','qa_download'):
    qa_fresh_ui=globals().get(qa_fresh_ui_name)
    if qa_fresh_ui is not None:qa_fresh_ui.close()
print('Запускаю новую короткую проверку без истории чата. Прежняя папка прогона не нужна.',flush=True)
qa_fresh_result=qa_fresh_module['run'](brain,output_parent=qa_fresh_parent)
print('Результаты:',qa_fresh_result['run_dir'],flush=True)
print('Скачай ZIP диагностики:',qa_fresh_result['archive'],flush=True)
