# Locate exact saved inputs before selection-only inference. Never replaces agent modules.
from pathlib import Path
from urllib.request import urlopen
import hashlib
import runpy
import subprocess
import tempfile
import agent_core as ac

assert isinstance(globals().get('brain'), ac.LlamaBrain), 'Нужен уже загруженный dev-brain.'
qa_selection_repo = Path(ac.__file__).resolve().parent
qa_selection_origin = subprocess.check_output(
    ['git','-C',str(qa_selection_repo),'remote','get-url','origin'], text=True).strip()
assert qa_selection_origin == 'https://github.com/IgorCim/geomagnetic-agent-dev.git', 'Работаем только с dev-копией.'
qa_selection_parent = qa_selection_repo/'verification'
qa_selection_parent.mkdir(exist_ok=True)
qa_selection_components = Path(tempfile.mkdtemp(prefix='selection_probe_component_',dir=qa_selection_parent))
qa_selection_revision = '5f3beda9a8cde7a10400c297b33667943882ccfd'
qa_selection_files = {'probe_native_selection_transport.py': '5a2c73910dd0c429e60b69d1317e310f6b187aebce72d83b146b03228914027e', 'recover_selection_inputs.py': 'eec3fedbc3ecae382c402d3b32add560be0222669d39fec8eed90dccfdcea7b4'}
qa_selection_modules = {}
for qa_selection_name,qa_selection_sha in qa_selection_files.items():
    qa_selection_url = ('https://raw.githubusercontent.com/IgorCim/geomagnetic-agent-dev/'
                        +qa_selection_revision+'/tools/'+qa_selection_name)
    with urlopen(qa_selection_url, timeout=60) as qa_selection_response:
        qa_selection_code = qa_selection_response.read()
    assert hashlib.sha256(qa_selection_code).hexdigest()==qa_selection_sha, 'SHA256 не совпал: '+qa_selection_name
    compile(qa_selection_code,qa_selection_name,'exec')
    qa_selection_script=qa_selection_components/qa_selection_name
    qa_selection_script.write_bytes(qa_selection_code)
    qa_selection_modules[qa_selection_name]=runpy.run_path(str(qa_selection_script))

qa_selection_previous=globals().get('qa_pair_result')
qa_selection_previous=qa_selection_previous if isinstance(qa_selection_previous,dict) else {}
qa_selection_explicit=globals().get('qa_selection_input')
if qa_selection_explicit:
    qa_selection_roots=[]
    qa_selection_hints=[qa_selection_explicit]
else:
    qa_selection_roots=[qa_selection_parent,Path('/kaggle/working'),Path('/kaggle/input'),Path('/content')]
    qa_selection_hints=[qa_selection_previous.get('run_dir'),qa_selection_previous.get('archive'),
                        globals().get('qa_selection_run')]
print('Ищу сохранённый прогон и ZIP; модель пока не вызывается…',flush=True)
qa_selection_recovery=qa_selection_modules['recover_selection_inputs.py']['find_inputs'](
    qa_selection_roots,qa_selection_parent,
    qa_selection_modules['probe_native_selection_transport.py']['load_cases'],qa_selection_hints)
print('Поиск:',qa_selection_recovery['status'],flush=True)
if qa_selection_recovery['status']=='FOUND':
    qa_selection_run=Path(qa_selection_recovery['selected']['path'])
    print('Найдено:',qa_selection_recovery['selected']['origin'],flush=True)
    print('Источник:',qa_selection_recovery['selected']['kind'],flush=True)
    for qa_selection_ui_name in ('demo','qa_download'):
        qa_selection_ui=globals().get(qa_selection_ui_name)
        if qa_selection_ui is not None:qa_selection_ui.close()
    qa_selection_result=qa_selection_modules['probe_native_selection_transport.py']['run'](brain,qa_selection_run)
    print('Результаты:',qa_selection_result['run_dir'],flush=True)
    print('ZIP диагностики:',qa_selection_result['archive'],flush=True)
elif qa_selection_recovery['status']=='AMBIGUOUS':
    print('Найдено несколько прогонов с разными входами. Модель не вызывалась.',flush=True)
    for qa_selection_match in qa_selection_recovery['matches']:
        print(qa_selection_match['origin'],flush=True)
    print('Укажи нужный путь: qa_selection_input = "путь к папке или ZIP", затем повтори эту ячейку.',flush=True)
else:
    print('Полные входы кандидата 5d662d2 не найдены. Модель не вызывалась.',flush=True)
    print('Проверены:',qa_selection_recovery.get('searched',[]),flush=True)
    for qa_selection_diagnostic in qa_selection_recovery.get('diagnostics',[])[:10]:
        print(qa_selection_diagnostic['path'],'—',qa_selection_diagnostic['error'],flush=True)
    print('Если ZIP скачан на компьютер, добавь его в Kaggle Input или /kaggle/working и повтори ячейку.',flush=True)
    print('Можно задать точный путь: qa_selection_input = "путь к папке или ZIP". Консольный текст не заменяет model_calls.',flush=True)
