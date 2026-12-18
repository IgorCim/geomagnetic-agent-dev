# Existing dev brain; isolated workers; unchanged exact and natural prompts.
from pathlib import Path
from urllib.request import urlopen
import hashlib, json, os, runpy, shutil, subprocess, tempfile
import agent_core as ac

assert isinstance(globals().get('brain'), ac.LlamaBrain), 'Сначала загрузи brain ячейками dev-проекта.'
qa_repo = Path(ac.__file__).resolve().parent
qa_remote = subprocess.check_output(['git','-C',str(qa_repo),'remote','get-url','origin'],text=True).strip()
assert qa_remote == 'https://github.com/IgorCim/geomagnetic-agent-dev.git', 'Нужна dev-копия.'
REVISION = '0521b29c9246da954a6bf21d7ab1df02b4f551f0'
FILES = {'tools/run_paired_language_review.py': '50b0c5565841869ca6e89d8f84d7cb08c840f51d819339b7e9fe4f7a5dbaefa8', 'tools/paired_language_cases.py': '5a0ca7b7e59681959990165d52e752dc61cf7175aa5d0c243b0cca30c6adf4e5', 'tools/paired_language_worker.py': 'd81d7406b89b1eaaad539e2fc3d357dafa1207fe9489287e7ef643c492b44029', 'tools/run_native_acceptance.py': '2ef3e5817ebd99c7b10d5da2960778b0fbe92987c89777d6a6a0acb1fbde0c50', 'tools/testing_md_cases.py': '81ff691c3f1f07e4eb40e732013ed38a72747fa0749b8cb054a084bd1b4e7ed3', 'tests/fixtures/testing_md_triplets_v2.json': '85e7b04b074a225b44d09d3fa9bd0dc2544c3bc9b491b109e37664413bf270da', 'tests/fixtures/paired_language_v1.json': '32d7c2f2b281724d4b4d04388eb6fd703796990de3a00b2116b676490e138986', 'tools/single_executor_experiment.py': '0bb699018b6417c0b6e833c1b6615c0b9f8cdd8958b17a82af0ab879f2a23f74'}
print('Оставшиеся 6 пар. Изолированный опыт: единый исполнитель. Рабочие исходники и веса не заменяются.',flush=True)
print('Новый прогон: 56 сообщений с подготовкой; 24 целевых ответа. Эталон / эксперимент × прежние / разговорные формулировки.',flush=True)
print('Нет ручных требований внутри исполнителя. Итог оценивается по реальным результатам отдельно.',flush=True)
subprocess.run(['git','-C',str(qa_repo),'fetch','--no-tags','--no-recurse-submodules','origin',REVISION],check=True)
(qa_repo/'verification').mkdir(exist_ok=True)
qa_components=Path(tempfile.mkdtemp(prefix='single_executor_components_',dir=qa_repo/'verification'))
for name,sha in FILES.items():
    with urlopen('https://raw.githubusercontent.com/IgorCim/geomagnetic-agent-dev/'+REVISION+'/'+name,timeout=60) as response:
        data=response.read()
    assert hashlib.sha256(data).hexdigest()==sha, 'Несовпадение SHA256: '+name
    path=qa_components/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
    if path.suffix=='.py':compile(data,str(path),'exec')
qa_remaining_existing=globals().get('qa_remaining_result')
if isinstance(qa_remaining_existing,dict) and qa_remaining_existing.get('archive'):
    import zipfile
    qa_saved=Path(qa_remaining_existing['archive'])
    if not qa_saved.is_file():
        raise FileNotFoundError('Сохранённый ZIP отсутствует. Повторный прогон автоматически не запускаю: '+str(qa_saved))
    with zipfile.ZipFile(qa_saved) as z:
        qa_saved_report=json.loads(z.read('report.json'))
    if (qa_saved_report.get('source_snapshots',{}).get('candidate',{}).get('revision')!=REVISION
        or set(qa_saved_report.get('selected_pairs',[]))!={'TOOL-01','TOOL-03','TOOL-05','TOOL-18','CONTEXT-18','CONTEXT-19'}):
        raise ValueError('Сохранённый прогон относится к другому кандидату или набору; новый автоматически не запускается.')
    print('Использую уже сохранённый прогон. Новых обращений к модели: 0.',flush=True)
else:
    for name in ('demo','qa_download'):
        ui=globals().get(name)
        if ui is not None:ui.close()
    qa_run=runpy.run_path(str(qa_components/'tools/run_paired_language_review.py'))
    qa_remaining_result=qa_run['run'](brain,repository=qa_repo,corpus_kind='testing_md',candidate_revision=REVISION,
                               only_pairs=['TOOL-01','TOOL-03','TOOL-05','TOOL-18','CONTEXT-18','CONTEXT-19'],compact=True,experiment='single_executor_v1')
qa_output_root=Path('/kaggle/working') if Path('/kaggle/working').is_dir() else qa_repo
qa_remaining_download_path=qa_output_root/('single_executor_remaining_evidence_'+Path(qa_remaining_result['run_dir']).name+'.zip')
qa_analyzer_url='https://raw.githubusercontent.com/IgorCim/geomagnetic-agent-dev/63b264dc81bfb99d88a9c9f8668ab75f66ef3c57/tools/analyze_paired_zip.py'
with urlopen(qa_analyzer_url,timeout=60) as response:
    qa_analyzer_code=response.read()
assert hashlib.sha256(qa_analyzer_code).hexdigest()=='6c5180fa44a3b37dfb7355f7b8c15e9bf7088c164aaca91c2503cc4eef266c8f', 'SHA256 авторазбора не совпал.'
qa_analyzer={}
exec(compile(qa_analyzer_code,'automatic_zip_analysis','exec'),qa_analyzer)
try:
    qa_remaining_auto_review=qa_analyzer['copy_with_review'](qa_remaining_result['archive'],qa_remaining_download_path)
except Exception:
    print('Авторазбор не завершён; исходный ZIP сохранён:',qa_remaining_result['archive'],flush=True)
    raise
print('Результаты:',qa_remaining_result['run_dir'],flush=True)
print('Сохрани ZIP до завершения сеанса:',qa_remaining_download_path,flush=True)
print('В Kaggle: панель Output → обновить список → скачать этот ZIP.',flush=True)
print('Общий PASS агенту не выдан. Пришли краткую сводку и сохрани ZIP.',flush=True)
