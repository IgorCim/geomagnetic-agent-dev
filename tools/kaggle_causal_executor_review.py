# Causal experiment only. Existing loaded dev brain; no model/source replacement.
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from urllib.request import urlopen
import agent_core as ac

assert 'brain' in globals() and isinstance(brain, ac.LlamaBrain), 'Нужен уже загруженный brain из dev-копии.'
causal_root = Path(ac.__file__).resolve().parent
causal_remote = subprocess.check_output(['git', '-C', str(causal_root), 'remote', 'get-url', 'origin'], text=True).strip().rstrip('/')
assert causal_remote in ('https://github.com/IgorCim/geomagnetic-agent-dev.git', 'https://github.com/IgorCim/geomagnetic-agent-dev', 'git@github.com:IgorCim/geomagnetic-agent-dev.git'), 'Нужен dev-checkout; в оригинале диагностика не запускается.'
assert hashlib.sha256(ac.SYSTEM_PROMPT.encode()).hexdigest() == '579a3f739c089ea89ed7259a796ee568e11a35a0d5ed700a103662c28b73d3a3', 'Основной промпт отличается от проверенной версии; сравнение остановлено.'


def causal_component(filename, expected):
    url = 'https://raw.githubusercontent.com/IgorCim/geomagnetic-agent-dev/0ad053a00a609e4ff181b758e46be52d3480e9c9/' + filename
    with urlopen(url, timeout=30) as response:
        code = response.read()
    assert hashlib.sha256(code).hexdigest() == expected, 'SHA256 не совпал: ' + filename
    namespace = dict(__name__='isolated_causal_component', __file__=url)
    exec(compile(code, url, 'exec'), namespace)
    return SimpleNamespace(**namespace)


causal_runtime = causal_component('request_runtime.py', 'c34732ba85ab16025992121fc9b508d4519dcce4ec90d724abe4c004da233d58')
causal_lab = causal_component('tools/probe_causal_executor.py', '27c644f88d1f40b02bbdfd4030191185e545b971c631142d86fbd7bad6f3eed7')
causal_prompts = [dict(id=c['id'], prompt=c['prompt']) for c in causal_lab.cases(causal_root)]
assert hashlib.sha256(json.dumps(causal_prompts, ensure_ascii=False, sort_keys=True).encode()).hexdigest() == '175f41df0d4ecd98395d2032907228bad6d4128ed6fba7fe19c3f65010652b9d', 'Исходные человеческие запросы изменились; сравнение остановлено.'
for causal_ui_name in ('demo', 'qa_download'):
    causal_ui = globals().get(causal_ui_name)
    if causal_ui is not None:
        causal_ui.close()
print('Запускаю причинную проверку исполнителя: 3 запроса × 3 пути. Исходный brain и файлы агента не заменяются.', flush=True)
causal_result = causal_lab.run(brain, causal_runtime)
print('Все конечные ответы и вызовы:', causal_result['run_dir'], flush=True)
print('CSV и ZIP доказательств:', causal_result['archive'], flush=True)
