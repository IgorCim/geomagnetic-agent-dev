# Isolated request-planner diagnostic on the existing brain; do not rerun setup.
import hashlib
from types import SimpleNamespace
from urllib.request import urlopen
import agent_core as ac

assert 'brain' in globals() and isinstance(brain, ac.LlamaBrain), 'Сначала нужен уже загруженный brain из dev-версии.'
assert getattr(brain, 'supports_request_planning', False), 'Нужна dev-версия с мини-планировщиком.'


def _grounding_load(revision, filename, expected):
    url = 'https://raw.githubusercontent.com/IgorCim/geomagnetic-agent-dev/' + revision + '/' + filename
    with urlopen(url, timeout=30) as response:
        code = response.read()
    assert hashlib.sha256(code).hexdigest() == expected, 'SHA256 не совпал: ' + filename
    namespace = {'__name__': 'isolated_grounding_component', '__file__': url, '__source_sha256__': expected}
    exec(compile(code, url, 'exec'), namespace)
    return SimpleNamespace(**namespace)


grounding_baseline = _grounding_load('ab8aa2ac7ec3cb1672aebcaa6d10ab79d3b9ac07', 'request_planner.py', '5bdf89be422db98c5a79890e09c154956999bb806cf45afa2d02306ca036582f')
grounding_candidate = _grounding_load('0d448329105f9dc181ae5b845bf8349304fd6baa', 'request_planner.py', '9a28a188de8ae5981ef149eb30be79128ed1bcdb0ffcb99649ce8c7ceff9a51d')
grounding_probe = _grounding_load('0d448329105f9dc181ae5b845bf8349304fd6baa', 'tools/probe_request_grounding.py', '23f67fd5db9e03bfde27799f8d9e3d903d8fe20f2fa5b316412693772804ac0e')

assert grounding_candidate.enabled(brain), 'Мини-планировщик выключен в GEOMAG_REQUEST_PLANNER.'
for grounding_ui_name in ('demo', 'qa_download'):
    grounding_ui = globals().get(grounding_ui_name)
    if grounding_ui is not None:
        grounding_ui.close()
print('Проверяю отдельный компонент на существующем brain. Файлы установленного агента не заменяются.', flush=True)
grounding_result = grounding_probe.run(brain, grounding_candidate, grounding_baseline)
print('Результаты:', grounding_result['run_dir'], flush=True)
print('ZIP диагностики:', grounding_result['archive'], flush=True)
