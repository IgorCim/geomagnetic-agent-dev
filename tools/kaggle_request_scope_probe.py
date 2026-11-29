# Isolated requested-work probe on the existing brain; do not rerun setup.
import hashlib
from types import SimpleNamespace
from urllib.request import urlopen
import agent_core as ac

assert 'brain' in globals() and isinstance(brain, ac.LlamaBrain), 'Нужен уже загруженный brain из dev-версии.'
assert getattr(brain, 'supports_request_planning', False), 'Нужна dev-версия с мини-планировщиком.'


def _scope_load(revision, filename, expected):
    url = 'https://raw.githubusercontent.com/IgorCim/geomagnetic-agent-dev/' + revision + '/' + filename
    with urlopen(url, timeout=30) as response:
        code = response.read()
    assert hashlib.sha256(code).hexdigest() == expected, 'SHA256 не совпал: ' + filename
    namespace = {'__name__': 'isolated_scope_component', '__file__': url, '__source_sha256__': expected}
    exec(compile(code, url, 'exec'), namespace)
    return SimpleNamespace(**namespace)


scope_component = _scope_load('ade151654e0da9b7f4f0ded6d2d70037dbbad7d9', 'request_scope.py', '091da18166bb90461a6d1d8b72af80b3c64a20f9db9bf3a5749c6958d4821d32')
scope_probe = _scope_load('ade151654e0da9b7f4f0ded6d2d70037dbbad7d9', 'tools/probe_request_scope.py', 'e01703801e92d120e687ed56635da66a9f5ae17906a751f29af3b7543ada44fb')

for scope_ui_name in ('demo', 'qa_download'):
    scope_ui = globals().get(scope_ui_name)
    if scope_ui is not None:
        scope_ui.close()
print('Проверяю смысл отдельно от каталога инструментов. Установленный агент и веса не заменяются.', flush=True)
scope_result = scope_probe.run(brain, scope_component)
print('Результаты:', scope_result['run_dir'], flush=True)
print('ZIP диагностики:', scope_result['archive'], flush=True)
