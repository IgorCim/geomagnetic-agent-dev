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


scope_component = _scope_load('86d2ed813330c2e866403765e4252fdd9447f63b', 'request_scope.py', 'a45f9a3232d2bdd1f075c627be4b3fae1c1af9f249eec435d8acdd6d7fdd8416')
scope_probe = _scope_load('86d2ed813330c2e866403765e4252fdd9447f63b', 'tools/probe_request_scope.py', '69e9fa01e33a666e3bf5d22635350b8a0011e1d3b2c8943411735b0e1059eec4')

print('Диагностика:', scope_component.PROTOCOL, flush=True)

for scope_ui_name in ('demo', 'qa_download'):
    scope_ui = globals().get(scope_ui_name)
    if scope_ui is not None:
        scope_ui.close()
print('Проверяю смысл отдельно от каталога инструментов. Установленный агент и веса не заменяются.', flush=True)
scope_result = scope_probe.run(brain, scope_component)
print('Результаты:', scope_result['run_dir'], flush=True)
print('ZIP диагностики:', scope_result['archive'], flush=True)
