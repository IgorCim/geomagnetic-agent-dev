# Two-step diagnostic on existing brain; no setup or installed-module changes.
import hashlib
from types import SimpleNamespace
from urllib.request import urlopen
import agent_core as ac

assert 'brain' in globals() and isinstance(brain, ac.LlamaBrain), 'Нужен существующий brain из dev-версии.'
assert getattr(brain, 'supports_request_planning', False), 'Нужна dev-версия с мини-планированием.'


def _flow_load(revision, filename, expected):
    url = 'https://raw.githubusercontent.com/IgorCim/geomagnetic-agent-dev/' + revision + '/' + filename
    with urlopen(url, timeout=30) as response:
        code = response.read()
    assert hashlib.sha256(code).hexdigest() == expected, 'SHA256 не совпал: ' + filename
    namespace = {'__name__': 'isolated_request_component', '__file__': url, '__source_sha256__': expected}
    exec(compile(code, url, 'exec'), namespace)
    return SimpleNamespace(**namespace)


scope_component = _flow_load('96d23c27012815f0b9a2626143cf344beacd0cfd', 'request_scope.py', 'a45f9a3232d2bdd1f075c627be4b3fae1c1af9f249eec435d8acdd6d7fdd8416')
operation_component = _flow_load('96d23c27012815f0b9a2626143cf344beacd0cfd', 'request_operations.py', '6781a0565c78804b31325851ad9ce4eb1e00cacbdaf3aa65aecbf39a593ed968')
scope_probe = _flow_load('96d23c27012815f0b9a2626143cf344beacd0cfd', 'tools/probe_request_scope.py', '69e9fa01e33a666e3bf5d22635350b8a0011e1d3b2c8943411735b0e1059eec4')
flow_probe = _flow_load('96d23c27012815f0b9a2626143cf344beacd0cfd', 'tools/probe_request_flow.py', '2677fe89490720d2ea07c9a8f6d9ac09f47f2660db97e2ccefde108a18008d59')

for flow_ui_name in ('demo', 'qa_download'):
    flow_ui = globals().get(flow_ui_name)
    if flow_ui is not None:
        flow_ui.close()
print('Проверяю два последовательных шага. Установленный агент и веса не заменяются.', flush=True)
flow_result = flow_probe.run(brain, scope_component, operation_component, scope_probe)
print('Результаты:', flow_result['run_dir'], flush=True)
print('ZIP диагностики:', flow_result['archive'], flush=True)
