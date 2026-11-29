# Diagnostic only: frozen inputs, no planner or prompt changes.
import hashlib
import json
from types import SimpleNamespace
from urllib.request import urlopen
import agent_core as ac

assert 'brain' in globals() and isinstance(brain, ac.LlamaBrain), 'Нужен существующий brain из dev-версии.'


def _state_get(revision, filename, expected):
    url = 'https://raw.githubusercontent.com/IgorCim/geomagnetic-agent-dev/' + revision + '/' + filename
    with urlopen(url, timeout=30) as response:
        code = response.read()
    assert hashlib.sha256(code).hexdigest() == expected, 'SHA256 не совпал: ' + filename
    return code, url


def _state_load(revision, filename, expected):
    code, url = _state_get(revision, filename, expected)
    namespace = {'__name__': 'isolated_state_probe', '__file__': url, '__source_sha256__': expected}
    exec(compile(code, url, 'exec'), namespace)
    return SimpleNamespace(**namespace)


scope_component = _state_load('a9848449fb74de5f7c76c26e39b49f8fd81423fe', 'request_scope.py', 'a45f9a3232d2bdd1f075c627be4b3fae1c1af9f249eec435d8acdd6d7fdd8416')
operation_component = _state_load('a9848449fb74de5f7c76c26e39b49f8fd81423fe', 'request_operations.py', '6781a0565c78804b31325851ad9ce4eb1e00cacbdaf3aa65aecbf39a593ed968')
scope_probe = _state_load('a9848449fb74de5f7c76c26e39b49f8fd81423fe', 'tools/probe_request_scope.py', '69e9fa01e33a666e3bf5d22635350b8a0011e1d3b2c8943411735b0e1059eec4')
flow_probe = _state_load('a9848449fb74de5f7c76c26e39b49f8fd81423fe', 'tools/probe_request_flow.py', '22b6ffdc048cde8528d10fbb8bf6b02c69641cac2a872690469da76a5b2c9954')
state_probe = _state_load('a9848449fb74de5f7c76c26e39b49f8fd81423fe', 'tools/probe_planner_state.py', '35069c076416aed5a50c590f482b26d8626dbec9621cffe6cc36cbcffc8adc9a')
recorded_failure = json.loads(_state_get('a9848449fb74de5f7c76c26e39b49f8fd81423fe', 'docs/evidence/request_flow_failure_20261129/live_probe.json', 'a92045b2dd6d97f380daf837df746179d7021365483d9b647ad4c1a8f9c35898')[0])
assert hashlib.sha256(scope_component.SYSTEM.encode()).hexdigest() == 'a5e2bad6d28417d9657444ef3ab98ba4028cc8d8b722a98951aacda20e09db54', 'Изменился промпт первого шага.'
assert hashlib.sha256(operation_component.SYSTEM.encode()).hexdigest() == 'ef7f08570b01795adc8081c7633b874208e2ebaef35dca6471aaf5e12edc7b20', 'Изменился промпт второго шага.'
state_catalogue = json.dumps([operation_component.registry.CAPABILITIES, operation_component.registry.METRIC_PURPOSES], sort_keys=True, ensure_ascii=False)
assert hashlib.sha256(state_catalogue.encode()).hexdigest() == '02a6309949fd8336a5fd1a146b30d1ed7abc6bbb78e1fcdcad1eb90f62cb8e15', 'Изменились описания возможностей.'

for state_ui_name in ('demo', 'qa_download'):
    state_ui = globals().get(state_ui_name)
    if state_ui is not None:
        state_ui.close()
print('Промпты и каталог совпали с замороженной версией. Измеряю состояние, не меняю планировщик.', flush=True)
state_result = state_probe.run(brain, scope_component, operation_component, scope_probe, flow_probe, recorded_failure)
print('Результаты:', state_result['run_dir'], flush=True)
print('ZIP измерения:', state_result['archive'], flush=True)
