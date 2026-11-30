# Existing-brain review of a general runtime; no prompt or description changes.
import hashlib
import json
from types import SimpleNamespace
from urllib.request import urlopen
import agent_core as ac

assert 'brain' in globals() and isinstance(brain, ac.LlamaBrain), 'Нужен уже загруженный brain из dev-версии.'


def _runtime_get(revision, filename, expected):
    url = 'https://raw.githubusercontent.com/IgorCim/geomagnetic-agent-dev/' + revision + '/' + filename
    with urlopen(url, timeout=30) as response:
        code = response.read()
    assert hashlib.sha256(code).hexdigest() == expected, 'SHA256 не совпал: ' + filename
    return code, url


def _runtime_load(revision, filename, expected):
    code, url = _runtime_get(revision, filename, expected)
    namespace = {'__name__': 'isolated_runtime_component', '__file__': url, '__source_sha256__': expected}
    exec(compile(code, url, 'exec'), namespace)
    return SimpleNamespace(**namespace)


scope_component = _runtime_load('112cf7f7d17c55cd602556991ff98fd783fdb38e', 'request_scope.py', 'a45f9a3232d2bdd1f075c627be4b3fae1c1af9f249eec435d8acdd6d7fdd8416')
operation_component = _runtime_load('112cf7f7d17c55cd602556991ff98fd783fdb38e', 'request_operations.py', '6781a0565c78804b31325851ad9ce4eb1e00cacbdaf3aa65aecbf39a593ed968')
policy_component = _runtime_load('112cf7f7d17c55cd602556991ff98fd783fdb38e', 'request_policy.py', '9b806863dc9192fd466a66da03a7a55bfa8b698b86c84c93cd7f664f5e18039c')
runtime_component = _runtime_load('112cf7f7d17c55cd602556991ff98fd783fdb38e', 'request_runtime.py', 'c34732ba85ab16025992121fc9b508d4519dcce4ec90d724abe4c004da233d58')
scope_probe = _runtime_load('112cf7f7d17c55cd602556991ff98fd783fdb38e', 'tools/probe_request_scope.py', '69e9fa01e33a666e3bf5d22635350b8a0011e1d3b2c8943411735b0e1059eec4')
flow_probe = _runtime_load('112cf7f7d17c55cd602556991ff98fd783fdb38e', 'tools/probe_request_flow.py', '22b6ffdc048cde8528d10fbb8bf6b02c69641cac2a872690469da76a5b2c9954')
runtime_probe = _runtime_load('112cf7f7d17c55cd602556991ff98fd783fdb38e', 'tools/probe_request_runtime.py', '8f4ad2748728309616200162651a385979a60e24151e5fe0f9e4370c1af853c2')
runtime_holdout = json.loads(_runtime_get('112cf7f7d17c55cd602556991ff98fd783fdb38e', 'tests/fixtures/planner_holdout_20261130.json', '92f34b2de7674c46231e53c7117424c2f3f2080abf1e42c26858ee8f5b6eacd5')[0])
assert hashlib.sha256(scope_component.SYSTEM.encode()).hexdigest() == 'a5e2bad6d28417d9657444ef3ab98ba4028cc8d8b722a98951aacda20e09db54', 'Изменился промпт первого шага.'
assert hashlib.sha256(operation_component.SYSTEM.encode()).hexdigest() == 'ef7f08570b01795adc8081c7633b874208e2ebaef35dca6471aaf5e12edc7b20', 'Изменился промпт второго шага.'
runtime_catalogue = json.dumps([operation_component.registry.CAPABILITIES, operation_component.registry.METRIC_PURPOSES], sort_keys=True, ensure_ascii=False)
assert hashlib.sha256(runtime_catalogue.encode()).hexdigest() == '02a6309949fd8336a5fd1a146b30d1ed7abc6bbb78e1fcdcad1eb90f62cb8e15', 'Изменились описания возможностей.'

for runtime_ui_name in ('demo', 'qa_download'):
    runtime_ui = globals().get(runtime_ui_name)
    if runtime_ui is not None:
        runtime_ui.close()
print('Промпты и каталог прежние. Проверяю общий runtime на 7 исходных и 4 новых запросах.', flush=True)
runtime_result = runtime_probe.run(brain, runtime_component, scope_component, operation_component, policy_component, scope_probe, flow_probe, runtime_holdout)
print('Результаты:', runtime_result['run_dir'], flush=True)
print('ZIP проверки:', runtime_result['archive'], flush=True)
