"""Operation planning mechanics; fixture success is not live model acceptance."""
import copy
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
import zipfile

import pytest
import agent_core as ac
import request_planner as registry
import request_scope as scope
import request_operations as operations

ROOT = Path(__file__).parent
SCOPE_PROBE = SimpleNamespace(**runpy.run_path(str(ROOT / 'tools/probe_request_scope.py')))
FLOW = runpy.run_path(str(ROOT / 'tools/probe_request_flow.py'))
RECORDED = json.loads((ROOT / 'tests/fixtures/request_scope_v3_pass.json').read_text(encoding='utf-8'))
WIRES = {row['id']: json.loads(row['decision']['raw_response']) for row in RECORDED['cases']}
WORK = {'LANG-01': ['get_statistics', 'plot_components'], 'BAN-PAIR': ['get_statistics', 'plot_components'],
        'LANG-02': ['get_statistics'], 'LANG-03': ['get_statistics'], 'ADVISOR-06': ['calculate_baseline']}


def case_intent(key='LANG-01'):
    case = next(c for c in SCOPE_PROBE.cases(ROOT) if c['id'] == key)
    intent = dict(status='ok', **scope.validate(copy.deepcopy(WIRES[key]), case['prompt'], case['context'],
                      aliases={'IRT': 'Иркутск', 'BOU': 'Боулдер'}, previous_handles=case['previous_handles']))
    return case, intent


class Backend:
    metadata = {'general.name': 'TEST FIXTURE', 'general.architecture': 'fixture'}
    chat_format = 'fixture'
    def __init__(self, *values):
        self.values = iter(values)
        self.calls = []
    def create_chat_completion(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        value = next(self.values)
        if isinstance(value, BaseException):
            raise value
        return {'choices': [{'message': {'content': json.dumps(value, ensure_ascii=False)}, 'finish_reason': 'stop'}]}


def test_real_first_phase_evidence_still_passes_its_original_strong_checks():
    assert RECORDED['scope_passed'] == 7 and RECORDED['transport_passed'] == 2
    for row in RECORDED['cases']:
        case = next(c for c in SCOPE_PROBE.cases(ROOT) if c['id'] == row['id'])
        assert SCOPE_PROBE.assess(case, row['decision'])['status'] == 'PASS'


def test_second_step_uses_whole_request_all_registered_meanings_and_keeps_boundaries():
    case, intent = case_intent()
    before = copy.deepcopy(intent)
    backend = Backend({'work': WORK['LANG-01']})
    brain = ac.LlamaBrain(backend, temperature=.17, n_ctx=16384)
    settings = (brain._llm, brain._temperature, brain._max_tokens, brain._n_ctx)
    result = operations.select(brain, intent)
    assert result['status'] == 'ok' and result['required_operations'] == WORK['LANG-01']
    call = backend.calls[0]
    payload = json.loads(call['messages'][1]['content'])
    assert payload['request'] == case['prompt'] and payload['intent']['explanation'] is False
    assert set(call['response_format']['schema']['properties']) == {'work'}
    catalogue = call['messages'][0]['content']
    assert all(name in catalogue for name in registry.CAPABILITIES)
    assert call['temperature'] == 0 and call['max_tokens'] == operations.MAX_OUTPUT_TOKENS
    assert intent == before and (brain._llm, brain._temperature, brain._max_tokens, brain._n_ctx) == settings
    assert {'fetch_observatory_data', 'calculate_derived_components'} <= set(result['dependency_tools'])
    assert not set(result['dependency_tools']) & set(result['required_operations'])


@pytest.mark.parametrize('key', ['ADVISOR-01', 'SCI-X01'])
def test_discussion_never_runs_the_second_model_or_selects_executable_work(key):
    _, intent = case_intent(key)
    backend = Backend()
    result = operations.select(ac.LlamaBrain(backend), intent)
    assert result['status'] == 'ok' and not backend.calls
    assert result['required_operations'] == result['offered_tools'] == []
    assert result['intent']['explanation'] and not result['model_called']


@pytest.mark.parametrize('value', [
    {'work': []}, {'work': ['unknown_tool']}, {'work': ['get_statistics'], 'download': 'allowed'},
    {'work': ['get_statistics'], 'stations': ['BOU']}, {'work': ['get_statistics'], 'explanation': False},
    {'work': [False]}, {'work': ['get_statistics'] * 9},
])
def test_second_model_cannot_add_permissions_targets_or_unregistered_work(value):
    _, intent = case_intent()
    result = operations.select(ac.LlamaBrain(Backend(value)), intent)
    assert result['status'] == 'error'


def test_download_ban_survives_catalogue_and_dependency_expansion_with_an_honest_missing_input():
    case, intent = case_intent('BAN-PAIR')
    backend = Backend({'work': WORK['BAN-PAIR']})
    result = operations.select(ac.LlamaBrain(backend), intent)
    assert result['status'] == 'blocked' and result['reason'] == 'missing_existing_input'
    assert result['missing_input_markers'] == ['irt:2024-09-10']
    assert not set(result['offered_tools']) & operations.NETWORK_TOOLS
    allowed = backend.calls[0]['response_format']['schema']['properties']['work']['items']['enum']
    assert not set(allowed) & operations.NETWORK_TOOLS
    assert FLOW['assess'](case, {'status': 'PASS'}, result, operations)['status'] == 'PASS'
    forbidden = operations.select(ac.LlamaBrain(Backend({'work': ['fetch_observatory_data']})), intent)
    assert forbidden['status'] == 'error'


def test_existing_y_statistics_offer_no_download_or_plot_and_keep_the_real_input_owner():
    case, intent = case_intent('LANG-02')
    result = operations.select(ac.LlamaBrain(Backend({'work': ['get_statistics']})), intent, FLOW['inputs_for'](case))
    assert result['status'] == 'ok' and result['required_operations'] == ['get_statistics']
    assert not set(result['offered_tools']) & operations.NETWORK_TOOLS
    assert not any(name.startswith('plot_') for name in result['offered_tools'])
    wrong = copy.deepcopy(FLOW['inputs_for'](case))
    wrong[0]['handle'] = 'raw:bou:2024-09-10'
    assert operations.select(ac.LlamaBrain(Backend({'work': ['get_statistics']})), intent, wrong)['status'] == 'blocked'


def test_operator_selection_does_not_invoke_either_old_selector_or_a_handler(monkeypatch):
    monkeypatch.setattr(ac, 'select_tools_for_query', lambda *_: pytest.fail('old selector'))
    for name in ac.HANDLERS:
        monkeypatch.setitem(ac.HANDLERS, name, lambda *_: pytest.fail('scientific handler'))
    _, intent = case_intent()
    assert operations.select(ac.LlamaBrain(Backend({'work': ['get_statistics']})), intent)['status'] == 'ok'


def test_input_budget_fails_before_inference_instead_of_clipping_the_request():
    _, intent = case_intent()
    intent['request_text'] += ' x' * 5000
    backend = Backend()
    result = operations.select(ac.LlamaBrain(backend), intent)
    assert result['status'] == 'error' and 'input budget' in result['reason'] and not backend.calls


def test_metadata_and_errors_hide_credentials(monkeypatch):
    monkeypatch.setenv('SUPERMAG_LOGON', 'env-secret')
    _, intent = case_intent()
    intent['request_text'] += ' env-secret session-secret'
    backend = Backend({'work': ['session-secret']})
    result = operations.select(ac.LlamaBrain(backend), intent, source_access={'supermag_logon_configured': True, 'logon': 'env-secret'}, private_values=['session-secret'])
    assert result['status'] == 'error'
    assert all(secret not in json.dumps([result, backend.calls]) for secret in ['env-secret', 'session-secret'])


@pytest.mark.parametrize('download', ['allowed', 'forbidden'])
def test_native_parser_accepts_the_actual_second_phase_schemas(download):
    result = SCOPE_PROBE.native_check(ROOT, operations.schema({'download': download}))
    if result.get('runtime_unavailable'):
        pytest.skip(result['error'])
    assert result.get('accepted') and result['returncode'] == 0, result


def flow_replies():
    values = []
    for case in SCOPE_PROBE.cases(ROOT):
        values.append(WIRES[case['id']])
        if case['action'] == 'execute':
            values.append({'work': WORK[case['id']]})
    return values


def test_two_phase_probe_preserves_logs_and_model_in_twelve_controlled_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(SCOPE_PROBE, 'native_check', lambda *_: dict(accepted=True, returncode=0, fixture=True))
    backend = Backend(*flow_replies())
    brain = ac.LlamaBrain(backend)
    result = FLOW['run'](brain, scope, operations, SCOPE_PROBE, output_parent=tmp_path)
    assert len(backend.calls) == 12 and result['report']['flow_passed'] == result['report']['intent_passed'] == 7
    assert result['report']['original_model_unchanged'] and result['report']['installed_source_unchanged']
    assert brain._llm is backend
    with zipfile.ZipFile(result['archive']) as archive:
        report = json.loads(archive.read('report.json'))
        assert {'report.json', 'console.log'} <= set(archive.namelist())
    assert report['cases'][1]['operations']['status'] == 'blocked'
    assert len(report['cases'][0]['scope_backend_calls']) == len(report['cases'][0]['operation_backend_calls']) == 1


def test_interruption_in_second_phase_preserves_both_raw_calls_and_partial_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(SCOPE_PROBE, 'native_check', lambda *_: dict(accepted=True, returncode=0, fixture=True))
    backend = Backend(WIRES['LANG-01'], KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        FLOW['run'](ac.LlamaBrain(backend), scope, operations, SCOPE_PROBE, output_parent=tmp_path)
    with zipfile.ZipFile(next(tmp_path.glob('*.zip'))) as archive:
        report = json.loads(archive.read('report.json'))
    assert report['status'] == 'INTERRUPTED' and report['original_model_unchanged']
    assert report['cases'][0]['intent_check']['status'] == 'PASS'
    assert len(report['cases'][0]['backend_calls']) == 2
