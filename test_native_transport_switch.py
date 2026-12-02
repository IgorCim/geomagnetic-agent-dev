"""Deploy exactly the transport measured in the isolated user experiment."""
import copy,json,runpy
from pathlib import Path
import pytest
import agent_core as ac
import native_request_flow as nf
from test_native_protocol_regressions import Backend,response,tool,store

ROOT=Path(__file__).parent
FRESH=runpy.run_path(str(ROOT/'tools/probe_fresh_selection_transport.py'))
OBSERVED=[(['fetch_many'],'facts'),(['fetch_many'],'facts'),
          (['group_stations_by_mlt'],'facts'),(['calculate_mlt','group_stations_by_mlt'],'facts'),
          (['get_statistics','plot_components'],'plan'),(['get_statistics','plot_components'],'facts')]


@pytest.mark.parametrize('index',range(6))
def test_production_wire_equals_the_observed_function_experiment_without_prompt_changes(store,index):
    case=FRESH['inputs']()[index];selected,answer=OBSERVED[index]
    backend=Backend([response(calls=[tool('plan_request',tools=selected,answer=answer)])])
    flow=nf.Flow(nf.prepare_contract(case['prompt'],store),store)
    offered=flow.initial_schemas(ac.LlamaBrain(backend),case['prompt'],ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    assert backend.requests==[FRESH['CORE']['alternative'](case['arguments'])]
    assert set(selected)<={s['function']['name'] for s in offered}
    assert flow.answer==answer and flow.discovery_calls[0]['executed'] is False
    assert flow.discovery_calls[0]['transport']=='forced_function'


@pytest.mark.parametrize('bad',[
    response(calls=[tool('fetch_many',stations=['IRT'])]),
    response(calls=[tool('plan_request',tools=['get_statistics'],answer='facts'),tool('get_statistics',df_descriptor='raw:irt:2024-09-10')]),
    response('{"tools":["get_statistics"],"answer":"facts"}')])
def test_wrong_or_extra_discovery_calls_cannot_execute_science(store,bad,monkeypatch):
    def forbidden(*args,**kwargs):pytest.fail('Selection must never dispatch a scientific handler')
    for name in ac.HANDLERS:monkeypatch.setitem(ac.HANDLERS,name,forbidden)
    result=ac.run_agent('Посчитай медиану X.',brain=ac.LlamaBrain(Backend([bad])),store=store,verbose=False)
    assert not result['ok'] and result['error']=='capability_selection_failed'
    assert not result['tool_calls'] and not result['plots']


def test_default_qwen_tagged_tool_call_is_parsed_like_native_function_calls(store):
    value={'name':'plan_request','arguments':{'tools':['get_statistics'],'answer':'facts'}}
    backend=Backend([response('<tool_call>'+json.dumps(value)+'</tool_call>')])
    flow=nf.Flow(nf.prepare_contract('Дай медиану X.',store),store)
    offered=flow.initial_schemas(ac.LlamaBrain(backend),'Дай медиану X.',ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    assert 'get_statistics' in {s['function']['name'] for s in offered}


@pytest.mark.parametrize('style',['facts','explanation','plan'])
def test_presentation_style_does_not_cancel_real_statistics_and_plot_execution(store,style):
    backend=Backend([
        response(calls=[tool('plan_request',tools=['get_statistics','plot_components'],answer=style)]),
        response(calls=[tool('get_statistics',df_descriptor='raw:irt:2024-09-10',components=['X']),
                        tool('plot_components',df_descriptor='raw:irt:2024-09-10',components=['X'])]),
        response('Результаты вычисления приведены ниже.')])
    result=ac.run_agent('Получи статистику X и построй один график X из raw:irt:2024-09-10 без новой загрузки.',brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'],result
    assert [c['tool'] for c in result['tool_calls'] if c.get('ok')]==['get_statistics','plot_components']
    assert len(result['plots'])==1 and Path(result['plots'][0]).is_file()
    assert 'медиана: 20.0' in result['text']
