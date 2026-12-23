"""Actual handlers, controlled model outputs. Expected data never enters runner."""
import runpy
import pytest
from pathlib import Path
import agent_core as ac
import native_request_flow as nf
from test_native_protocol_regressions import Backend,response,tool,store
from tools.single_executor_experiment import run,isolated_bindings

CORPUS=runpy.run_path('tools/testing_md_cases.py')['corpus']()


def choice(*names,action='execute'):
    return response(calls=[tool('plan_request',action=action,work=[{'tool':n,'required':True} for n in names])])


def h_setup(store):
    ac.HANDLERS['calculate_derived_components']({'df_descriptor':'raw:irt:2024-09-10','components':['H']},store)


def h_assessment(record,store):
    # Independent existing artifact inspector reads actual Plotly data and source
    # values; existence of some HTML is insufficient. Oracle stays outside run().
    import gradio_app as ga
    inspect=runpy.run_path('tools/paired_language_worker.py')['inspect_artifacts']
    pair=next(p for p in CORPUS['pairs'] if p['id']=='TOOL-14')
    artifacts=inspect({'expected':pair['expected']},record['engine_result'],store,ga,None)
    charts=artifacts['charts']
    return bool(charts) and all(c['valid'] and c['source_matches'] for c in charts)


@pytest.mark.parametrize('wording',['original','natural'])
@pytest.mark.parametrize('delivered',['H','Y','none'])
def test_frozen_h_request_and_independent_actual_content_check(store,wording,delivered):
    h_setup(store)
    pair=next(p for p in CORPUS['pairs'] if p['id']=='TOOL-14')
    messages=[choice('calculate_derived_components','plot_components')]
    if delivered!='none':messages.append(response(calls=[tool('plot_components',df_descriptor='derived:irt:2024-09-10',components=[delivered])]))
    messages.extend([response('Готово.')]*5)
    backend=Backend(messages)
    result=run(pair[wording],ac.LlamaBrain(backend),store)
    assert result['completion']=='NOT_ASSESSED'
    assert h_assessment(result,store) is (delivered=='H')
    assert 'выполнить calculate_derived_components' not in result['answer']
    assert result['engine_result']['request_plan']['required_tools']==[]
    assert not any('oracle' in str(r['messages']) for r in backend.requests)


def test_explain_misclassification_does_not_prevent_actual_statistics(store):
    backend=Backend([choice('get_statistics',action='explain'),response(calls=[tool('get_statistics',df_descriptor='raw:irt:2024-09-10',components=['Y'])]),response('Медиана Y равна 2.')])
    result=run('Нужна медиана Y из raw:irt:2024-09-10. Без новой загрузки.',ac.LlamaBrain(backend),store)
    receipts=result['engine_result']['tool_calls']
    assert receipts[0]['statistics']['Y']['median']==2
    assert result['completion']=='NOT_ASSESSED'


def test_pure_explanation_does_not_require_tool_receipt(store):
    backend=Backend([choice(action='explain'),response('H — горизонтальная компонента поля.')])
    result=run('Что означает H? Ничего не рассчитывай.',ac.LlamaBrain(backend),store)
    assert not result['engine_result']['tool_calls']
    assert result['answer'].startswith('H —')


def test_bindings_restore_after_error_and_reject_concurrent_use():
    previous=nf.Flow
    with pytest.raises(RuntimeError):
        with isolated_bindings():
            with isolated_bindings():pass
    assert nf.Flow is previous


def test_unknown_frame_then_valid_request_recovers_in_same_store(store):
    first=Backend([choice('get_statistics'),response(calls=[tool('get_statistics',df_descriptor='raw:zzz:1900-01-01',components=['H'])])]+[response('Таблица отсутствует.')]*5)
    missing=run('Получи статистику H из raw:zzz:1900-01-01. Не загружай данные и не подставляй другую таблицу.',ac.LlamaBrain(first),store)
    assert not any(e.get('ok') for e in missing['engine_result']['tool_calls'])
    second=Backend([choice('get_statistics'),response(calls=[tool('get_statistics',df_descriptor='raw:irt:2024-09-10',components=['Y'])]),response('Готово.')])
    result=run('Получи медиану Y из raw:irt:2024-09-10. Не скачивай.',ac.LlamaBrain(second),store)
    assert result['engine_result']['tool_calls'][0]['statistics']['Y']['median']==2


def test_download_ban_still_blocks_attempt(store,monkeypatch):
    executed=[]
    monkeypatch.setitem(ac.HANDLERS,'fetch_observatory_data',lambda a,s:executed.append(a))
    backend=Backend([choice('fetch_observatory_data','get_statistics'),response(calls=[tool('fetch_observatory_data',station_code='IRT',start_date='2024-09-10',end_date='2024-09-10')])]+[response('Нет загрузки.')]*5)
    result=run('Нужна статистика H. Не скачивай данные.',ac.LlamaBrain(backend),store)
    assert not executed
    assert result['completion']=='NOT_ASSESSED'

@pytest.mark.parametrize('wording',['original','natural'])
@pytest.mark.parametrize('sorting',[['date','station'],['station','date'],['source','date'],['date','source','station']])
def test_real_archive_is_assessed_independently_for_sorting(store,monkeypatch,tmp_path,wording,sorting):
    monkeypatch.setattr(ac.projects,'EXPORTS_ROOT',tmp_path/'exports')
    store.workspace.create('qa_tools_round2')
    for code in ('irt','bou'):
        store.workspace.save(code,'2024-09-10',store.get('raw:irt:2024-09-10').copy())
    h_setup(store)
    ac.HANDLERS['plot_components']({'df_descriptor':'derived:irt:2024-09-10','components':['H']},store)
    pair=next(p for p in CORPUS['pairs'] if p['id']=='TOOL-05')
    backend=Backend([choice('export_project','fetch_many'),response(calls=[tool('export_project',name='qa_tools_round2',archive_name='qa_report.zip',folders={'Stations':['irt','bou']},sort_by=sorting,include_index=True)]),response('Архив готов.')])
    result=run(pair[wording],ac.LlamaBrain(backend),store)
    checker=runpy.run_path('tools/testing_md_cases.py')['inspect_project_archive']
    errors,details=checker(result['engine_result'],pair['expected'])
    assert details['manifest_sort_by'] == ['start_date' if key=='date' else key for key in sorting]
    export = next(call['export_result'] for call in result['engine_result']['tool_calls'] if call.get('export_result'))
    assert export['index_sort_by'] == details['manifest_sort_by']
    assert bool(errors) is (sorting!=['date','station']),errors
    if errors:assert 'wrong sorting' in errors
    assert 'выполнить fetch_many' not in result['answer']


def test_real_gradio_handler_records_experimental_calls_and_restores_flow(store,monkeypatch):
    import gradio_app as ga
    from tools.single_executor_experiment import as_agent
    previous=nf.Flow
    monkeypatch.setattr(ga,'run_agent',as_agent)
    backend=Backend([choice('get_statistics',action='explain'),response(calls=[tool('get_statistics',df_descriptor='raw:irt:2024-09-10',components=['Y'])]),response('Медиана Y равна 2.')])
    helper=runpy.run_path('tools/run_chat_acceptance.py')
    records=[]
    with helper['_record_results'](ga,ac,records):
        output=ga.make_chat_handler(ac.LlamaBrain(backend))('Нужна медиана Y из raw:irt:2024-09-10. Без новой загрузки.',[],[],store)
    history,*_=ga.split_result(output)
    assert history[-1]['content']
    assert records[-1]['result']['tool_calls'][0]['statistics']['Y']['median']==2
    assert records[-1]['result']['request_plan']['experiment']=='single-executor-v1'
    assert nf.Flow is previous

@pytest.mark.parametrize('recover', [True, False])
def test_unverified_chart_path_in_first_draft(store, recover):
    h_setup(store)
    question = next(p['natural'] for p in CORPUS['pairs'] if p['id'] == 'CONTEXT-19')
    draft = response('График доступен: /some/workspace/unfinished')
    messages = [choice('get_statistics', 'plot_components'), draft]
    if recover:
        args = dict(df_descriptor='derived:irt:2024-09-10', components=['H'])
        messages += [response(calls=[tool('get_statistics', **args), tool('plot_components', **args)]),
                     response('Готово.')]
    else:
        messages.append(response('Готово.'))
    result = run(question, ac.LlamaBrain(Backend(messages)), store)['engine_result']
    assert '/some/workspace/unfinished' not in result['text']
    if recover:
        assert any(c.get('statistics') for c in result['tool_calls'])
        assert any(Path(c['plot']).is_file() for c in result['tool_calls'] if c.get('plot'))
    else:
        assert not result['ok'] and result['error'] == 'chart_unconfirmed'

def test_explaining_an_existing_chart_does_not_request_a_new_plot(store):
    answer = 'По горизонтали показано время. Вы указали путь /saved/old.html.'
    messages = [choice('plot_components', action='explain'), response(answer)]
    result = run('Объясни оси на прежнем графике /saved/old.html.', ac.LlamaBrain(Backend(messages)), store)
    assert result['answer'] == answer
    assert not result['engine_result']['tool_calls']
