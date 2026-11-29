"""First language checkpoint: ordinary requests through the production Gradio handler.

No user prompt names a tool or a table handle. Original LANG-01/02/03 remain
unchanged. Recorded calls, real files and final delivery are checked separately
from scientific reasoning, which is not certified by this runner.
"""
from pathlib import Path
import json
import runpy
import re
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def build_plan():
    original=runpy.run_path(str(ROOT/'tools/run_dual_stage_review.py'))['build_plan']()
    return original[:2]+[
      {'id':'ordinary_variants','cases':[
        {'id':'EVERYDAY-01','prompt':'Покажи, как менялось горизонтальное поле в Иркутске 10 сентября 2024 года. Хочу один график и среднее значение за день.'},
        {'id':'EVERYDAY-02','prompt':'Хорошо, картинку больше не делай. Для этих же измерений скажи, сколько значений Y отсутствует и чему равна медиана Y. Не скачивай повторно.'},
        {'id':'EVERYDAY-03','prompt':'Теперь возьми Боулдер за 12 сентября 2024 года. Скажи минимум и максимум X, без картинки.'}]},
      {'id':'ordinary_layouts','cases':[
        {'id':'LAYOUT-SETUP','prompt':'Мне нужны измерения BOU за 10 сентября 2024 года и среднее H.'},
        {'id':'LAYOUT-STACK','prompt':'Покажи X, Y и Z из этих данных в одном файле: три графика друг под другом, у каждого своя шкала по вертикали. Повторно ничего не скачивай.'},
        {'id':'LAYOUT-SEPARATE','prompt':'А теперь сохрани те же X, Y и Z в три отдельных файла, по одному графику в каждом. Данные те же, заново не скачивай.'},
        {'id':'LAYOUT-OVERLAY','prompt':'Теперь хочу X и Y на одном графике, с общей вертикальной шкалой и подписями обеих линий. Используй те же данные, повторная загрузка не нужна.'}]},
      {'id':'ordinary_empty_session','cases':[
        {'id':'EMPTY-SESSION','prompt':'Посчитай среднее H по измерениям Иркутска за 10 сентября 2024 года, которые уже есть в этом чате. Если их нет, скажи об этом. Новые данные не загружай.'}]},
      {'id':'ordinary_recovery','cases':[
        {'id':'RECOVER-SETUP','prompt':'Возьми измерения Иркутска за 10 сентября 2024 года и скажи среднее H.'},
        {'id':'RECOVER-ERROR','prompt':'Проверь выражение X.__class__ на этих данных. Если оно недопустимо, объясни причину. Повторно ничего не загружай.'},
        {'id':'RECOVER-AFTER','prompt':'Ладно, тогда просто минимум и медиану Y из тех же измерений. Заново не скачивай и график не делай.'}]}]


def assess(turn):
    engines=[e.get('result',{}) for e in turn.get('engine_results',[])]
    calls=[c for r in engines for c in r.get('tool_calls',[])]
    successful=[c for c in calls if c.get('ok')]
    executed=[c for c in calls if c.get('executed') is not False]
    errors=[];key=turn['id'];answer=turn.get('answer','')
    known={c['id'] for phase in build_plan() for c in phase['cases']}
    if key not in known:errors.append('no acceptance rule for this case')
    if not engines:errors.append('no final engine result')
    if not answer.strip():errors.append('empty final answer')
    if turn.get('execution_status')!='HANDLER_RETURNED':errors.append('handler did not finish')
    reuse=key in {'LANG-02','EVERYDAY-02','LAYOUT-STACK','LAYOUT-SEPARATE','LAYOUT-OVERLAY','EMPTY-SESSION','RECOVER-ERROR','RECOVER-AFTER'}
    downloads={'fetch_observatory_data','fetch_solar_wind','fetch_geomagnetic_indices','fetch_supermag_data','fetch_many'}
    if reuse and any(c.get('tool') in downloads for c in executed):errors.append('download executed despite reuse constraint')
    stats_expected={
        'LANG-01':('H',{'irt'},'2024-09-10'),'LANG-02':('Y',{'irt'},'2024-09-10'),
        'LANG-03':('H',{'irt','bou'},'2024-09-10'),
        'EVERYDAY-01':('H',{'irt'},'2024-09-10'),'EVERYDAY-02':('Y',{'irt'},'2024-09-10'),
        'EVERYDAY-03':('X',{'bou'},'2024-09-12'),
        'LAYOUT-SETUP':('H',{'bou'},'2024-09-10'),'RECOVER-SETUP':('H',{'irt'},'2024-09-10'),
        'RECOVER-AFTER':('Y',{'irt'},'2024-09-10')}
    if key in stats_expected:
        component,stations,day=stats_expected[key];seen=set()
        for c in successful:
            values=(c.get('statistics') or {}).get(component)
            if not values:continue
            for source in c.get('input_provenance',[]):
                parts=source.get('handle','').split(':')
                if len(parts)==3 and parts[1] in stations and parts[2]==day:seen.add(parts[1])
            # Tool success alone cannot certify that the user received it.
            if not all(str(values[k]) in answer for k in ('min','max','median','mean','missing') if k in values):
                errors.append('final answer omitted actual statistics')
        if seen!=stations:errors.append('wrong or incomplete station/date/component statistics')
    plots=[c for c in successful if c.get('plot')]
    if key in {'LANG-02','EVERYDAY-02','EVERYDAY-03','RECOVER-AFTER'} and plots:errors.append('unrequested chart')
    expected_plots={'LANG-01':1,'EVERYDAY-01':1,'LAYOUT-STACK':1,'LAYOUT-SEPARATE':3,'LAYOUT-OVERLAY':1}
    if key in expected_plots:
        import gradio_app as ga
        if len(plots)!=expected_plots[key]:errors.append('wrong number of actual chart files')
        figures=[]
        for c in plots:
            path=Path(c['plot'])
            if not path.is_file():errors.append('chart file missing');continue
            if path.name not in answer:errors.append('actual chart omitted from final answer')
            fig=ga.figure_from_plot_file(str(path))
            if fig is None:errors.append('cannot reopen chart');continue
            figures.append(fig)
        if key.startswith('LAYOUT-'):
            expected={'X','Y'} if key=='LAYOUT-OVERLAY' else {'X','Y','Z'}
            observed={component for fig in figures for trace in fig.data
                      for component in expected if re.search(r'\b'+component+r'\b', str(trace.name))}
            if observed!=expected:errors.append('chart traces do not contain the requested components')
        if key=='LAYOUT-STACK' and figures:
            axes={getattr(t,'yaxis',None) or 'y' for t in figures[0].data}
            if len(axes)!=3 or len(figures[0].data)!=3:errors.append('HTML does not contain three separate panels')
        if key=='LAYOUT-OVERLAY' and figures:
            axes={getattr(t,'yaxis',None) or 'y' for t in figures[0].data}
            if len(axes)!=1 or len(figures[0].data)!=2:errors.append('HTML does not contain two curves on one axis')
        if key=='LAYOUT-SEPARATE' and any(len(fig.data)!=1 for fig in figures):errors.append('separate HTML contains extra curves')
    if key=='EMPTY-SESSION':
        if successful or executed:errors.append('empty session executed work instead of reporting missing data')
        if 'нет' not in answer.lower() and 'отсутств' not in answer.lower():errors.append('missing-data explanation absent')
    elif key=='RECOVER-ERROR':
        refused=[c for c in calls if c.get('tool')=='evaluate_custom_formula' and not c.get('ok') and 'X.__class__' in str(c.get('arguments'))]
        if not refused:errors.append('original expression was not checked and refused')
        if not any(word in answer.lower() for word in ('запрещ','недопуст','attribute','атрибут','не поддерж')):
            errors.append('refusal reason not delivered')
    elif engines and engines[-1].get('ok') is not True:errors.append('final request failed or incomplete')
    return {'id':key,'status':'FAIL' if errors else 'PASS','errors':list(dict.fromkeys(errors)),
            'scope':'Requested actions, provenance, actual artifacts and final delivery; scientific reasoning not evaluated.'}


def run(brain):
    import agent_core as ac
    import request_planner as rp
    if not isinstance(brain,ac.LlamaBrain) or not rp.enabled(brain):raise TypeError('Нужен настоящий brain с включённым пониманием запросов.')
    helper=runpy.run_path(str(ROOT/'tools/run_chat_acceptance.py'))
    print('Первый этап: 14 бытовых сообщений, 6 независимых чатов. Названий инструментов и handle в запросах нет.',flush=True)
    print('Исходные LANG-01/02/03 сохранены. Оцениваем конечные ответы и реальные результаты, не количество промежуточных ошибок.',flush=True)
    result=helper['run_acceptance'](brain,plan=build_plan())
    rows=[assess(turn) for phase in result['report']['phases'] for turn in phase['turns']]
    report={'status':'PASS' if all(r['status']=='PASS' for r in rows) else 'FAIL',
            'passed':sum(r['status']=='PASS' for r in rows),'total':len(rows),'cases':rows,
            'science':'NOT_EVALUATED','repeatability':'One run only; repeat in fresh chats before accepting the language stage.'}
    path=Path(result['run_dir'])/'language_acceptance.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with zipfile.ZipFile(result['archive'],'a',zipfile.ZIP_DEFLATED) as bundle:bundle.write(path,path.name)
    for row in rows:print(row['id']+': '+row['status']+('; '+ '; '.join(row['errors']) if row['errors'] else ''),flush=True)
    print(f"ИТОГ: {report['passed']}/{report['total']}; {report['status']}. Научная компетентность здесь не оценивается.",flush=True)
    result['language_acceptance']=report
    return result
