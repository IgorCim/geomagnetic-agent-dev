"""Native-flow checkpoint: unchanged language questions and prior product cases.

Acceptance evaluates final delivery and actual artifacts, not planner flags.
Scientific interpretation remains a later stage. Legacy corpus can be replayed
separately with the same production handler, without replacing its prompts.
"""
from pathlib import Path
import copy
import hashlib
import json
import re
import runpy
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def build_plan(root=ROOT):
    root=Path(root)
    language=runpy.run_path(str(root/'tools/run_language_acceptance.py'))
    plan=copy.deepcopy(language['build_plan']())
    holdout={c['id']:c['prompt'] for c in json.loads((root/'tests/fixtures/planner_holdout_20261130.json').read_text(encoding='utf-8'))['cases']}
    video=(root/'cases/long_prompts/video_1.md').read_text(encoding='utf-8')
    blocks=re.findall(r'```text\s*\n(.*?)```',video,re.S)
    archives={name:next(b.strip() for b in blocks if b.startswith('Создай отдельный проект '+name+'.') or b.startswith('Создай отдельный проект '+name+' и')) for name in ('qa_zip_123','qa_zip_nested')}
    plan += [
        dict(id='native_reuse_holdout',cases=[
            dict(id='NATIVE-SETUP-BOU11',prompt='Загрузи INTERMAGNET BOU за 2024-09-11.',setup=True),
            dict(id='NEW-SUMMARY',prompt=holdout['NEW-SUMMARY'])]),
        dict(id='native_mlt',cases=[dict(id='NEW-MLT',prompt=holdout['NEW-MLT'])]),
        dict(id='native_baseline',cases=[dict(id='NEW-BASELINE',prompt=holdout['NEW-BASELINE'])]),
        dict(id='native_zip123',cases=[dict(id='ZIP-123',prompt=archives['qa_zip_123'])]),
        dict(id='native_zip_nested',cases=[dict(id='ZIP-NESTED',prompt=archives['qa_zip_nested'])]),
    ]
    assert sum(len(p['cases']) for p in plan)==20
    return plan


def archive_check(result, nested):
    import gradio_app as ga
    import pandas as pd
    events=[c for c in result.get('tool_calls',[]) if c.get('ok') and c.get('export_result')]
    if not events:return ['no successful export'],{}
    event=events[-1];exported=event['export_result'];archive=Path(exported['path'])
    if not archive.is_file():return ['archive file missing'],{}
    expected = ({('1','irt','2024-09-10','X'),('2','irt','2024-09-10','Y'),('3','irt','2024-09-10','Z')} if not nested else
                {('Обзор','irt','2024-09-10','X'),('Обзор','bou','2024-09-11','X'),
                 ('Обзор/Детали','bou','2024-09-10','X'),('Обзор/Детали/Второй день','irt','2024-09-11','X')})
    errors=[];observed=set();metadata=dict(archive=str(archive),members=[],graphs=[])
    folders=(event.get('arguments') or {}).get('folders') or {}
    if any(any(c in pattern for c in '*?[]') for values in folders.values() if isinstance(values,list) for pattern in values if isinstance(pattern,str)):
        errors.append('export used forbidden wildcard rather than exact chart path')
    with zipfile.ZipFile(archive) as bundle, tempfile.TemporaryDirectory(prefix='native_zip_inspect_') as temp:
        members=[n for n in bundle.namelist() if not n.endswith('/')]
        # The real export engine adds a root HTML index by default. It is
        # declared service metadata, not one of the requested data graphs.
        service_html=[]
        if 'export_manifest.json' in members:
            info=bundle.getinfo('export_manifest.json')
            if info.file_size>1_000_000:raise ValueError('export manifest too large')
            manifest=json.loads(bundle.read(info))
            index=manifest.get('index') or {}
            if (isinstance(index,dict) and index.get('html')=='index.html'
                    and 'index.html' in members and 'index.html' not in (exported.get('source_files') or {})):
                service_path=Path(temp)/'service_index.html';service_path.write_bytes(bundle.read('index.html'))
                if ga.figure_from_plot_file(str(service_path)) is not None:
                    errors.append('declared service index contains an extra graph')
                else:service_html=['index.html']
        html=[n for n in members if n.lower().endswith('.html') and n not in service_html]
        metadata['service_html']=service_html
        metadata['members']=members
        if len(html)!=len(expected):errors.append('wrong number of HTML members')
        top={n.rstrip('/').split('/')[0] for n in bundle.namelist() if '/' in n.rstrip('/') or n.endswith('/')}
        if top != ({'Обзор'} if nested else {'1','2','3'}):errors.append('unexpected user top-level folders')
        for index,member in enumerate(html):
            source=(exported.get('source_files') or {}).get(member,'')
            parts=source.replace('\\','/').split('/')
            if len(parts)<3:errors.append('member has no canonical source provenance');continue
            # Do not extract archive-controlled paths, even in the test harness.
            path=Path(temp)/(str(index)+'.html');path.write_bytes(bundle.read(member))
            figure=ga.figure_from_plot_file(str(path))
            if figure is None or len(figure.data)!=1:errors.append('member is not a single-component graph');continue
            trace=figure.data[0]
            components=[c for c in ('X','Y','Z') if re.search(r'\b'+c+r'\b',str(trace.name))]
            if len(components)!=1:errors.append('trace component not established');continue
            directory=member.rsplit('/',1)[0] if '/' in member else ''
            identity=(directory,parts[0].lower(),parts[1],components[0]);observed.add(identity)
            dates=set(pd.to_datetime(list(trace.x),utc=True,errors='coerce').dropna().strftime('%Y-%m-%d'))
            if dates!={parts[1]}:errors.append('trace times disagree with the requested source day')
            metadata['graphs'].append(dict(member=member,source=source,identity=identity,actual_days=sorted(dates)))
    if observed!=expected:errors.append('wrong station/day/component or direct directory placement')
    return errors,metadata


def assess(turn, root=ROOT):
    language=runpy.run_path(str(Path(root)/'tools/run_language_acceptance.py'))
    original={c['id'] for phase in language['build_plan']() for c in phase['cases']}
    if turn['id'] in original:return language['assess'](turn)
    key=turn['id'];errors=[];details={}
    results=[r.get('result',{}) for r in turn.get('engine_results',[])]
    calls=[c for r in results for c in r.get('tool_calls',[])]
    successful=[c for c in calls if c.get('ok')]
    answer=turn.get('answer','')
    if not results or not answer.strip():errors.append('missing final engine result or answer')
    if results and results[-1].get('ok') is not True:errors.append('final execution incomplete or failed')
    if turn.get('execution_status')!='HANDLER_RETURNED':errors.append('handler did not finish')
    if key=='NATIVE-SETUP-BOU11':
        if not any(c.get('frame_handle')=='raw:bou:2024-09-11' for c in successful):errors.append('real BOU day 11 not loaded')
    elif key=='NEW-SUMMARY':
        values=[c for c in successful if c.get('tool')=='get_statistics' and 'Z' in c.get('statistics',{})
                and 'raw:bou:2024-09-11' in c.get('resolved_handles',[])]
        if not values:errors.append('missing correctly bound Z statistics')
        else:
            stats=values[-1]['statistics']['Z']
            if str(stats['median']) not in answer or str(stats['missing']) not in answer:errors.append('final median or missing count not delivered')
        if any(c.get('plot') for c in calls):errors.append('unrequested plot')
        if any(c.get('tool','').startswith('fetch') and c.get('executed') is not False for c in calls):errors.append('repeated download attempted')
    elif key=='NEW-MLT':
        groups=[c for c in successful if c.get('tool')=='group_stations_by_mlt']
        found=set()
        for event in groups:
            args=event.get('arguments') or {}
            import pandas as pd
            if (pd.to_datetime(args.get('timestamp'),utc=True,errors='coerce')!=pd.Timestamp('2024-09-11T09:00:00Z')
                    or args.get('bin_hours',1)!=2):continue
            result=event.get('coordinate_result') or {}
            for item in result.get('stations_mlt',[]):
                if item.get('code') in ('IRT','BOU') and item['code'] in answer and str(item['mlt_hours']) in answer:
                    found.add(item['code'])
        if found!={'IRT','BOU'}:errors.append('both actual MLT values, UTC and sectors not delivered')
        if 'Борок' in answer and 'BOU' in answer:errors.append('known BOU/BOX name confusion in final answer')
        if any(c.get('plot') or (c.get('tool','').startswith('fetch') and c.get('executed') is not False) for c in calls):errors.append('unrequested chart or measurement download')
    elif key=='NEW-BASELINE':
        modes=set()
        for event in successful:
            if event.get('tool')!='calculate_baseline':continue
            args=event.get('arguments') or {};calculation=event.get('calculation') or {}
            if (args.get('component','H')!='Y' or 'raw:bou:2024-09-11' not in event.get('resolved_handles',[])):continue
            if args.get('mode','night')=='full':modes.add('full')
            if args.get('mode','night')=='night' and list(args.get('night_hours',[0,4]))==[1,5]:modes.add('window')
            if 'baseline' in calculation and str(calculation['baseline']) not in answer:errors.append('baseline omitted from final answer')
        if modes!={'full','window'}:errors.append('full-day and 01:00-05:00 baselines not both computed')
        if not any('Y' in c.get('statistics',{}) for c in successful):errors.append('Y statistics missing')
        if len([c for c in successful if c.get('plot')])!=1:errors.append('one Y chart not delivered')
    elif key in ('ZIP-123','ZIP-NESTED'):
        problem,details=archive_check(results[-1],key=='ZIP-NESTED') if results else (['no engine result'],{})
        errors.extend(problem)
        for item in details.get('graphs',[]):
            if item['member'] not in answer:errors.append('real archive member path omitted from final answer')
    else:errors.append('no rule for case')
    return dict(id=key,status='FAIL' if errors else 'PASS',errors=list(dict.fromkeys(errors)),details=details,
                scope='End-to-end operations, provenance, actual artifacts and factual delivery; scientific interpretation not certified.')


def run(brain, *, include_legacy=False):
    import agent_core as ac
    import native_request_flow as nf
    if not isinstance(brain,ac.LlamaBrain) or not nf.enabled(brain):
        raise RuntimeError('Нужен brain из нового чистого dev-checkout и GEOMAG_REQUEST_FLOW=native.')
    helper=runpy.run_path(str(ROOT/'tools/run_chat_acceptance.py'))
    plan=build_plan()
    if include_legacy:plan=helper['build_plan']()+plan
    original=(brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx)
    print('NATIVE ACCEPTANCE:',sum(len(p['cases']) for p in plan),'сообщений. Прежние формулировки сохранены.',flush=True)
    print('Проверяем конечные ответы, вызовы и реальные файлы через Gradio. Научный советник пока не оценивается.',flush=True)
    result=helper['run_acceptance'](brain,plan=plan)
    checked=[]
    for phase in result['report']['phases']:
        if phase['id'] in {'01_tools','02_context','03_formulas'}:continue
        for turn in phase['turns']:
            try:checked.append(assess(turn))
            except Exception as exc:
                checked.append(dict(id=turn['id'],status='FAIL',errors=['artifact/answer inspection failed: '+repr(exc)]))
    report=dict(status='PASS' if all(r['status']=='PASS' for r in checked) else 'FAIL',
                passed=sum(r['status']=='PASS' for r in checked),total=len(checked),cases=checked,
                legacy='RECORDED_FOR_EXISTING_REVIEW' if include_legacy else 'NOT_RUN_IN_THIS_CHECKPOINT',
                science='NOT_EVALUATED',model_parameters_unchanged=(brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx)==original)
    out=Path(result['run_dir'])/'native_acceptance.json';out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with zipfile.ZipFile(result['archive'],'a',zipfile.ZIP_DEFLATED) as bundle:bundle.write(out,out.name)
    for row in checked:print(row['id']+': '+row['status']+(' — '+'; '.join(row['errors']) if row['errors'] else ''),flush=True)
    print('ИТОГ НОВОГО ПУТИ:',report['passed'],'/',report['total'],report['status'],flush=True)
    print('Каталог:',result['run_dir'],'\nZIP доказательств:',result['archive'],flush=True)
    result['native_acceptance']=report
    return result
