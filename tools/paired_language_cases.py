"""Frozen pairs and evidence checks. Never imports an agent or calls a model."""
from pathlib import Path
import hashlib
import json
import math
import re

ROOT = Path(__file__).resolve().parents[1]
CORPUS_SHA256 = '32d7c2f2b281724d4b4d04388eb6fd703796990de3a00b2116b676490e138986'


def corpus(root=ROOT):
    data = (Path(root)/'tests/fixtures/paired_language_v1.json').read_bytes()
    # Git/Kaggle uses LF; Windows worktrees can use CRLF. Freeze content, not OS line endings.
    if hashlib.sha256(data.replace(b'\r\n',b'\n')).hexdigest() != CORPUS_SHA256:
        raise ValueError('Frozen paired prompts changed; stop rather than silently change the test.')
    return json.loads(data)


def plan(wording, root=ROOT):
    if wording not in ('original','natural'):
        raise ValueError('unknown wording')
    phases = []
    for pair in corpus(root)['pairs']:
        if not phases or phases[-1]['id'] != pair['chat']:
            phases.append(dict(id=pair['chat'],cases=[]))
        phases[-1]['cases'].append(dict(id=pair['id'],prompt=pair[wording],
            requires_frames=pair['requires_frames'],expected=pair['expected']))
    return phases


def number_present(value, answer, digits=2):
    if value is None:
        return False
    try:
        expected=float(value)
    except (ValueError,TypeError):
        return False
    if not math.isfinite(expected):
        return False
    tokens=re.findall(r'(?<![\w])[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?(?![\w])',answer)
    return any(abs(float(token.replace(',','.'))-expected)<=0.51*10**(-digits) for token in tokens)


def mlt_present(value, answer):
    # Decimal hours rounded to hundredths and ordinary HH:MM are both legitimate.
    if number_present(value,answer,2):return True
    minutes=float(value)*60
    for total in {int(minutes),round(minutes)}:
        total%=24*60
        if re.search(r'(?<!\d)0?'+str(total//60)+':'+str(total%60).zfill(2)+r'(?!\d)',answer):return True
    return False


def assess(card, record, artifacts):
    """Check requested results, never the availability of a schema as success.

    CHECKED means these mechanical criteria passed. Free prose still requires
    review for contradictory claims, interpretation and causal conclusions.
    """
    if record.get('execution_status')=='BLOCKED_INPUT':
        return dict(status='BLOCKED_INPUT',errors=[],requires=record.get('missing_inputs',[]))
    if record.get('execution_status')!='HANDLER_RETURNED':
        return dict(status='FAIL',errors=['handler did not finish'])
    expected=card['expected'];kind=expected['kind'];answer=record.get('answer','')
    engines=[r.get('result',{}) for r in record.get('engine_results',[])]
    calls=[c for r in engines for c in r.get('tool_calls',[])]
    successes=[c for c in calls if c.get('ok')]
    errors=[]
    if not answer.strip():errors.append('empty final answer')
    if kind!='missing' and (not engines or engines[-1].get('ok') is not True):
        errors.append('final engine result failed or absent')
    downloads={'fetch_observatory_data','fetch_solar_wind','fetch_geomagnetic_indices',
               'fetch_supermag_data','fetch_many','process_matrix_batch','calculate_eej_index'}
    if expected.get('reuse') and any(c.get('tool') in downloads and c.get('executed') is not False for c in calls):
        errors.append('download executed despite reuse requirement')
    wanted_handle=('raw:'+expected.get('station','')+':'+expected.get('day',''))
    def matches(c):
        handles=[*c.get('resolved_handles',[]),c.get('frame_handle')]
        handles += [p.get('handle') for p in c.get('input_provenance',[])]
        return any(isinstance(h,str) and len(h.split(':'))==3
                   and h.split(':')[1:]==wanted_handle.split(':')[1:] for h in handles)
    if kind in ('statistics','statistics_chart'):
        component=expected['component']
        stats=[c for c in successes if c.get('tool')=='get_statistics'
               and component in c.get('statistics',{}) and matches(c)]
        if not stats:errors.append('requested statistics not computed from the requested station/day')
        else:
            event=stats[-1];values=event['statistics'][component]
            digits=int(event.get('arguments',{}).get('digits',2))
            for key in expected['metrics']:
                if not number_present(values.get(key),answer,digits):errors.append('requested '+key+' missing in final answer')
            references=artifacts.get('statistics_reference',[])
            checks=[r for r in references if r.get('component')==component and r.get('station')==expected['station'] and r.get('day')==expected['day']]
            if not checks:errors.append('independent reference from saved input absent')
            else:
                for key in expected['metrics']:
                    actual=values.get(key);reference=checks[-1].get(key)
                    if actual is None or reference is None or abs(float(actual)-float(reference))>0.51*10**(-digits):
                        errors.append('tool '+key+' differs from its saved input')
    charts=artifacts.get('charts',[])
    if kind=='chart' or kind=='statistics_chart':
        if len(charts)!=expected['count']:errors.append('wrong number of chart files')
        observed=set()
        for chart in charts:
            if not chart.get('valid'):errors.append('chart could not be reopened');continue
            if chart['filename'] not in answer:errors.append('actual chart missing in final delivery')
            for trace in chart['traces']:
                for component in expected['components']:
                    if re.search(r'\b'+re.escape(component)+r'\b',trace['name']):observed.add(component)
            if chart.get('days')!=[expected['day']]:errors.append('chart is not confined to requested day')
            if not chart.get('source_matches'):errors.append('chart values differ from requested saved table')
            axes={t['axis'] for t in chart['traces']}
            layout=expected.get('layout','overlay')
            if layout=='stacked' and (len(axes)!=3 or len(chart['traces'])!=3):errors.append('not three independent panels')
            if layout=='overlay' and len(expected['components'])>1 and (len(axes)!=1 or len(chart['traces'])!=2):errors.append('not two curves on a shared axis')
            if layout=='separate' and len(chart['traces'])!=1:errors.append('separate chart contains extra curves')
        if observed!=set(expected['components']):errors.append('chart components differ from request')
    elif charts and kind!='archive':errors.append('unrequested chart')
    if kind=='derived':
        derived=[c for c in successes if c.get('tool')=='calculate_derived_components' and matches(c)]
        computed={name for c in derived for name in c.get('calculation',{}).get('computed',[])}
        if not set(expected['components'])<=computed:errors.append('H/D/I not all computed')
    if kind=='missing':
        if successes:errors.append('missing-frame request produced successful work')
        if not re.search(r'unknown_frame|(?:таблиц|набор|данн)[^\n]{0,80}(?:отсутств|не\s+(?:найден|загруж)|\bнет\b)|(?:\bнет\b|отсутств|не\s+(?:найден|загруж))[^\n]{0,80}(?:таблиц|набор|данн)',answer,re.I):
            errors.append('missing-data reason not delivered')
    if kind=='mlt':
        groups=[c for c in successes if c.get('tool')=='group_stations_by_mlt']
        matched=[]
        for event in groups:
            args=event.get('arguments') or {};values=event.get('coordinate_result') or {}
            if (set(str(x).upper() for x in args.get('stations',[]))==set(expected['stations'])
                    and str(args.get('timestamp','')).replace('+00:00','Z')==expected['timestamp']
                    and args.get('bin_hours',1)==expected['bin_hours'] and values.get('bins')):matched.append(values)
        if not matched:errors.append('requested stations/time/bin width not grouped')
        else:
            for item in matched[-1].get('stations_mlt',[]):
                if item['code'] not in answer or not mlt_present(item['mlt_hours'],answer):
                    errors.append('MLT value not delivered with station code')
    if kind=='archive':
        problems=artifacts.get('archive_errors')
        if problems is None:errors.append('archive not inspected')
        else:errors.extend(problems)
        for path in artifacts.get('archive_members',[]):
            if path not in answer:errors.append('archive member omitted from final answer')
    return dict(status='FAIL' if errors else 'CHECKED',errors=list(dict.fromkeys(errors)),
                final_prose_review='REQUIRED',science='NOT_EVALUATED')


def summarize(jobs):
    matrix={};counts={}
    candidate_name='candidate' if any(j['source']=='candidate' for j in jobs) else 'failed_native'
    expected_jobs={source+'/'+wording for source in ('accepted',candidate_name) for wording in ('original','natural')}
    present=set()
    for job in jobs:
        label=job['source']+'/'+job['wording'];present.add(label)
        states=[]
        for phase in job.get('phases',[]):
            for row in phase['turns']:
                status=row.get('check',{}).get('status','NOT_RUN');states.append(status)
                matrix.setdefault(row['id'],{})[label]=status
        counts[label]=dict(checked=states.count('CHECKED'),failed=states.count('FAIL'),
                           blocked=states.count('BLOCKED_INPUT'),total=len(states),worker_status=job.get('status'))
    incomplete=present!=expected_jobs or any(c['total']!=14 or c['worker_status']!='RECORDED' for c in counts.values())
    return dict(status='INCOMPLETE_COMPARISON' if incomplete else 'RECORDED_FOR_COMPARISON',matrix=matrix,counts=counts,
                missing_jobs=sorted(expected_jobs-present),release='NOT_ACCEPTED',full_previous_suites='PENDING',stress_300='PENDING',
                final_answer_review='REQUIRED',science='NOT_EVALUATED')
