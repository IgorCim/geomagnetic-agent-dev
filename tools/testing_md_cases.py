"""Direct historical/current triplets; historical answers never enter model input."""
from pathlib import Path
import hashlib,json,re,runpy,zipfile
ROOT=Path(__file__).resolve().parents[1]
SHA='85e7b04b074a225b44d09d3fa9bd0dc2544c3bc9b491b109e37664413bf270da'
BASE=runpy.run_path(str(ROOT/'tools/paired_language_cases.py'))


def corpus(root=ROOT):
    data=(Path(root)/'tests/fixtures/testing_md_triplets_v2.json').read_bytes()
    if hashlib.sha256(data.replace(b'\r\n',b'\n')).hexdigest()!=SHA:raise ValueError('Historical triplet corpus changed')
    return json.loads(data)


def plan(wording,root=ROOT):
    if wording not in ('original','natural'):raise ValueError('unknown wording')
    phases=[]
    for pair in corpus(root)['pairs']:
        steps=[dict(id='SETUP-%d-'%i+old['case_id'].split()[-1],prompt=old['prompt'],role='setup',
                    expected=dict(kind='preparation'),historical=old) for i,old in enumerate(pair['setup'],1)]
        steps.append(dict(id=pair['id'],prompt=pair[wording],role='target',requires_frames=pair['requires_frames'],
                          expected=pair['expected'],historical=pair['historical']))
        phases.append(dict(id=pair['id'].lower(),cases=steps))
    return phases


def inspect_project_archive(result,expected):
    events=[c for c in result.get('tool_calls',[]) if c.get('ok') and c.get('export_result')]
    if not events:return ['no successful export'],{}
    event=events[-1];payload=event['export_result'];path=Path(payload['path']);errors=[]
    if path.name!=expected['filename']:errors.append('wrong ZIP filename')
    if not path.is_file():return ['archive file missing'],{}
    with zipfile.ZipFile(path) as bundle:
        if bundle.testzip() is not None:errors.append('ZIP integrity failure')
        names=bundle.namelist();manifest=json.loads(bundle.read('export_manifest.json'))
        if manifest.get('project')!=expected['project']:errors.append('wrong project')
        if manifest.get('sort_by')!=['start_date','station']:errors.append('wrong sorting')
        source_files=manifest.get('source_files') or payload.get('source_files') or {}
        for station in expected['stations']:
            prefix=expected['top']+'/'+station+'/'+expected['day']+'/'
            if not any(n.startswith(prefix) and n.endswith('raw.csv') for n in names):errors.append('requested raw station/day not archived')
        allowed={expected['top']}
        top={n.split('/')[0] for n in names if '/' in n.rstrip('/') or n.endswith('/')}
        if top!=allowed:errors.append('unexpected top-level user folder')
        graphs=[n for n in names if n.lower().endswith('.html') and '/' in n]
        if not graphs:errors.append('project graph absent from archive')
        for graph in graphs:
            if graph not in source_files:errors.append('graph lacks canonical provenance')
        return errors,dict(archive=str(path),members=names,manifest_sort_by=manifest.get('sort_by'),graphs=[dict(member=n) for n in graphs])


def assess(card,record,artifacts):
    if card.get('role')=='setup':return dict(status='RECORDED_SETUP',scope='Preparation; target prerequisites checked separately.')
    kind=card['expected']['kind']
    if kind not in ('fetch','batch','project_archive'):return BASE['assess'](card,record,artifacts)
    if record.get('execution_status')=='BLOCKED_INPUT':return dict(status='BLOCKED_INPUT',errors=[],requires=record.get('missing_inputs',[]))
    expected=card['expected'];errors=[]
    engines=[e.get('result',{}) for e in record.get('engine_results',[])];answer=record.get('answer','')
    if record.get('execution_status')!='HANDLER_RETURNED' or not engines or engines[-1].get('ok') is not True:errors.append('execution incomplete')
    if not answer.strip():errors.append('empty answer')
    inventory=artifacts.get('frame_inventory',{})
    if kind in ('fetch','batch'):
        stations=expected.get('stations',[expected.get('station')])
        for station in stations:
            handle='raw:'+station+':'+expected['day'];frame=inventory.get(handle,{})
            if frame.get('rows',0)<=0 or frame.get('days')!=[expected['day']]:errors.append('requested actual table absent or wrong dates')
            if handle not in answer:errors.append('actual table identifier omitted')
        if kind=='fetch':
            frame=inventory.get('raw:'+expected['station']+':'+expected['day'],{})
            if not BASE['number_present'](frame.get('rows'),answer,0):errors.append('row count omitted')
            if not frame.get('source') or not any(x in answer.lower() for x in ('intermagnet','edinburgh','kyoto')):errors.append('source omitted')
            if not any(x in answer.lower() for x in ('definitive','provisional','reported','best-avail','окончатель','предваритель')):errors.append('publication state omitted')
    if kind=='project_archive':
        errors.extend(artifacts.get('archive_errors',['archive not inspected']))
        if expected['filename'] not in answer:errors.append('archive filename omitted')
    return dict(status='FAIL' if errors else 'CHECKED',errors=list(dict.fromkeys(errors)),final_prose_review='REQUIRED',science='NOT_EVALUATED')


def summarize(jobs,only_ids=None):
    expected=[p for p in corpus()['pairs'] if only_ids is None or p['id'] in only_ids]
    if not expected or (only_ids is not None and set(only_ids)-{p['id'] for p in expected}):raise ValueError('unknown focused pair')
    targets=[]
    for job in jobs:
        job=dict(job,phases=[dict(p,turns=[r for r in p['turns'] if r.get('role')=='target']) for p in job.get('phases',[])])
        targets.append(job)
    result=BASE['summarize'](targets)
    complete=(len(jobs)==4 and not result['missing_jobs'] and all(sum(len(p['turns']) for p in j['phases'])==len(expected) and j.get('status')=='RECORDED' for j in targets))
    result['status']=('RECORDED_FOCUSED_COMPARISON' if only_ids is not None else 'RECORDED_FOR_COMPARISON') if complete else 'INCOMPLETE_COMPARISON'
    result['selected_pairs']=[p['id'] for p in expected]
    result['full_triplet_comparison']='PENDING' if only_ids is not None else result['status']
    result['comparison_rows']=[dict(id=p['id'],historical=p['historical'],current=result['matrix'].get(p['id'],{})) for p in expected]
    return result
