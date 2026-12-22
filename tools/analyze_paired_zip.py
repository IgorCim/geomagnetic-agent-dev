"""Read a saved paired-run ZIP. No agent, source download or model imports."""
from pathlib import Path
import hashlib,json,zipfile
from collections import Counter


def failure_details(report):
    lines = []
    for job in report['jobs']:
        for phase in job.get('phases', []):
            for turn in phase.get('turns', []):
                check = turn.get('check') or {}
                if turn.get('role') != 'target' or check.get('status') == 'CHECKED':
                    continue
                lines.append(f"{job['source']}/{job['wording']} {turn['id']} {check}")
                lines.append(str(turn.get('prompt', '')))
                for item in turn.get('engine_results', []):
                    result = item.get('result') or {}
                    plan = result.get('request_plan') or {}
                    keys = ('action', 'answer', 'available', 'required_tools', 'proposal')
                    trace = {k: plan[k] for k in keys if k in plan} if isinstance(plan, dict) else {}
                    calls = [{k: c[k] for k in ('tool', 'ok', 'error') if k in c}
                             for c in result.get('tool_calls', [])]
                    lines.append(json.dumps(dict(plan=trace, stop=result.get('stop_reason'),
                                                 rounds=result.get('rounds'), calls=calls,
                                                 plots=result.get('plots')), ensure_ascii=False))
                lines.append(str(turn.get('answer', '')))
    return '\n'.join(lines)


def analyze(archive, *, display=True):
    archive=Path(archive)
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        if names.count('report.json')!=1:raise ValueError('exactly one root report.json required')
        info=z.getinfo('report.json')
        if info.file_size>64*1024*1024:raise ValueError('report exceeds read budget')
        raw=z.read('report.json');report=json.loads(raw)
        verified=False
        if names.count('evidence_files.json')==1:
            manifest=json.loads(z.read('evidence_files.json'))
            if manifest.get('report.json')!=hashlib.sha256(raw).hexdigest():raise ValueError('report hash mismatch')
            verified=True
        if not isinstance(report.get('jobs'),list):raise ValueError('paired jobs missing')
        rows=[];counts={};issues=[]
        for job in report['jobs']:
            source=job.get('source');wording=job.get('wording');key=f'{source}/{wording}'
            if key in counts:raise ValueError('duplicate comparison arm')
            counter=Counter()
            for phase in job.get('phases',[]):
                for turn in phase.get('turns',[]):
                    if turn.get('role')!='target':continue
                    check=turn.get('check') or {};status=check.get('status','NOT_CHECKED');counter[status]+=1
                    engines=[e['result'] for e in turn.get('engine_results',[]) if isinstance(e.get('result'),dict)]
                    calls=[c for e in engines for c in e.get('tool_calls',[])]
                    row=dict(source=source,wording=wording,id=turn.get('id'),status=status,
                        errors=check.get('errors',[]),answer=turn.get('answer',''),
                        successful_calls=[dict(tool=c.get('tool'),arguments=c.get('arguments')) for c in calls if c.get('ok')],
                        intermediate_errors=[dict(tool=c.get('tool'),error=c.get('error')) for c in calls if not c.get('ok')],
                        artifacts=turn.get('artifacts',{}),final_prose_review='REQUIRED')
                    rows.append(row)
                    if status!='CHECKED':issues.append(f"{key} {row['id']}: {status}; {row['errors']}")
                    if not row['answer'].strip():issues.append(f"{key} {row['id']}: empty final answer")
            counts[key]=dict(counter)
        expected={'accepted/original','accepted/natural','candidate/original','candidate/natural'}
        if set(counts)!=expected:issues.append('comparison arms missing or unexpected')
        expected_ids=set(report.get('selected_pairs') or [])
        if expected_ids:
            for arm in expected:
                observed=[r['id'] for r in rows if f"{r['source']}/{r['wording']}"==arm]
                if set(observed)!=expected_ids or len(observed)!=len(expected_ids):issues.append(arm+': target set incomplete or duplicated')
        summary=dict(protocol='automatic-saved-zip-review-v1',model_calls=0,
            source_archive=str(archive),report_sha256=hashlib.sha256(raw).hexdigest(),
            report_hash_verified=verified,counts=counts,issues=issues,targets=rows,
            acceptance='NOT_GRANTED',scope='Saved checks and final answers; no new scientific validation or semantic judge.')
    lines=['АВТОРАЗБОР ZIP: новых вызовов модели — 0.',
           'SHA256 отчёта: '+('проверен' if verified else 'нет манифеста; не подтверждён')]
    for key,count in counts.items():lines.append(key+': '+json.dumps(count,ensure_ascii=False))
    for row in rows:
        label=f"{row['source']}/{row['wording']} {row['id']}"
        successful=Counter(c['tool'] for c in row['successful_calls'])
        lines.append('\n'+label+' — '+row['status']+'; вызовы: '+json.dumps(dict(successful),ensure_ascii=False))
        answer=row['answer'];lines.append(answer[:900]+(' … [полный ответ в summary.json]' if len(answer)>900 else ''))
        if 'wrong sorting' in row['errors']:
            exports = [call for call in row['successful_calls'] if call['tool'] == 'export_project']
            args = exports[-1]['arguments'] if exports else None
            submitted = args.get('sort_by', 'параметр пропущен') if isinstance(args, dict) else 'нет записи'
            recorded = row['artifacts'].get('manifest_sort_by', 'нет записи в отчёте')
            lines.append(f'Сортировка при вызове: {submitted}. В манифесте: {recorded}.')
        if row['errors']:lines.append('Ошибки проверки: '+str(row['errors']))
        if row['intermediate_errors']:lines.append('Промежуточных отказов: '+str(len(row['intermediate_errors']))+'; сами по себе не считаются неправильным итогом.')
    lines.append('\nОбщий PASS не выдан. CHECKED — результат сохранённых проверок; окончательный текст требует просмотра.')
    if issues:lines.append('Замечания: '+json.dumps(issues,ensure_ascii=False))
    details = failure_details(report)
    if details:
        lines.extend(['ДИАГНОСТИКА НЕПРОШЕДШИХ ЗАДАНИЙ', details])
    text='\n'.join(lines)
    output=archive.parent/(archive.stem+'_auto_review');output.mkdir(exist_ok=True)
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'summary.txt').write_text(text,encoding='utf-8')
    if display:print(text,flush=True)
    return {'summary':summary,'directory':str(output),'text':text}


def copy_with_review(original,destination):
    """Keep the original evidence byte-for-byte; annotate only its delivery copy."""
    import shutil
    original=Path(original);destination=Path(destination)
    if original.resolve()==destination.resolve():raise ValueError('delivery copy must differ from original')
    result=analyze(original)
    shutil.copy2(original,destination)
    with zipfile.ZipFile(destination,'a',zipfile.ZIP_DEFLATED) as z:
        for name in ('summary.json','summary.txt'):
            member='auto_review/'+name
            if member in z.namelist():raise ValueError('review member already present')
            z.write(Path(result['directory'])/name,member)
    return result
