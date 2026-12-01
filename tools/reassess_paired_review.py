"""Reassess saved evidence only. Never calls a brain, loader or agent executor."""
from pathlib import Path
from datetime import datetime,timezone
import copy,csv,hashlib,json,runpy,tempfile,zipfile
ROOT=Path(__file__).resolve().parents[1]


def reassess(run_dir):
    run_dir=Path(run_dir).resolve();original_path=run_dir/'report.json'
    original_bytes=original_path.read_bytes();original=json.loads(original_bytes)
    if original.get('protocol')!='paired-language-v1':raise ValueError('Expected saved paired-language-v1 report')
    criteria=runpy.run_path(str(ROOT/'tools/paired_language_cases.py'))
    checker=runpy.run_path(str(ROOT/'tools/run_native_acceptance.py'))['archive_check']
    history=runpy.run_path(str(ROOT/'tools/testing_md_cases.py'))['corpus']()
    known={p['original']:p['historical'] for p in history['pairs']}
    jobs=copy.deepcopy(original['jobs']);changes=[]
    for job in jobs:
        plans={c['id']:c for p in criteria['plan'](job['wording']) for c in p['cases']}
        for phase in job.get('phases',[]):
            for row in phase['turns']:
                before=copy.deepcopy(row.get('check',{}));card=plans[row['id']]
                artifacts=copy.deepcopy(row.get('artifacts',{}));details={}
                if card['expected']['kind']=='archive' and row.get('execution_status')=='HANDLER_RETURNED':
                    final=next((x.get('result',{}) for x in reversed(row.get('engine_results',[])) if x.get('result')), {})
                    try:
                        problems,details=checker(final,card['expected']['nested'])
                        artifacts.update(archive_errors=problems,archive_members=[g['member'] for g in details.get('graphs',[])])
                    except Exception as exc:
                        artifacts['archive_errors']=['archive reinspection failed: '+repr(exc)]
                row['artifacts']=artifacts;row['check']=criteria['assess'](card,row,artifacts)
                match=known.get(card['prompt'])
                row['historical_link']=match if match else dict(status='NO_EXACT_TESTING_MD_CARD',scope='Video scenario or other wording, not a quoted historical log card.')
                changes.append(dict(source=job['source'],wording=job['wording'],id=row['id'],before=before,after=row['check'],artifact_details=details))
                print(job['source'],job['wording'],row['id'],before.get('status'),'->',row['check']['status'],row['check'].get('errors',[]),flush=True)
    report=criteria['summarize'](jobs)
    report.update(protocol='reassessment-without-inference-v1',status='REASSESSED_NO_INFERENCE',original_report_sha256=hashlib.sha256(original_bytes).hexdigest(),original_report=str(original_path),jobs=jobs,changes=changes,model_calls=0,
                  corrections=['Service index.html is metadata when correctly declared and contains no scientific graph.','Generic no confirmed results is not an explanation that the requested table is absent.'],
                  historical_scope='Only literal matches are linked to TESTING.md. V1 video questions are not retroactively called historical log matches.')
    output=Path(tempfile.mkdtemp(prefix='reassessment_',dir=run_dir));(output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
    with (output/'changes.csv').open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.writer(file);writer.writerow(['source','wording','case','before','after','reason'])
        for r in changes:writer.writerow([r['source'],r['wording'],r['id'],r['before'].get('status'),r['after']['status'],'; '.join(r['after'].get('errors',[]))])
    archive=output.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as bundle:
        for path in output.iterdir():bundle.write(path,path.name)
    assert original_path.read_bytes()==original_bytes,'Original evidence unexpectedly changed'
    print('Переоценка без новых вызовов модели:',output,'\nZIP:',archive,flush=True)
    return dict(run_dir=str(output),archive=str(archive),report=report)
