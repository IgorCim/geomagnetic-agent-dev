"""Read saved comparison chains and ZIP manifests; never import or invoke an agent.

Usable for any frozen comparison revision. Source files, archives, model
parameters and historical criteria are never changed. No archive extraction.
"""
from contextlib import AbstractContextManager
from pathlib import Path, PurePosixPath
import hashlib
import io
import json
import zipfile

MAX_READ = 20_000_000
ARGUMENT_KEYS = {'name','archive_name','folders','folder_layout','sort_by','source_order','include_index',
    'project','station_code','stations','start_date','end_date','max_downloads','data_source',
    'df_descriptor','components','component','filename','layout'}


class Evidence(AbstractContextManager):
    def __init__(self, path):
        self.path=Path(path)
        self.bundle=None
        if self.path.is_dir():
            self.root=self.path.resolve()
            self.names=sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob('*')
                              if p.is_file() and 'sources' not in p.relative_to(self.root).parts and not p.is_symlink())
        else:
            self.bundle=zipfile.ZipFile(self.path)
            self.names=self.bundle.namelist()
            if len(self.names)!=len(set(self.names)):
                self.bundle.close()
                raise ValueError('Duplicate archive members are ambiguous evidence')
        self.manifest=self.read_json('evidence_files.json') if 'evidence_files.json' in self.names else {}

    def read(self, name):
        parts=PurePosixPath(name)
        if parts.is_absolute() or '..' in parts.parts or '\\' in name or ':' in name:
            raise ValueError('Unsafe evidence-relative path')
        if self.bundle:
            if self.bundle.getinfo(name).file_size>MAX_READ:raise ValueError('Evidence member exceeds read limit')
            value=self.bundle.read(name)
        else:
            path=(self.root/name).resolve()
            if not path.is_relative_to(self.root):raise ValueError('Evidence path escapes root')
            if path.stat().st_size>MAX_READ:raise ValueError('Evidence file exceeds read limit')
            value=path.read_bytes()
        expected=getattr(self,'manifest',{}).get(name)
        if expected and hashlib.sha256(value).hexdigest()!=expected:raise ValueError('Evidence SHA256 mismatch: '+name)
        return value

    def read_json(self,name):return json.loads(self.read(name).decode('utf-8-sig'))
    def __exit__(self,*exc):
        if self.bundle:self.bundle.close()


def listing(values,limit=24):
    values=sorted(set(values))
    return {'items':values[:limit],'total':len(values),'omitted':max(0,len(values)-limit)}


def filing_payload(content):
    """Only the artifact receipt, without reprinting system prompts or table data."""
    value=content
    for _ in range(4):
        if isinstance(value,str):
            try:value=json.loads(value)
            except (ValueError,TypeError):return None
        if not isinstance(value,dict):return None
        if 'project_chart_paths' in value or 'filed_into_project' in value or str(value.get('path','')).lower().endswith('.html'):
            return {k:value[k] for k in ('ok','path','project_chart_paths','filed_into_project') if k in value}
        if 'result' not in value:return None
        value=value['result']
    return None


def inspect(path, *, expected_revision=None, phases=('tool-05',)):
    with Evidence(path) as source:
        report=source.read_json('report.json')
        revision=report.get('source_snapshots',{}).get('candidate',{}).get('revision')
        if expected_revision is not None and revision!=expected_revision:raise ValueError('Evidence belongs to another candidate')
        result={'candidate':revision,'new_model_calls':0,'read_only':True,
                'source_report_sha256':hashlib.sha256(source.read('report.json')).hexdigest(),
                'manifest_available':bool(source.manifest),'chains':[]}
        chains={}
        for job in report.get('jobs',[]):
            for phase in job.get('phases',[]):
                if phase['id'] not in phases:continue
                prefix='runs/'+job['source']+'/'+job['wording']+'/'+phase['id']+'/'
                chain={'source':job['source'],'wording':job['wording'],'phase':phase['id'],'steps':[],
                       'standalone_html':listing(n[len(prefix):] for n in source.names if n.startswith(prefix+'plots/') and n.endswith('.html')),
                       'project_data':listing(n[len(prefix):] for n in source.names if n.startswith(prefix+'projects/') and n.endswith('.csv')),
                       'project_html':listing(n[len(prefix):] for n in source.names if n.startswith(prefix+'projects/') and n.endswith('.html')),
                       'filing_receipts':[],'archives':[]}
                chains[(job['source'],job['wording'],phase['id'])]=chain
                result['chains'].append(chain)
                for turn in phase.get('turns',[]):
                    engines=[e.get('result') or {} for e in turn.get('engine_results',[])]
                    step={'id':turn['id'],'check':turn.get('check'),'engines':[],
                          'prompt_sha256':hashlib.sha256(turn.get('prompt','').encode()).hexdigest(),
                          'historical_reference':{k:v for k,v in (turn.get('historical') or {}).items() if k in ('case_id','source_revision','line_start')}}
                    chain['steps'].append(step)
                    for engine in engines:
                        row={k:engine.get(k) for k in ('ok','error','stop_reason')}
                        row['outputs']=(engine.get('request_plan') or {}).get('outputs')
                        row['calls']=[];step['engines'].append(row)
                        for event in engine.get('tool_calls',[]):
                            args=event.get('arguments') or {}
                            call={k:event[k] for k in ('tool','ok','executed','error','project','frame_handle','frame_handles','plot') if k in event}
                            call['arguments']={k:v for k,v in args.items() if k in ARGUMENT_KEYS}
                            omitted=set(args)-ARGUMENT_KEYS
                            if omitted:call['omitted_argument_keys']=sorted(omitted)
                            row['calls'].append(call)
                            receipt=event.get('export_result') if event.get('ok') else None
                            if not receipt:continue
                            name=prefix+'exports/'+Path(receipt.get('path') or receipt.get('filename','')).name
                            archived={'evidence_member':name,'present':name in source.names}
                            chain['archives'].append(archived)
                            if not archived['present']:continue
                            with zipfile.ZipFile(io.BytesIO(source.read(name))) as archive:
                                members=archive.namelist()
                                archived['members']=listing(members)
                                for metadata in ('export_manifest.json','manifest.json'):
                                    if metadata not in members:continue
                                    if archive.getinfo(metadata).file_size>MAX_READ:raise ValueError('Archive manifest exceeds read limit')
                                    data=json.loads(archive.read(metadata).decode('utf-8-sig'))
                                    archived[metadata]={k:data[k] for k in ('project','stations','dates','sort_by','folders','folder_layout','source_order') if k in data}
                                    if isinstance(data.get('source_files'),dict):
                                        archived['selected_sources']=listing(data['source_files'].values())
        seen=set()
        for name in sorted(n for n in source.names if n.startswith('model_calls/') and n.endswith('.json')):
            packet=source.read_json(name);tag=packet.get('tag','').split('/')
            if len(tag)!=4 or tuple(tag[:3]) not in chains:continue
            chain=chains[tuple(tag[:3])]
            for message in (packet.get('request') or {}).get('messages',[]):
                if message.get('role')!='tool':continue
                payload=filing_payload(message.get('content'))
                if payload is None:continue
                key=(tuple(tag[:3]),json.dumps(payload,sort_keys=True,ensure_ascii=False))
                if key in seen:continue
                seen.add(key);chain['filing_receipts'].append({'case':tag[3],'payload':payload})
        if not result['chains']:raise ValueError('Requested comparison phases are absent')
        return result


def run(path, **kwargs):
    result=inspect(path,**kwargs)
    print('Читаю только сохранённую цепочку. Новых обращений к модели: 0.',flush=True)
    print(json.dumps({k:v for k,v in result.items() if k!='chains'},ensure_ascii=False),flush=True)
    for chain in result['chains']:print('ЦЕПОЧКА '+json.dumps(chain,ensure_ascii=False),flush=True)
    print('Это разбор свидетельств, не новый PASS. Полные исходные журналы сохранены без изменений.',flush=True)
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('path');parser.add_argument('--revision')
    args=parser.parse_args();run(args.path,expected_revision=args.revision)
