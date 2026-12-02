"""Find exact saved candidate inputs; recover only JSON evidence from ZIP."""
from __future__ import annotations
import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
import tempfile
import zipfile

REVISION='5d662d2837bdab6d41aadb1af20be2675d05abad'
MAX_JSON=4*1024*1024
SKIP={'.git','.venv','venv','node_modules','__pycache__','models','sources','site-packages'}


def _json(data):
    if len(data)>MAX_JSON:raise ValueError('JSON input exceeds original evidence limit')
    return json.loads(data.decode('utf-8-sig'))


def _candidate(report):
    snapshots=report.get('source_snapshots') if isinstance(report,dict) else None
    candidate=snapshots.get('candidate') if isinstance(snapshots,dict) else None
    return isinstance(candidate,dict) and candidate.get('revision')==REVISION


def _directories(roots):
    seen=set()
    for root in roots:
        root=Path(root)
        if not root.is_dir():continue
        for current,folders,files in os.walk(root,followlinks=False):
            folders[:]=sorted(n for n in folders if n not in SKIP and not (Path(current)/n).is_symlink())
            parent=Path(current)
            if 'report.json' in files and (parent/'model_calls').is_dir():
                resolved=parent.resolve()
                if resolved not in seen:seen.add(resolved);yield resolved


def _archives(roots):
    seen=set()
    for root in roots:
        root=Path(root)
        if not root.is_dir():continue
        for current,folders,files in os.walk(root,followlinks=False):
            folders[:]=sorted(n for n in folders if n not in SKIP and not (Path(current)/n).is_symlink())
            for name in sorted(files):
                if not (name.startswith('paired_language_') and name.endswith('.zip')):continue
                path=Path(current)/name
                if path.is_symlink():continue
                resolved=path.resolve()
                if resolved not in seen:seen.add(resolved);yield resolved


def _signature(cases):
    # Do not silently substitute another live run that used different model inputs.
    data=[(c['case'],c['wording'],c['arguments']) for c in cases]
    return hashlib.sha256(json.dumps(data,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def _zip_inputs(path):
    with zipfile.ZipFile(path) as archive:
        members=archive.infolist()
        for info in members:
            if info.is_dir():continue
            parts=PurePosixPath(info.filename).parts
            # Only a root report or a single wrapping directory is considered.
            if parts[-1:]!=('report.json',) or len(parts)>2:continue
            prefix=info.filename[:-len('report.json')]
            if info.file_size>MAX_JSON:continue
            report_bytes=archive.read(info)
            if not _candidate(_json(report_bytes)):continue
            selected={'report.json':report_bytes}
            for item in members:
                relative=item.filename[len(prefix):] if item.filename.startswith(prefix) else ''
                pieces=PurePosixPath(relative).parts
                if relative.startswith('model_calls/') and len(pieces)!=2:
                    raise ValueError('Unsafe nested model evidence path')
                if len(pieces)!=2 or pieces[0]!='model_calls' or not pieces[1].endswith('.json'):continue
                if ('\\' in relative or PurePosixPath(relative).is_absolute()
                        or PureWindowsPath(relative).drive or ':' in relative
                        or any(p in ('.','..') for p in pieces) or not re.fullmatch(r'[0-9]+\.json',pieces[1])):
                    raise ValueError('Unsafe model evidence path')
                if item.file_size>MAX_JSON:raise ValueError('Oversized model evidence')
                data=archive.read(item);row=_json(data)
                if not isinstance(row,dict):continue
                tag=row.get('tag','')
                if ('response_format' not in row.get('request',{}) or not tag.startswith('candidate/')):continue
                # The probe validates exact six tags and rejects duplicates later.
                if relative in selected:raise ValueError('Duplicate evidence path in ZIP')
                selected[relative]=data
            # Check the exporter checksum index when this bundle includes it.
            manifest_name=prefix+'evidence_files.json'
            if manifest_name in archive.namelist():
                checksum_info=archive.getinfo(manifest_name)
                if checksum_info.file_size>MAX_JSON:raise ValueError('Oversized checksum index')
                checksums=_json(archive.read(checksum_info))
                if not isinstance(checksums,dict):raise ValueError('Invalid checksum index')
                for name,data in selected.items():
                    if checksums.get(name)!=hashlib.sha256(data).hexdigest():
                        raise ValueError('Evidence checksum mismatch: '+name)
            return selected
    raise ValueError('ZIP contains no report for candidate 5d662d2')


def find_inputs(roots, output_parent, load_cases, hints=()):
    roots=[Path(p) for p in roots];output_parent=Path(output_parent)
    diagnostics=[];matches=[];seen=set()
    def inspect(path):
        path=Path(path)
        if not path.exists():return
        key=str(path.resolve())
        if key in seen:return
        seen.add(key)
        try:
            if path.is_dir():
                if not _candidate(_json((path/'report.json').read_bytes())):
                    raise ValueError('Different source revision')
                cases=load_cases(path)
                matches.append(dict(path=str(path.resolve()),origin=str(path.resolve()),kind='directory',signature=_signature(cases)))
            elif path.suffix.lower()=='.zip':
                payload=_zip_inputs(path)
                output_parent.mkdir(parents=True,exist_ok=True)
                recovered=Path(tempfile.mkdtemp(prefix='recovered_selection_',dir=output_parent))
                for name,data in payload.items():
                    target=recovered/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
                cases=load_cases(recovered)
                matches.append(dict(path=str(recovered),origin=str(path.resolve()),kind='zip',signature=_signature(cases)))
            else:raise ValueError('Expected saved run directory or ZIP')
        except (OSError,ValueError,TypeError,KeyError,zipfile.BadZipFile) as exc:
            diagnostics.append(dict(path=key,error=type(exc).__name__+': '+str(exc)))
    # A usable caller-selected run takes precedence over a broad search.
    for hint in hints:
        if hint:inspect(hint)
        if matches:return dict(status='FOUND',selected=matches[0],diagnostics=diagnostics)
    for path in _directories(roots):inspect(path)
    if not matches:
        for path in _archives(roots):inspect(path)
    distinct={row['signature'] for row in matches}
    if len(distinct)>1:
        return dict(status='AMBIGUOUS',matches=matches,diagnostics=diagnostics,
            message='Several saved runs have different actual inputs; set qa_selection_input to the intended folder or ZIP.')
    if matches:return dict(status='FOUND',selected=matches[0],matches=matches,diagnostics=diagnostics)
    return dict(status='NOT_FOUND',searched=[str(p) for p in roots if p.is_dir()],diagnostics=diagnostics,
        message='Saved model inputs were not found. Use the downloaded comparison ZIP; console text cannot restore the exact model requests.')
