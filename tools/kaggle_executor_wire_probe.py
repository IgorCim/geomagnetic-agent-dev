# Compact causal probe on existing dev brain; no checkout or source replacement.
from pathlib import Path
from urllib.request import urlopen
import hashlib,runpy,subprocess,tempfile
import agent_core as ac

assert 'brain' in globals() and isinstance(brain,ac.LlamaBrain), 'Нужен существующий загруженный dev-brain.'
qa_wire_root=Path(ac.__file__).resolve().parent
qa_wire_remote=subprocess.check_output(['git','-C',str(qa_wire_root),'remote','get-url','origin'],text=True).strip()
assert qa_wire_remote=='https://github.com/IgorCim/geomagnetic-agent-dev.git', 'Только dev-checkout; оригинал не используем.'
qa_wire_revision='ed50be1c2dabe8782db816a1340398588d249133'
qa_wire_files={'tools/probe_executor_envelope.py': '079f377b114f42c0f75117004d3c49bb1098cc388caed67d3fbf4e49703b78d8', 'tests/fixtures/executor_envelope_v1.json': 'a026a803b2536e796f27a7d217932894a93958e4e2f6d0f19fd83aea15f69b42'}
qa_wire_parent=qa_wire_root/'verification';qa_wire_parent.mkdir(exist_ok=True)
qa_wire_components=Path(tempfile.mkdtemp(prefix='executor_wire_components_',dir=qa_wire_parent))
for qa_wire_name,qa_wire_sha in qa_wire_files.items():
    qa_wire_url='https://raw.githubusercontent.com/IgorCim/geomagnetic-agent-dev/'+qa_wire_revision+'/'+qa_wire_name
    with urlopen(qa_wire_url,timeout=30) as qa_wire_response:qa_wire_bytes=qa_wire_response.read()
    assert hashlib.sha256(qa_wire_bytes).hexdigest()==qa_wire_sha, 'SHA256 не совпал: '+qa_wire_name
    qa_wire_path=(qa_wire_components/qa_wire_name).resolve()
    assert qa_wire_path.is_relative_to(qa_wire_components.resolve())
    qa_wire_path.parent.mkdir(parents=True,exist_ok=True);qa_wire_path.write_bytes(qa_wire_bytes)
    if qa_wire_path.suffix=='.py':compile(qa_wire_bytes,str(qa_wire_path),'exec')
for qa_wire_ui_name in ('demo','qa_download'):
    qa_wire_ui=globals().get(qa_wire_ui_name)
    if qa_wire_ui is not None:qa_wire_ui.close()
qa_wire_module=runpy.run_path(str(qa_wire_components/'tools/probe_executor_envelope.py'))
qa_wire_result=qa_wire_module['run'](brain)
