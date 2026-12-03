"""Controlled proof of an unverified natural deliverable; not a Qwen result."""
from pathlib import Path
import json,os,sys,tempfile
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
import pandas as pd
import agent_core as ac
import project_store as ps
from test_native_protocol_regressions import Backend,response,tool
with tempfile.TemporaryDirectory(prefix='geomag_natural_goal_gap_') as directory:
    store=ac.FrameStore(workspace=ps.Workspace(root=Path(directory)/'projects'))
    frame=pd.DataFrame({'timestamp':pd.date_range('2024-09-10',periods=3,freq='min'),'X':[10.,20.,30.],'Y':[1.,2.,3.],'Z':[4.,5.,6.]})
    store.put('raw:irt:2024-09-10',frame)
    derived,_=ac.HANDLERS['calculate_derived_components']({'df_descriptor':'raw:irt:2024-09-10','components':['H']},store)
    backend=Backend([response(calls=[tool('plan_request',tools=['calculate_derived_components'],action='execute',first_tool='calculate_derived_components')]),
        response(json.dumps({'name':'calculate_derived_components','arguments':{'df_descriptor':'derived:irt:2024-09-10','components':['H']}})),response('H рассчитан.')])
    query='Построй H из derived:irt:2024-09-10 без новой загрузки. Имя файла выбери автоматически. Укажи реально созданный файл.'
    with patch.dict(os.environ,{'GEOMAG_REQUEST_FLOW':'native','GEOMAG_DEBUG_PARSER':'0','GEOMAG_DEBUG_SCRATCHPAD':'0'}),patch.object(ac.loader,'_load_station_cache',return_value={}):
        result=ac.run_agent(query,brain=ac.LlamaBrain(backend),store=store,verbose=False)
    report={'scope':'Controlled wrong capability choice with real local calculation, no live model. Demonstrates a code-level acceptance gap, not the cause of the latest run.','query':query,
        'selected':result['request_plan']['available'],'actual_successful_tools':[c['tool'] for c in result['tool_calls'] if c.get('ok')],
        'observed_ok':result['ok'],'actual_plots':result['plots'],'gap_reproduced':result['ok'] and not result['plots'],
        'language_acceptance':'FAIL','production_modified':False}
    assert report['gap_reproduced'] is True
Path(__file__).with_name('local_goal_gap.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
