"""Native capability discovery: no second interpretation or mandatory method list.

Opt-in while real-model acceptance is pending. The old entry points remain
available for compatibility. This module does not execute scientific handlers.
"""
from __future__ import annotations
import ast
import json
import copy
import os
import re
import request_planner as registry
from request_operations import NETWORK_TOOLS

NAME = 'plan_request'
MAX_SCHEMAS = 10
MAX_REVISIONS = 4
MAX_CONTEXT_CHARS = 2400
MAX_REFERENCE_CHARS = 700


def enabled(brain):
    return (os.environ.get('GEOMAG_REQUEST_FLOW', 'legacy').strip().lower() == 'native'
            and callable(getattr(brain, 'chat', None)))


# Output kinds are derived from registered operations, never a second model label.
def result_kinds(names):
    plots={'plot_components','plot_comparison','plot_overlay','plot_space_weather_comparison'}
    tables={'fetch_observatory_data','fetch_many','fetch_solar_wind','fetch_geomagnetic_indices','fetch_supermag_data','get_iswa_forecast'}
    projects={'create_project','list_projects','create_task_matrix','process_matrix_batch'}
    return tuple(dict.fromkeys('chart' if n in plots else 'table' if n in tables else
        'project' if n in projects else 'statistics' if n=='get_statistics' else
        'archive' if n=='export_project' else 'validation' if n=='evaluate_custom_formula' else
        'calculation' if n.startswith(('calculate_','apply_','detect_','group_')) or n=='get_station_geomagnetic_coords'
        else 'text' for n in names))


def discovery_schema(catalogue=True):
    description = ('Select action execute/explain/plan and registered work for the current request. '
                   'required=true identifies requested results; false identifies optional helpers. '
                   'explain/plan execute nothing. Selection executes nothing.')
    if catalogue:
        description += '\n' + '\n'.join(k + ': ' + v for k, v in registry.CAPABILITIES.items())
        description += '\nPhysical result definitions:\n'
        description += '\n'.join(k + ': ' + v for k, v in registry.METRIC_PURPOSES.items())
    return dict(type='function', function=dict(name=NAME, description=description, parameters={
        'type':'object', 'additionalProperties':False, 'properties':{
            'action':{'type':'string','enum':['execute','explain','plan']},
            'work':{'type':'array','maxItems':8,'items':{
                'type':'object','additionalProperties':False,'properties':{
                    'tool':{'type':'string','enum':list(registry.CAPABILITIES)},
                    'required':{'type':'boolean'}},'required':['tool','required']}},
        },'required':['action','work']}))


def operation_response_format(name, schemas):
    """Full Qwen call envelope. A choice binds each name to its own arguments.

    None leaves the first operation to the executor within the available schemas;
    it does not impose a helper as the user's goal. A single-name envelope retains
    exactly the measured transport for existing callers and diagnostic replays.
    """
    matches=[s['function'] for s in schemas
             if s['function']['name'] in registry.CAPABILITIES
             and (name is None or s['function']['name']==name)]
    names=[s['name'] for s in matches]
    if not matches or len(names)!=len(set(names)) or (name is not None and len(matches)!=1):
        raise ValueError('operation requires distinct registered schemas')
    variants=[{'type':'object','additionalProperties':False,
        'properties':{'name':{'const':s['name']},'arguments':copy.deepcopy(s['parameters'])},
        'required':['name','arguments']} for s in matches]
    return {'type':'json_object','schema':variants[0] if len(variants)==1 else {'oneOf':variants}}


def prepare_contract(question, store):
    """Preserve identity/effect constraints; do not invent natural-language goals.

Explicitly named API operations retain their method requirements. Native
selection marks requested registered operations separately from optional helpers.
Known table, component, expression, folder and effect checks remain active.
"""
    # Mask values in a project-name role before interpreting data bindings.
    # Keep the original request intact for the model and folder validation.
    binding_text = re.sub(r'(?i)\b(?:проект\w*|project)\s+(?:"[^"\n]*"|«[^»]*»|[\w.-]+)',' ',question)
    request = store.conversation.prepare(binding_text, store, None)
    request.query = question  # no parser-added API instructions in model input
    text = registry.unquoted(question)
    from request_policy import forbids_download, forbids_derivation, forbids_source_substitution
    request.no_fetch = forbids_download(text)
    request.no_derive = forbids_derivation(text)
    request.no_source_substitution = forbids_source_substitution(text)
    # Only an explicit API command establishes an execution obligation here.
    # Mentions in questions, explanations, and project names are not commands.
    commands = registry.unquoted(binding_text).strip()
    imperative = r'(?i)^(?:вызови|выполни|вычисли|рассчитай|получи|используй|call|run)\b[^.!?\n]{0,100}\b'
    named = {name for name in registry.CAPABILITIES if (
        re.search(imperative+re.escape(name)+r'\b',commands)
        or re.match(re.escape(name)+r'\b',commands))
        and not re.search(r'не\s+(?:вызывай|используй|применяй|рассчитывай)\s+'+re.escape(name)+r'\b',commands,re.I)}
    request.required_operations = tuple(sorted(named))
    # A component mentioned in a natural sentence can name an input, a plot,
    # or a derived quantity. Do not turn the old lexical guess into an API constraint.
    request.components = ()
    literals = re.findall(r'\bcomponents\s*=\s*(\[[^]\n]*\])',binding_text)
    if 'get_statistics' in named and len(literals)==1:
        try:
            values=ast.literal_eval(literals[0])
            if not isinstance(values,list) or not values or any(not isinstance(v,str) for v in values):
                raise ValueError('component names required')
            request.components=tuple(values)
        except (ValueError,SyntaxError):
            request.clarification='Параметр components должен содержать список имён компонент.'
    request.wants_plot = bool(named & {'plot_components','plot_comparison','plot_overlay','plot_space_weather_comparison'})
    request.wants_stats = 'get_statistics' in named
    request.wants_derived = False  # method name does not mean the user requested all H/D/I outputs
    request.wants_local_time = 'calculate_local_time' in named
    request.routine = False
    request.target = None  # keyword "load" inside a prohibition is not a data goal
    request.requirements_origin = 'explicit_api_and_bindings'
    try:
        current_dates = registry.explicit_dates(registry.unquoted(binding_text))
        if not current_dates and request.date:current_dates={request.date}
    except ValueError:
        request.clarification = 'Укажите существующую календарную дату.'
        current_dates = set()
    import agent_core as core
    aliases = dict(re.findall(r'([A-Z]{3})=([^,]+)',core.STATION_HINT))
    # Names in an explicit project role are not observatory identifiers.
    entities = re.sub(r'(?i)\b(?:проект\w*|project)\s+[\w.-]+',' ',text)
    candidates = {c.lower() for c in re.findall(r'\b[A-Z]{3}\b',entities) if c not in registry.NON_STATION_CODES}
    known = {k.lower() for k in aliases}
    known |= {h.split(':')[1] for h in store.names() if len(h.split(':'))==3 and h.split(':')[0] in {'raw','derived','math','formula'}}
    try:
        cached = core.loader._load_station_cache() or {}
        known |= {str(k).lower() for k in cached}
    except (OSError,ValueError,TypeError,AttributeError):
        pass  # No network or invented binding when the local catalogue is unavailable.
    roles = set()
    pattern = r'(?i:\b(?:станц\w*|обсерватор\w*|station|INTERMAGNET))\s+([A-Za-z]{3}\b(?:\s*(?:,|и|and)\s*[A-Za-z]{3}\b)*)'
    for match in re.finditer(pattern,entities):
        roles |= {c.lower() for c in re.findall(r'[A-Za-z]{3}',match[1]) if c.upper() not in registry.NON_STATION_CODES and c.lower()!='and'}
    handles = re.findall(r'\b(?:raw|derived|math|formula):([a-zA-Z]{3}):',entities)
    roles |= {c.lower() for c in handles}
    unresolved = candidates - known - roles
    # An ambiguous abbreviation is not permission to impose a partial target set.
    # Only literal codes/handles establish a closed set. A lexical nickname
    # match does not prove that every naturally named station was recognised.
    codes = (roles | (candidates & known)) if not unresolved else set()
    request.allowed_stations = tuple(sorted(codes))
    request.station = next(iter(codes)) if len(codes)==1 else None
    request.allowed_dates = tuple(sorted(current_dates))
    if len(current_dates) == 1:
        request.date = request.fetch_date = next(iter(current_dates))
    elif len(current_dates)>1:
        request.date = request.fetch_date = None
    clocks = re.findall(r'(?<![\d:])([0-2]?\d:[0-5]\d)(?![\d:])',text)
    absolute = re.findall(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})',binding_text)
    if len(absolute)==1:
        import pandas as pd
        stamp=pd.to_datetime(absolute[0],utc=True,errors='coerce')
        if pd.isna(stamp):request.clarification='Укажите существующий момент UTC.'
        else:request.utc_instant=stamp.isoformat()
    elif len(current_dates)==1 and len(clocks)==1 and re.search(r'\bUTC\b',text,re.I):
        from datetime import datetime
        try:
            hour,minute=map(int,clocks[0].split(':'))
            request.utc_instant = datetime.fromisoformat(next(iter(current_dates))).replace(hour=hour,minute=minute).isoformat()+'Z'
        except ValueError:
            request.clarification = 'Укажите существующее время UTC.'
    return request


class Flow:
    def __init__(self, contract, store=None):
        self.contract = contract
        self.store = store
        self.answer = None
        self.action = None
        self.outputs = None
        self.required_tools = None
        self.first_action_requested = False
        self.revisions = 0
        self.offered = []
        self.discovery_calls = []
        self.context_chars = 0

    def station_names(self, catalogue=None):
        import agent_core as core
        from request_bindings import station_name_matches
        if catalogue is None:
            try:catalogue=core.loader._load_station_cache() or {}
            except (OSError,ValueError,TypeError,AttributeError):catalogue={}
        aliases=dict(re.findall(r'([A-Z]{3})=([^,]+)',core.STATION_HINT))
        return station_name_matches(registry.unquoted(self.contract.query),catalogue,aliases)

    def station_argument_error(self, name, args):
        # These coordinate operations require the source catalogue themselves.
        # Validate an ungrounded guessed code before invoking scientific work;
        # never silently replace it with a different station.
        if name not in {'group_stations_by_mlt','calculate_mlt','get_station_geomagnetic_coords'}:return None
        import agent_core as core
        try:catalogue=core.loader.get_available_stations()
        except (OSError,ValueError,TypeError,RuntimeError):return None
        names=self.station_names(catalogue)
        if not names:return None
        codes=args.get('stations',[]) if name=='group_stations_by_mlt' else [args.get('station_code')]
        if not isinstance(codes,list):return None
        unknown=[c for c in codes if isinstance(c,str) and c.upper() not in catalogue
                 and not re.search(r'(?<!\w)'+re.escape(c)+r'(?!\w)',self.contract.query,re.I)]
        # A complete, contiguous list of named observatories also constrains
        # group membership when the proposed codes are valid catalogue entries.
        if name == 'group_stations_by_mlt' and len(names) == len(codes) and len(names) > 1:
            separator = r'(?:\s*,\s*(?:(?:and|и)\s+)?|\s+(?:and|и)\s+)'
            enumeration = separator.join(re.escape(row['text']) for row in names)
            requested = {row['station_code'] for row in names}
            if (not unknown and all(isinstance(code, str) for code in codes)
                    and re.search(r'(?<!\w)' + enumeration + r'(?!\w)', self.contract.query, re.I)
                    and {code.upper() for code in codes} != requested
                    and any(code.upper() not in requested and not re.search(
                        r'(?<!\w)' + re.escape(code) + r'(?!\w)', self.contract.query, re.I
                    ) for code in codes)):
                return 'Station codes differ from the named group: ' + json.dumps(names, ensure_ascii=False)
        if unknown:
            return 'Unknown inferred station codes: '+repr(unknown)+'. Source catalogue names in this request: '+json.dumps(names,ensure_ascii=False)+'. Use the verified code for the requested name; do not substitute another station.'
        return None

    def reference_context(self):
        """Identities for resolving this turn, without past tasks or numerical prose."""
        if self.store is None:return ''
        memory=self.store.conversation
        data={'available_handles':[h for h in self.store.names()[-6:] if len(h)<=200],
              'last_inputs':[h for h in memory.last_inputs[-4:] if self.store.get(h) is not None and len(h)<=200],
              'resolved_reference':self.contract.handle,
              'current_project':getattr(self.store.workspace,'project',None),
              'station_names':self.station_names(),
              'recent_results':(['statistics'] if memory.last_stats else []) + (['chart'] if memory.last_plot else [])}
        while len(json.dumps(data,ensure_ascii=False))>MAX_REFERENCE_CHARS:
            if data['available_handles']:data['available_handles'].pop(0)
            elif data['last_inputs']:data['last_inputs'].pop(0)
            elif data['station_names']:data['station_names'].pop()
            else:raise ValueError('reference context exceeds budget')
        return json.dumps(data,ensure_ascii=False) if any(data.values()) else ''

    def discovery_messages(self, query):
        messages=[{'role':'system','content':discovery_schema()['function']['description']}]
        references=self.reference_context()
        if references:messages.append({'role':'assistant','content':json.dumps({'session_references':json.loads(references)},ensure_ascii=False)})
        messages.append({'role':'user','content':query})
        return messages

    def execution_messages(self, prompt, current, combined, snapshot):
        # Current request remains verbatim. The old recap is reference material,
        # never a second/current user command or a replacement for tool facts.
        messages=[{'role':'system','content':prompt}]
        context={}
        if combined!=current:
            context['conversation_reference']=(combined[:-len(current)] if current and combined.endswith(current) else combined)
        if snapshot:context['verified_session']=json.loads(snapshot)
        if context:messages.append({'role':'assistant','content':json.dumps(context,ensure_ascii=False)})
        messages.append({'role':'user','content':current})
        return messages

    def context_snapshot(self):
        if self.store is None:return ''
        memory = self.store.conversation
        project=getattr(self.store.workspace,'project',None)
        if not (memory.evidence or memory.ground or memory.requested_targets or memory.file_results or project or self.store.names()):return ''
        data = dict(first_successful_table=memory.first_data,
                    recent_handles=[h for h in (memory.recent or self.store.names())[-6:] if len(h)<=200 and self.store.get(h) is not None],
                    prior_requested_targets=list(memory.requested_targets[-2:]),
                    previous_observations=json.loads(memory.evidence_context() or "{}"),
                    verified_files=memory.file_context(self.store),
                    station_names=self.station_names())
        if project:
            import project_store
            rows=project_store.project_tree(project,root=self.store.workspace.root)
            paths=[]
            for row in rows:
                if len(json.dumps(paths+[row['path']],ensure_ascii=False))>700:break
                paths.append(row['path'])
            data['current_project']={'name':project,'relative_paths':paths,'omitted_paths':len(rows)-len(paths)}
        encoded = json.dumps(data,ensure_ascii=False)
        while len(encoded)>MAX_CONTEXT_CHARS:
            if data['prior_requested_targets']:data['prior_requested_targets'].pop(0)
            elif data['recent_handles']:data['recent_handles'].pop(0)
            elif data['previous_observations'].get('records'):
                data['previous_observations']['records'].pop(0)
                data['previous_observations']['omitted_records']=data['previous_observations'].get('omitted_records',0)+1
            elif data['verified_files']:data['verified_files'].pop()
            elif data['station_names']:data['station_names'].pop()
            else:
                data['first_successful_table']=None
                encoded=json.dumps(data,ensure_ascii=False)
                break
            encoded=json.dumps(data,ensure_ascii=False)
        if len(encoded)>MAX_CONTEXT_CHARS:raise ValueError('session evidence budget exceeded')
        self.context_chars=len(encoded)
        return encoded

    def remember_targets(self):
        if self.store is None:return
        item={}
        if self.contract.allowed_stations:item['stations']=list(self.contract.allowed_stations)[:8]
        if self.contract.allowed_dates:item['dates']=list(self.contract.allowed_dates)[:8]
        if self.contract.handle:item['handles']=[self.contract.handle]
        memory=self.store.conversation
        if item and (not memory.requested_targets or memory.requested_targets[-1]!=item):
            memory.requested_targets=(memory.requested_targets+[item])[-2:]

    def initial_schemas(self, brain, query, all_schemas, prompt, budget):
        """Select capabilities before the real backend can attempt execution.

        Use the existing small discovery schema as a constrained result, rather
        than asking the executor to invent parameter names for unseen schemas.
        Chat-only adapters retain the explicit discovery protocol used in tests.
        """
        backend = getattr(brain, '_llm', None)
        if not callable(getattr(backend, 'create_chat_completion', None)):
            return [discovery_schema()]
        spec = discovery_schema()['function']
        # Exactly the function transport measured against JSON-schema: same
        # messages/catalogue/budget; the model must return the discovery call.
        function = dict(name=NAME, description=spec['description'].split('\n',1)[0],
                        parameters=spec['parameters'])
        response = backend.create_chat_completion(
            messages=self.discovery_messages(query),
            tools=[dict(type='function',function=function)],
            tool_choice=dict(type='function',function=dict(name=NAME)),
            temperature=0.0, max_tokens=256)
        choice = response['choices'][0]
        if choice.get('finish_reason') == 'length':
            raise ValueError('capability selection truncated')
        from agent_core import parse_tool_calls
        calls, _ = parse_tool_calls(choice['message'],debug=False)
        if len(calls)!=1 or calls[0].get('name')!=NAME:
            raise ValueError('exactly one plan_request discovery call required')
        arguments = calls[0]['arguments']
        if set(arguments)!={'action','work'}:
            raise ValueError('current action and registered work are required before execution')
        schemas, payload = self.select(arguments, all_schemas, prompt, budget)
        self.discovery_calls.append(dict(tool=NAME, args=arguments, ok=True,
                                         executed=False, result=payload,
                                         transport='forced_function'))
        print('[CAPABILITY SELECTION] ' + json.dumps(arguments, ensure_ascii=False), flush=True)
        return schemas

    def select(self, arguments, all_schemas, prompt, budget):
        if not isinstance(arguments,dict) or set(arguments) not in ({'tools','answer'},{'action','work'}):
            raise ValueError('action and registered work are required')
        modern='action' in arguments
        action=arguments.get('action',self.action)
        required=()
        if modern:
            if action not in ('execute','explain','plan'):raise ValueError('invalid action')
            work=arguments['work']
            if not isinstance(work,list) or len(work)>8:raise ValueError('invalid work list')
            if any(not isinstance(w,dict) or set(w)!={'tool','required'}
                   or not isinstance(w['tool'],str) or w['tool'] not in registry.CAPABILITIES
                   or type(w['required']) is not bool for w in work):
                raise ValueError('invalid registered work item')
            names=[w['tool'] for w in work]
            if len(names)!=len(set(names)):raise ValueError('duplicate work item')
            required=tuple(w['tool'] for w in work if w['required'])
            if action=='execute' and not required:raise ValueError('execution needs a requested result')
            if action!='execute' and required:raise ValueError('discussion cannot require execution')
            if self.action is not None and (action!=self.action or set(required)!=set(self.required_tools)):
                raise ValueError('schema discovery cannot change current request intent or requested work')
        else:
            names=arguments['tools']
            if (not isinstance(names,list) or len(names)>8 or any(not isinstance(n,str) or n not in registry.CAPABILITIES for n in names)
                    or arguments['answer'] not in ('facts','explanation','plan')):
                raise ValueError('invalid adapter capability selection')
        # Only helper availability is expanded. No independent output label can
        # introduce another goal such as a plot during a coordinate calculation.
        wanted=set(names) if action not in ('explain','plan') else set()
        blocked = []
        if wanted & {'get_statistics','plot_components','calculate_derived_math','calculate_baseline'}:
            wanted.add('calculate_derived_components')
        if self.contract.no_fetch:
            blocked = sorted(wanted & (set(NETWORK_TOOLS) | {'calculate_eej_index'}))
            wanted -= set(blocked)
        if modern and action=='execute' and not wanted:
            raise ValueError('no executable capability after request policy')
        selected = [copy.deepcopy(s) for s in all_schemas if s['function']['name'] in wanted]
        selected.append(discovery_schema(catalogue=False))
        if len(selected)>MAX_SCHEMAS or budget(prompt,selected)['est_tokens']>4000:
            raise ValueError('schema budget: request fewer capabilities')
        offered = [s['function']['name'] for s in selected if s['function']['name']!=NAME]
        changed = offered != self.offered
        if changed and self.revisions >= MAX_REVISIONS:
            raise ValueError('capability revision limit')
        self.offered = offered
        if modern:
            self.action=action
            self.required_tools=required
            self.outputs=result_kinds(required)
            self.contract.requested_outputs=self.outputs if action=='execute' else ()
            if action=='execute':
                self.contract.required_operations=tuple(dict.fromkeys((*self.contract.required_operations,*required)))
                self.contract.wants_plot |= 'chart' in self.outputs
                self.contract.wants_stats |= 'statistics' in self.outputs
        self.answer = ({'execute':'facts','explain':'explanation','plan':'plan'}[self.action]
                       if self.action is not None else arguments['answer'])
        self.revisions += int(changed)
        handles = self.store.names()[-12:] if self.store is not None else []
        bound = self.contract.handle
        if bound and self.store is not None and self.store.get(bound) is not None and bound not in handles:
            handles = [bound] + handles
        date_reference = next((h for h in (getattr(getattr(self.store,'conversation',None),'ground',[]) or [])
                               if len(h.split(':'))==3 and h.split(':')[2]==self.contract.date
                               and (not self.contract.station or h.split(':')[1]==self.contract.station)
                               and self.store.get(h) is not None),None)
        return selected,dict(ok=True,available=self.offered,blocked_by_download_policy=blocked,presentation=self.answer,
                             available_handles=handles,
                             resolved_reference=bound if bound in handles else None,
                             confirmed_date=self.contract.date,date_reference=date_reference,
                             source_access={'supermag_logon_configured':bool(
                                 os.environ.get('SUPERMAG_LOGON','').strip() if getattr(self.store,'supermag_logon',None) is None
                                 else self.store.supermag_logon)},
                             meaning='Capabilities only; original user request remains authoritative.')

    def add(self, name, all_schemas, prompt, budget):
        # A refused unoffered call may request its real schema, never execution.
        names=list(dict.fromkeys(self.offered+[name]))
        presentation = self.answer
        decision=(dict(action=self.action,work=[{'tool':n,'required':n in self.required_tools} for n in names]) if self.action is not None
                  else dict(tools=names,answer=presentation or 'facts'))
        schemas, result = self.select(decision,all_schemas,prompt,budget)
        self.answer = presentation  # schema availability does not determine answer intent
        return schemas, result

    def result(self):
        return dict(transport='native_capabilities', available=list(self.offered), presentation=self.answer,
                    action=self.action,outputs=list(self.outputs or ()),required_tools=list(self.required_tools or ()),
                    discovery_calls=copy.deepcopy(self.discovery_calls),session_context_chars=self.context_chars,
                    schema_revisions=self.revisions,
                    requirements_origin='explicit_api_and_bindings',
                    completeness='Requested output kinds plus explicit bindings checked against tool receipts; arbitrary prose requirements still need acceptance review.')
