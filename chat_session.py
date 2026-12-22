"""Bounded session facts and request checks, independent of model prose.

No network or model access. Facts enter only through successful tool results.
This is in-memory browser-session state, not a durable conversation database.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
import re
import math
import ast
from typing import Any

HANDLE = re.compile(r"\b(?:raw|derived|anomalies|anomaly|math|formula|sw|idx):[a-z0-9_-]+:\d{4}-\d{2}-\d{2}\b", re.I)
DATES = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
FRAME_ARGS = {"df_descriptor", "df1", "df2", "ground_df_descriptor", "solar_wind_df_descriptor", "solar_wind_handle"}
FETCH = {"fetch_observatory_data", "fetch_solar_wind", "fetch_geomagnetic_indices", "fetch_supermag_data"}
from request_policy import forbids_download, forbids_derivation, forbids_source_substitution
from request_planner import NON_STATION_CODES
EXCLUDE_CODES = NON_STATION_CODES
CALCULATION_TOOLS = {"calculate_derived_components", "calculate_baseline", "calculate_derived_math",
                     "evaluate_custom_formula", "apply_physics_formula", "detect_anomalies", "calculate_eej_index"}


def capture_calculation(entry: dict, name: str, payload: Any) -> None:
    """Preserve only known calculation-result fields, never model prose or credentials."""
    if name in {'calculate_mlt', 'group_stations_by_mlt', 'get_station_geomagnetic_coords'} and isinstance(payload, dict):
        keys = ('mlt_hours', 'mlt_hm', 'bins', 'stations_mlt', 'bin_hours', 'model',
                'geo_lat', 'geo_lon', 'geomag_lat', 'geomag_lon', 'partial', 'failed_stations', 'requested_stations')
        result = {k: payload[k] for k in keys if k in payload}
        arguments = entry.get('arguments') or {}
        result['station_code'] = arguments.get('station_code')
        result['timestamp'] = arguments.get('timestamp')
        entry['coordinate_result'] = result
    if name not in CALCULATION_TOOLS or not isinstance(payload, dict):
        return
    keys = ("metric", "component", "computed", "definitions", "baseline", "mode", "window", "night_hours",
            "n_samples", "n_finite", "unit", "baseline_value", "delta", "max_delta", "mean_delta", "peak_rate",
            "formula", "min", "max", "mean", "column", "n_flagged", "sigma_threshold", "result", "limitations")
    entry["calculation"] = {k: payload[k] for k in keys if k in payload}


def station_in(question: str) -> str | None:
    handles = HANDLE.findall(question)
    ground = [h.split(":")[1] for h in handles if h.lower().startswith(("raw:", "derived:"))]
    from request_planner import unquoted
    question = unquoted(question)
    prefixed = re.findall(r"\b(?:станц\w*|обсерватор\w*|station|загрузи|загрузить)\s+([a-z]{3,4})\b", question, re.I)
    codes = ground or [c.lower() for c in re.findall(r"\b[A-Z]{3,4}\b", question) + prefixed if c.upper() not in EXCLUDE_CODES]
    return codes[0] if len(set(codes)) == 1 else None


def explicit_chart_pairs(question: str) -> set[tuple[str, str]]:
    """Only expand an explicitly requested Cartesian product, never a date range."""
    if not re.search(r'для каждой[^.!?\n]*пар|each[^.!?\n]*pair', question, re.I):
        return set()
    match = re.search(r'(?:Загрузи|Загрузить|Load)\s+INTERMAGNET\s+([^.!?\n]+)', question, re.I)
    if not match:
        return set()
    clause = match[1]
    if re.search(r'\bс\s+\d{4}-|\bfrom\b|\.\.|\d{2}\s*[–—]\s*\d{4}', clause, re.I):
        return set()
    stations = {c.lower() for c in re.findall(r'\b[A-Z]{3}\b', clause) if c not in EXCLUDE_CODES}
    days = set(DATES.findall(clause))
    return {(s, d) for s in stations for d in days}


def chart_source_pairs(paths) -> set[tuple[str, str]]:
    """Canonical project source paths, not model-authored output filenames."""
    pairs = set()
    for path in paths:
        parts = str(path).replace('\\', '/').split('/')
        if len(parts) >= 3 and DATES.fullmatch(parts[1]) and parts[-1].lower().endswith('.html'):
            pairs.add((parts[0].lower(), parts[1]))
    return pairs


def component_identity(store: Any, handle: str, component: str) -> tuple | None:
    """Bind a reference to immutable input content, not a reusable slot name."""
    import hashlib
    import numpy as np
    import pandas as pd
    import geomag_math as gm
    frame = store.get(handle)
    canonical = store.aliases().get(handle.lower(), handle.lower())
    parts = canonical.split(':')
    if frame is None or len(parts) != 3 or 'timestamp' not in frame:
        return None
    series = gm.component_series(frame, component)
    if gm.is_error(series):return None
    values = np.asarray(series, dtype='<f8').copy()
    values[np.isnan(values)] = np.nan
    times = pd.to_datetime(frame['timestamp'], utc=True, errors='coerce').astype('int64').to_numpy(dtype='<i8')
    digest = hashlib.sha256(times.tobytes() + values.tobytes()).hexdigest()
    return (parts[1], parts[2], component.upper(), len(frame), digest)


@dataclass
class Request:
    query: str
    date: str | None = None
    fetch_date: str | None = None
    station: str | None = None
    handle: str | None = None
    no_fetch: bool = False
    clarification: str = ""
    wants_stats: bool = False
    wants_plot: bool = False
    target: str | None = None
    components: tuple[str, ...] = ()
    wants_derived: bool = False
    routine: bool = False
    wants_local_time: bool = False
    calculation_tools: tuple[str, ...] = ()
    requested_metric: str | None = None
    baseline_mode: str | None = None
    observed_baselines: dict = field(default_factory=dict)
    baseline_inputs: dict = field(default_factory=dict)
    waived_methods: tuple[str, ...] = ()
    requested_formula: str | None = None
    baseline_hours: tuple[int, int] | None = None
    no_derive: bool = False
    required_operations: tuple[str, ...] = ()
    produced_handles: set[str] = field(default_factory=set)
    no_source_substitution: bool = False

    intent: dict | None = None
    requirements_origin: str = "legacy"
    allowed_stations: tuple[str, ...] = ()
    allowed_dates: tuple[str, ...] = ()
    utc_instant: str | None = None
    requested_outputs: tuple[str, ...] = ()  # native result contract; legacy default is unchanged

    def apply_intent(self, intent: dict) -> None:
        """Apply a validated semantic decision; keep explicit prohibitions/handles."""
        self.intent = intent
        self.no_fetch = self.no_fetch or intent.get('reuse_only', False)
        self.station = intent['stations'][0] if len(intent['stations']) == 1 else None
        self.date = self.fetch_date = intent['dates'][0] if len(intent['dates']) == 1 else None
        if intent['mode'] in ('explain', 'plan', 'clarify'):
            self.wants_stats = self.wants_plot = self.wants_derived = self.wants_local_time = False
            self.calculation_tools = self.required_operations = ()
            self.target = None
            self.requested_metric = self.requested_formula = None
            self.routine = False
        else:
            selected = set(intent.get('required_operations', intent['tools']))
            self.wants_plot = bool(selected & {'plot_components','plot_comparison','plot_overlay','plot_space_weather_comparison'})
            self.wants_stats = 'get_statistics' in selected
            self.wants_local_time = 'calculate_local_time' in selected
            self.required_operations = tuple(intent.get('required_operations', intent['tools']))
            self.calculation_tools = tuple(t for t in self.required_operations if t in CALCULATION_TOOLS)
            self.wants_derived = self.wants_derived and 'calculate_derived_components' in selected
            if intent['mode'] == 'analyze':self.routine = False
            if len(intent['dates']) > 1:self.target = None
        if intent['mode'] == 'clarify':self.clarification = intent['question']

    def should_use_facts(self, log: list[dict]) -> bool:
        if self.intent and self.intent['mode'] in ('analyze','explain','plan'):return False
        interpretation = re.search(r"проанализ|объясн|интерпрет|почему|\b(?:interpret|explain|analy[sz])", self.query, re.I)
        if interpretation:return False
        if self.routine or self.calculation_tools or self.required_operations:
            return True
        return any(
            e.get("tool") in CALCULATION_TOOLS or e.get("tool") == "get_statistics" for e in log)

    def observe_result(self, name: str, args: dict, payload: Any, store: Any = None) -> None:
        # Only a successful computation from a bound input establishes lineage.
        # Existing same-day slots and model claims are not evidence of provenance.
        if name in CALCULATION_TOOLS and isinstance(payload, dict) and not payload.get('error'):
            source = str(args.get('df_descriptor') or '').lower()
            produced = payload.get('frame_handle')
            if self.handle and source in {self.handle, *self.produced_handles} and isinstance(produced, str):
                self.produced_handles.add(produced.lower())
        if name == "calculate_baseline" and isinstance(payload, dict) and not payload.get("error") and payload.get("baseline") is not None:
            key = (str(args.get("df_descriptor", "")).lower(), str(args.get("component") or "H").upper())
            # Every confirmed value remains valid for this input and component.
            # The request tool budget is below 32, so no valid observation from
            # this request can be evicted by ordinary execution.
            values = self.observed_baselines.setdefault(key, [])
            if payload["baseline"] not in values:
                values.append(payload["baseline"])
            if store is not None:
                self.baseline_inputs[(key, float(payload['baseline']))] = component_identity(store, key[0], key[1])

    def bound_statistics_args(self, store: Any) -> dict | None:
        """Resolve only a simple complete request against existing tables.

        Execution still goes through get_statistics. No network, new frame,
        model-generated argument, or stored answer is used here.
        """
        if (not self.routine or not self.wants_stats or not self.components
                or self.wants_plot or self.wants_derived or self.clarification or self.calculation_tools):
            return None
        if len(set(DATES.findall(self.query))) > 1:
            return None
        if re.search(r"\b\d{1,2}:\d{2}|час|минут|интервал|окн|фильтр|после|перед|между|услов|округл|знак|точност|precision|round|digits|decimal|экспорт|сохран|обнов|\b(?:csv|json|fetch|download)\b", self.query, re.I):
            return None
        if re.search(r"\b(?:загрузи|загрузить|скачай|скачать)\b", self.query, re.I):
            return None
        candidates = [self.handle] if self.handle else [self.target]
        if not self.handle and self.station and self.date:
            candidates.extend((f"raw:{self.station}:{self.date}", f"derived:{self.station}:{self.date}"))
        for handle in dict.fromkeys(h for h in candidates if h):
            if store.get(handle) is None:
                continue
            args = {"df_descriptor": handle, "components": list(self.components)}
            if self.check_call("get_statistics", args, store) is None:
                return args
        return None

    def check_call(self, name: str, args: dict, store: Any) -> str | None:
        if self.requirements_origin == 'explicit_api_and_bindings':
            stations = set(self.allowed_stations)
            supplied = [args.get('station_code'), args.get('equatorial_station'), args.get('reference_station')]
            codes = args.get('stations') or []
            supplied += [codes] if isinstance(codes,str) else list(codes)
            if stations and any(str(code).lower() not in stations for code in supplied if code):
                return 'Станция не относится к явно указанным целям текущего запроса.'
            for key in FRAME_ARGS:
                handle = args.get(key)
                if not isinstance(handle,str):continue
                canonical = store.aliases().get(handle.lower(),handle.lower())
                parts = canonical.split(':')
                if len(parts)==3 and parts[0] in {'raw','derived','math','formula','anomaly','anomalies'}:
                    if stations and parts[1] not in stations:
                        return 'Таблица другой станции не относится к текущему запросу.'
                if self.allowed_dates:
                    frame = store.get(canonical)
                    if frame is not None and 'timestamp' in frame:
                        import pandas as pd
                        actual = pd.to_datetime(frame['timestamp'],utc=True,errors='coerce').dropna()
                        if len(actual) and (actual.min().strftime('%Y-%m-%d') < min(self.allowed_dates)
                                            or actual.max().strftime('%Y-%m-%d') > max(self.allowed_dates)):
                            return 'Временное покрытие таблицы выходит за указанный пользователем период.'
            supplied_days = [str(args[key])[:10] for key in ('start_date','end_date','date','timestamp') if args.get(key)]
            if self.allowed_dates and any(day < min(self.allowed_dates) or day > max(self.allowed_dates) for day in supplied_days):
                return 'Дата инструмента выходит за указанный пользователем период.'
            if self.utc_instant and args.get('timestamp') and name in {'calculate_mlt','calculate_local_time','group_stations_by_mlt'}:
                import pandas as pd
                if pd.to_datetime(args['timestamp'],utc=True,errors='coerce') != pd.Timestamp(self.utc_instant):
                    return 'Используй указанный пользователем момент UTC.'
        # These composite handlers download measurements internally. A ban
        # applies to effects, not just to tools whose names start with fetch.
        if self.no_fetch and name in {'calculate_eej_index', 'process_matrix_batch'}:
            return 'Этот составной инструмент самостоятельно загружает данные; текущий запрос запрещает загрузку.'
        if self.no_fetch and name == 'plot_overlay':
            codes=args.get('stations') or []
            if isinstance(codes,str):codes=[codes]
            days=args.get('dates') or ([args['date']] if args.get('date') else [])
            if isinstance(days,str):days=[days]
            absent=[f'raw:{str(code).lower()}:{day}' for code in codes for day in days
                    if store.get(f'raw:{str(code).lower()}:{day}') is None]
            if absent:return 'unknown_frame: нет готовых таблиц ' + ', '.join(absent) + '; автоматическая загрузка запрещена.'
        if self.intent:
            if self.intent['mode'] in ('explain','plan','clarify'):
                return 'Текущий запрос требует только объяснения/плана без исполнения инструментов.'
            if name == 'apply_physics_formula' and self.intent['metrics'] and args.get('metric') not in self.intent['metrics']:
                return 'Используй физическую метрику текущего плана; не подменяй её другой.'
            days = set(self.intent['dates'])
            stations = set(self.intent['stations'])
            composite={'calculate_eej_index','plot_overlay','fetch_many'}
            if name in composite:
                codes=([args.get('equatorial_station'),args.get('reference_station')] if name=='calculate_eej_index'
                       else args.get('stations', []))
                if isinstance(codes,str):codes=[codes]
                if stations and any(str(code).lower() not in stations for code in codes if code):
                    return 'Станция составного инструмента не относится к текущему запросу.'
                supplied=args.get('dates') or [args.get('start_date') or args.get('date')]
                if isinstance(supplied,str):supplied=[supplied]
                supplied=[str(day)[:10] for day in supplied if day]
                end=str(args.get('end_date') or (supplied[0] if supplied else ''))[:10]
                if days and supplied:
                    outside=(any(day not in days for day in supplied+[end]) if self.intent['date_scope']=='days' else
                             any(day < min(days) or day > max(days) for day in supplied+[end]))
                    if outside:return 'Дата составного инструмента не относится к текущему запросу.'
                    if name in {'calculate_eej_index','fetch_many'} and self.intent['date_scope']=='days' and end != supplied[0]:
                        return 'Для отдельных дат получи отдельные суточные таблицы, не общий период.'
            if name in FETCH and days:
                start = str(args.get('start_date',''))[:10]
                end = str(args.get('end_date', start))[:10]
                if self.intent['date_scope'] == 'days':
                    if start not in days or end != start:
                        return 'Для отдельных дат получи отдельные суточные таблицы, не общий период.'
                elif start < min(days) or end > max(days):
                    return 'Запрошен другой временной период.'
            if name == 'fetch_observatory_data' and stations and str(args.get('station_code','')).lower() not in stations:
                return 'Станция не относится к текущему запросу.'
            for key in FRAME_ARGS:
                handle = args.get(key)
                frame = store.get(handle) if isinstance(handle,str) else None
                if frame is None:continue
                canonical = store.aliases().get(str(handle).lower(), str(handle).lower())
                if stations and canonical.startswith(('raw:','derived:','math:','anomaly:','anomalies:','formula:')) and canonical.split(':')[1] not in stations:
                    return 'Таблица другой станции не относится к текущему запросу.'
                if 'timestamp' in frame and days:
                    import pandas as pd
                    actual = set(pd.to_datetime(frame['timestamp'],utc=True,errors='coerce').dropna().dt.strftime('%Y-%m-%d'))
                    if self.intent['date_scope'] == 'days' and (len(actual) != 1 or not actual <= days):
                        return 'date_scope_mismatch: нужна одна из запрошенных суточных таблиц; проверь фактическое покрытие и число строк.'
                    if self.intent['date_scope'] == 'range' and any(d < min(days) or d > max(days) for d in actual):
                        return 'date_scope_mismatch: фактическое покрытие выходит за запрошенный период.'
        if name == 'plot_overlay' and len(set(re.findall(r'\b[XYZHDIF]\b', self.query))) > 1:
            return ('plot_overlay сравнивает одну компоненту разных станций. '
                    'Для нескольких компонентов одной таблицы используй plot_components: '
                    'layout=overlay для общей шкалы или layout=stacked для отдельных панелей.')
        if name == 'export_project':
            expected = explicit_chart_pairs(self.query)
            if expected:
                import project_store as ps
                project = store.workspace.resolve(args.get('name'))
                if project and args.get('folders'):
                    root = ps.project_dir(project, store.workspace.root)
                    mapping, error = ps._resolve_export_folders(root, args['folders'], args.get('folder_layout', 'auto'))
                    if not error:
                        actual = chart_source_pairs(p.relative_to(root).as_posix() for _, _, p in mapping)
                        absent = sorted(expected - actual)
                        if absent:
                            return (f'В выбранных графиках отсутствуют запрошенные пары станция-дата: {absent}. '
                                    'Получи данные и отдельные графики этих пар, затем включи их фактические пути в экспорт. '
                                    'Повтор файла другого дня не заменяет отсутствующий график.')
            # Literal destination names are user constraints, including on retries.
            # Do not let a failed custom export silently become a default export.
            requested_folders = set(re.findall(
                r'\b(?:папк[ауеи]|folder)\s+["«“\']([^"»”\']+)["»”\']',
                self.query, re.I))
            if requested_folders:
                folders = args.get('folders')
                top_level = bool(re.search(r'верхнего\s+уровня|top[- ]level', self.query, re.I))
                present = isinstance(folders, dict) and all(any(
                    key == wanted or key.startswith(wanted + '/')
                    or (not top_level and wanted in key.split('/'))
                    for key in folders if isinstance(key, str)) for wanted in requested_folders)
                if not present:
                    return (f'Сохрани запрошенные папки в folders: {sorted(requested_folders)!r}. '
                            'После ошибки нельзя заменять пользовательскую структуру обычным экспортом. '
                            'Используй фактические project_chart_paths из результатов построения графиков.')
            from request_bindings import unquoted_folder_prefixes, folder_has_prefix
            prefixes=unquoted_folder_prefixes(self.query)
            if prefixes:
                folders=args.get('folders')
                if not isinstance(folders,dict) or any(not any(folder_has_prefix(key,wanted)
                        for key in folders if isinstance(key,str)) for wanted in prefixes):
                    return 'Сохрани буквальное написание имён папок из текущего запроса: '+repr(sorted(prefixes))+'. Регистр букв имеет значение; передай нужную структуру в folders.'
        if self.no_derive and name == 'calculate_derived_components':
            return 'Повторный расчёт компонентов запрещён текущим запросом; используй готовую таблицу.'
        if name == "evaluate_custom_formula" and self.requested_formula:
            try:
                expected = ast.dump(ast.parse(self.requested_formula, mode="eval"))
                actual = ast.dump(ast.parse(str(args.get("formula") or ""), mode="eval"))
            except SyntaxError:
                expected, actual = self.requested_formula.strip(), str(args.get("formula") or "").strip()
            if expected != actual:
                return "Используй выражение текущего запроса; не подменяй его формулой предыдущей реплики."
        if name == "calculate_baseline" and self.baseline_hours is not None:
            hours = args.get("night_hours", [0, 4])
            if not isinstance(hours, (list, tuple)) or tuple(hours) != self.baseline_hours:
                return f"Запрошено UTC-окно night_hours={list(self.baseline_hours)}."
        if name in {"calculate_derived_math", "apply_physics_formula"} and self.requested_metric:
            actual = str(args.get("metric") or "").lower()
            aliases = {"ssc_flag": "detect_ssc"}
            if aliases.get(actual, actual) != aliases.get(self.requested_metric, self.requested_metric):
                return f"Запрошена metric={self.requested_metric}; передана metric={actual}."
        if name == "calculate_baseline" and self.baseline_mode and str(args.get("mode") or "night").lower() != self.baseline_mode:
            return f"Запрошен baseline mode={self.baseline_mode}."
        if (name == "calculate_derived_math" and str(args.get("metric")).lower() == "anomaly"
                and "calculate_baseline" in self.calculation_tools):
            key = (str(args.get("df_descriptor", "")).lower(), str(args.get("component") or "H").upper())
            identity = component_identity(store, key[0], key[1])
            baselines = []
            for source, values in self.observed_baselines.items():
                for value in values:
                    saved = self.baseline_inputs.get((source, float(value)))
                    # A derived slot is equivalent only for this exact component
                    # and timestamps. Same station/date alone never establishes it.
                    if (source == key and (saved is None or saved == identity)) or (identity is not None and saved == identity):
                        baselines.append(value)
            try:
                actual = float(args.get("baseline_value"))
                matches = math.isfinite(actual) and any(
                    math.isclose(actual, float(value), rel_tol=1e-12, abs_tol=1e-12)
                    for value in baselines)
            except (TypeError, ValueError):
                matches = False
            if not matches:
                return "Сначала получи baseline для этой таблицы/компоненты в текущем запросе и передай его точное значение в baseline_value."
        if self.wants_local_time and name == "calculate_local_time":
            requested = re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", self.query)
            if requested and str(args.get("timestamp")) != requested.group():
                return "Используй точный UTC timestamp текущего запроса."
            if self.station and str(args.get("station_code", "")).lower() != self.station:
                return "Используй станцию текущего запроса."
        if name == "get_statistics" and self.components:
            actual = args.get("components")
            expected = {c.casefold() for c in self.components}
            if (not isinstance(actual, list) or not actual
                    or any(not isinstance(c, str) or c.strip().casefold() not in expected for c in actual)):
                return (f"Для текущей статистики нужны components={list(self.components)!r}. "
                        f"Передано components={actual!r}. Используй запрошенные компоненты, а не компоненты прошлых реплик.")
        if self.no_fetch and name in FETCH | {'fetch_many'}:
            return "Запрошено использование прежних данных без повторной загрузки."
        if self.no_source_substitution and self.handle and name in FETCH:
            source = self.handle.split(':')[1]
            allowed = ('fetch_solar_wind' if source == 'omni' else
                       'fetch_geomagnetic_indices' if source == 'kyoto' else
                       'fetch_supermag_data' if source == 'supermag' else 'fetch_observatory_data')
            if name != allowed:
                return 'Запрещена подмена источника текущего запроса; сообщи ограничение исходных данных.'
        fetch_date = self.fetch_date or self.date
        if fetch_date and name in FETCH:
            for key in ("start_date", "end_date"):
                if args.get(key) and str(args[key])[:10] != fetch_date:
                    return f"Дата запроса {fetch_date}; инструмент получил {key}={args[key]}."
        if self.station and name == "fetch_observatory_data" and str(args.get("station_code", "")).lower() != self.station:
            return f"Запрошена станция {self.station.upper()}, а не {args.get('station_code')}."
        for key in FRAME_ARGS:
            handle = args.get(key)
            if not isinstance(handle, str):
                continue
            canonical = store.aliases().get(handle.lower(), handle.lower())
            match = HANDLE.fullmatch(canonical)
            if not match:
                continue
            family, source, day = canonical.split(":")
            if store.get(canonical) is None:
                raw_sibling = f"raw:{source}:{day}"
                if family != "derived" or store.get(raw_sibling) is None:
                    return f"unknown_frame: таблица {canonical} отсутствует. Сначала получи данные нужного источника; подмена другой таблицей запрещена."
            if self.target and self.target.startswith(("idx:", "sw:")) and key == "df_descriptor":
                if canonical.split(":")[:2] != self.target.split(":")[:2]:
                    return f"Запрошен источник таблицы {self.target}; передан {canonical}."
            if self.date and day != self.date:
                return f"Запрошена дата {self.date}; передан handle {canonical}."
            if self.station and family in {"raw", "derived", "anomalies"} and source != self.station:
                return f"Запрошена станция {self.station}; передан handle {canonical}."
            if self.handle and key == "df_descriptor" and canonical not in {self.handle, *self.produced_handles}:
                return f"Используй явный handle {self.handle}; подмена на {canonical} не разрешена."
        return None

    def missing(self, log: list[dict], store: Any) -> list[str]:
        missing = []
        validation = 'validation' in self.requested_outputs and any(
            e.get('tool') == 'evaluate_custom_formula' and e.get('executed') is True
            and (e.get('ok') or e.get('error') in {'formula_parse_error','formula_eval_error'}) for e in log)
        expected = explicit_chart_pairs(self.query)
        exports = [e['export_result'] for e in log if e.get('ok') and e.get('export_result')]
        if expected and exports:
            absent = expected - chart_source_pairs(exports[-1].get('source_files', {}).values())
            if absent:
                missing.append(f'включить в архив графики запрошенных пар: {sorted(absent)}')
        for tool in self.required_operations:
            if tool in self.waived_methods or (validation and tool=='evaluate_custom_formula'):continue
            if tool not in self.calculation_tools and not any(e.get('ok') and e.get('tool') == tool
                    and not (e.get('coordinate_result') or {}).get('partial') for e in log):
                missing.append(f'выполнить {tool} и получить фактический результат')
        for metric in (self.intent or {}).get('required_metrics', []):
            if not any(e.get('ok') and (e.get('calculation') or {}).get('metric')==metric for e in log):
                missing.append(f'вычислить запрошенную физическую метрику {metric}')
        for tool in self.calculation_tools:
            if self.requirements_origin == 'explicit_api_and_bindings' and tool not in self.required_operations:
                continue  # binding constraints are not automatically requested outcomes
            if tool in self.waived_methods or (validation and tool=='evaluate_custom_formula'):continue
            if not any(e.get("ok") and e.get("tool") == tool and e.get("calculation") for e in log):
                missing.append(f"выполнить {tool} и получить фактический результат")
        if self.wants_local_time and not any(e.get("ok") and e.get("tool") == "calculate_local_time" for e in log):
            missing.append("вычислить местное среднее солнечное время инструментом calculate_local_time")
        if self.target and store.get(self.target) is None:
            missing.append(f"получить таблицу {self.target}")
        if self.wants_derived:
            raw = self.target or self.handle
            derived = "derived:" + raw.split(":", 1)[1] if raw and raw.startswith(("raw:", "derived:")) else None
            frame = store.get(derived) if derived else None
            if frame is None or not {"H", "D", "I"} <= set(frame.columns):
                missing.append("рассчитать H/D/I в соответствующей derived-таблице")
        stats = [e for e in log if e.get("ok") and e.get("tool") == "get_statistics" and e.get("statistics")]
        if self.requested_formula and 'FORMULA' in self.components:
            stats = [e for e in stats if set(e.get('resolved_handles', [])) & self.produced_handles]
        if self.wants_stats:
            done = {c.casefold() for e in stats for c in e["statistics"]}
            if not stats or (self.components and not set(c.casefold() for c in self.components) <= done):
                missing.append("получить статистику через get_statistics, components="
                               + (repr(list(self.components)) if self.components else "запрошенные компоненты"))
        # One station's successful statistics cannot fulfill a request for
        # several stations/days. Count the actual bound input, never model prose.
        if self.wants_stats and self.intent and self.intent.get('date_scope') == 'days':
            stations, days = self.intent.get('stations', []), self.intent.get('dates', [])
            # Independent lists do not establish a Cartesian product. In a
            # request "IRT on day A, BOU on day B", never invent two more pairs.
            targets = ([(s, d) for s in stations for d in days] if len(stations) == 1 or len(days) == 1 else
                       [(s, None) for s in stations] + [(None, d) for d in days])
            for station, day in targets:
                bound = [e for e in stats if any(
                    len(parts := source.get('handle', '').split(':')) == 3
                    and (station is None or parts[1] == station) and (day is None or parts[2] == day)
                    for source in e.get('input_provenance', []))]
                done = {c.casefold() for e in bound for c in e['statistics']}
                if not bound or (self.components and not set(c.casefold() for c in self.components) <= done):
                    target = (station.upper() if station else 'запрошенных станций') + (' за ' + day if day else ' за запрошенные даты')
                    missing.append(f'получить статистику {target} для запрошенных компонент')
        if self.wants_plot and not any(e.get("ok") and e.get("plot") and Path(e["plot"]).is_file() for e in log):
            missing.append("построить запрошенный график")
        # Availability of helpers is not proof of the requested result. These
        # are output types from the one native selection, not lexical guesses.
        successful = [e for e in log if e.get('ok') and e.get('tool') != 'plan_request']
        for output in self.requested_outputs:
            if output in {'statistics', 'chart'}:
                continue  # detailed statistics and actual-file checks above
            if output == 'table':
                present = any(store.get(h) is not None and len(store.get(h)) > 0 for e in successful
                              for h in [e.get('frame_handle'), *(e.get('frame_handles') or [])] if h)
            elif output == 'archive':
                import zipfile
                present = any(Path(r.get('path', '')).is_file() and zipfile.is_zipfile(r['path']) for r in exports)
            elif output == 'calculation':
                present = any(e.get('calculation') or e.get('coordinate_result')
                              or e.get('tool') == 'calculate_local_time' for e in successful)
            elif output == 'project':
                present = any(e.get('tool') in {'create_project','list_projects','create_task_matrix','process_matrix_batch'}
                              for e in successful)
            elif output == 'validation':
                # A refusal is a check result only when a real handler checked
                # the submitted expression. Routing/policy/transport errors are not.
                present = validation
            else:
                continue  # text is presentation, never evidence of computation
            if not present:
                missing.append('получить запрошенный результат: ' + output)
        return missing

    def facts(self, log: list[dict], store: Any) -> str:
        lines = ["Подтверждённые результаты:"]
        seen_statistics = set()
        handles = list(dict.fromkeys([self.target, self.handle] + [e.get("frame_handle") for e in log if e.get("ok")]
                                     + [h for e in log if e.get("ok") for h in e.get("frame_handles", [])]
                                     + [h for e in log if e.get("ok") for h in e.get("resolved_handles", [])]))
        for handle in handles:
            if handle and store.get(handle) is not None:
                frame = store.get(handle)
                lines.append(f"- `{handle}`: {len(frame)} строк.")
                attrs = frame.attrs or {}
                for key, label in (("source", "Источник"), ("dataset", "Dataset"), ("datasets", "Datasets"),
                                   ("publication_states", "Типы публикации"), ("publication_state", "Тип публикации"),
                                   ("note", "Метаданные")):
                    if attrs.get(key) is not None:
                        lines.append(f"  {label}: {attrs[key]}.")
                if handle.startswith("raw:") and not (attrs.get("publication_states") or attrs.get("publication_state")):
                    lines.append("  Тип публикации: не подтверждён метаданными таблицы.")
                if "timestamp" in frame and len(frame):
                    lines.append(f"  Временное покрытие: {frame['timestamp'].min()} … {frame['timestamp'].max()}; время загрузчиков — UTC.")
                if handle.startswith("sw:omni:"):
                    lines.append("  Единицы OMNI: Bx/By/Bz — nT; V — km/s; Np — cm^-3; T — K. By/Bz — GSM; Bx общий для GSE/GSM.")
                elif handle.startswith("idx:kyoto:"):
                    lines.append("  Dst — nT, исходный шаг 1 час; Kp — безразмерный, исходный шаг 3 часа; часовая таблица не означает часовые измерения Kp.")
        for entry in log:
            if not entry.get("ok"):
                continue
            if self.requirements_origin=='explicit_api_and_bindings' and entry.get('tool')=='plan_request':
                continue  # making tools available is not a scientific result
            specialised = any(entry.get(key) for key in ('statistics','calculation','coordinate_result','plot','export_result'))
            if entry.get('note') and (entry.get('tool') in self.required_operations
                    or (self.requirements_origin=='explicit_api_and_bindings' and not specialised)):
                lines.append(f"- {entry['tool']}: {entry['note']}")
            batch = entry.get('batch_result') or {}
            for outcome in ('failed','refused'):
                for item in batch.get(outcome, []):
                    reason = item.get('error') or item.get('reason') or 'не получено'
                    lines.append(f"- Не получено: {item.get('station')} {item.get('date')}: {reason}.")
            coordinate = entry.get('coordinate_result')
            if coordinate:
                if 'mlt_hours' in coordinate:
                    lines.append(f"- MLT {coordinate.get('station_code')}: {coordinate['mlt_hours']} h; "
                                 f"UTC: {coordinate.get('timestamp')}; модель: {coordinate.get('model')}.")
                elif 'stations_mlt' in coordinate:
                    lines.append(f"- Секторы MLT, ширина {coordinate.get('bin_hours')} h; UTC: {coordinate.get('timestamp')}; модель: {coordinate.get('model')}.")
                    for item in coordinate['stations_mlt']:
                        code, value = item.get('code'), item.get('mlt_hours')
                        bins = [key for key, members in (coordinate.get('bins') or {}).items() if code in members]
                        lines.append(f"  {code}: {value} h; сектор: {', '.join(bins)}.")
                else:
                    lines.append(f"- Координаты {coordinate.get('station_code')}: {coordinate}.")
                for failure in coordinate.get('failed_stations',[]):
                    lines.append(f"  Не обработана станция {failure.get('station_code')}: {failure.get('error')}; {failure.get('message')}.")
            exported = entry.get('export_result')
            if exported:
                if exported.get('index_sort_by'):
                    lines.append('Порядок строк в индексе ZIP: ' + ' → '.join(exported['index_sort_by']) + '.')
                members = list((exported.get('source_files') or {}).keys())
                lines.append(f"- ZIP: `{exported.get('filename')}`; файлы внутри архива:")
                lines.extend(f"  - `{member}`" for member in members[:30])
                if len(members) > 30:
                    lines.append(f"  Ещё {len(members) - 30} файлов; полный список в export_manifest.json.")
            calculation = entry.get("calculation")
            if calculation:
                lines.append(f"- {entry['tool']}:")
                for key, value in calculation.items():
                    lines.append(f"  {key}: {value}.")
            if entry.get("local_time"):
                result = entry["local_time"]
                lines.append(f"- Местное среднее солнечное время: {result['lt_hm']}; дата и время: {result['local_mean_solar_datetime']}; "
                             f"географическая долгота: {result['longitude']}°; модель: {result['model']}. "
                             "Это не гражданский часовой пояс и не истинное солнечное время; поправка уравнения времени не применяется.")
            for component, values in (entry.get("statistics") or {}).items():
                key = (tuple(entry.get("resolved_handles", [])), component, repr(sorted(values.items())))
                if key in seen_statistics:
                    continue
                seen_statistics.add(key)
                facts = ", ".join(f"{label}: {values[k]}" for k, label in (
                    ("min", "минимум"), ("max", "максимум"), ("mean", "среднее"),
                    ("median", "медиана"), ("std", "стандартное отклонение"),
                    ("count", "число значений"), ("missing", "пропуски")) if k in values)
                sources = ', '.join(source.get('handle', '') for source in entry.get('input_provenance', []) if source.get('handle'))
                identity = f'; таблица: {sources}' if sources else ''
                lines.append(f"- {component}: {facts}; единицы: {values.get('unit') or 'не указаны'}{identity}.")
            if entry.get("plot") and Path(entry["plot"]).is_file():
                lines.append(f"- График: `{Path(entry['plot']).name}`.")
        return "\n".join(lines) if len(lines) > 1 else "Подтверждённых результатов для этого запроса нет."


@dataclass
class SessionMemory:
    # Anchors are bounded separately: old prose is not used to reconstruct them.
    ground: list[str] = field(default_factory=list)
    recent: list[str] = field(default_factory=list)
    last_good: str | None = None
    first_data: str | None = None
    last_stats: bool = False
    last_plot: bool = False
    last_inputs: list[str] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    requested_targets: list[dict] = field(default_factory=list)
    file_results: list[dict] = field(default_factory=list)

    def remember_request(self, question: str, aliases: dict | None = None) -> None:
        """Retain grounded user targets, separately from any obtained evidence.

        A failed calculation does not erase the date the user just supplied.
        No prose, credentials, model-invented target or availability claim is saved.
        """
        from request_planner import unquoted, explicit_dates, mentioned_stations
        text=unquoted(question)
        handles=list(dict.fromkeys(h.lower() for h in HANDLE.findall(text)))[:4]
        stations={c.lower() for c in re.findall(r'\b[A-Z]{3}\b',text) if c not in EXCLUDE_CODES}
        stations|=mentioned_stations(text,aliases)
        stations|={h.split(':')[1] for h in handles if h.startswith(('raw:','derived:')) and len(h.split(':')[1])==3}
        try:dates=sorted(explicit_dates(text))[:8]
        except ValueError:dates=[]
        item={}
        if dates:item['dates']=dates
        if stations:item['stations']=sorted(stations)[:8]
        if handles:item['handles']=handles
        if item and (not self.requested_targets or self.requested_targets[-1]!=item):
            self.requested_targets=(self.requested_targets+[item])[-2:]

    def request_context(self) -> str:
        if not self.requested_targets:return ''
        import json
        selected=list(self.requested_targets)
        while True:
            data={'user_requested_targets_not_observations':selected,
                  'omitted_requests':len(self.requested_targets)-len(selected)}
            text=json.dumps(data,ensure_ascii=False,separators=(',',':'))
            if len(text)<=600:return text+'\n'
            selected=selected[1:]

    def record(self, log: list[dict], store: Any) -> None:
        self.remember_files(log,store)
        from research_context import merge
        self.evidence = merge(self.evidence, log)
        if any(e.get("ok") for e in log):
            self.last_stats = any(e.get("ok") and e.get("statistics") for e in log)
            self.last_plot = any(e.get("ok") and e.get("plot") for e in log)
        for entry in log:
            if not entry.get("ok"):
                continue
            declared = [entry.get("frame_handle")] + list(entry.get("frame_handles") or [])
            produced = list(dict.fromkeys(h for h in declared if isinstance(h,str) and store.get(h) is not None))
            inputs = [h for h in entry.get("resolved_handles", []) if store.get(h) is not None]
            for handle in inputs:
                self.touch(handle)
            for handle in produced:
                if self.first_data is None:
                    self.first_data = handle
                if (entry.get("tool") in {"fetch_observatory_data", "fetch_many"}
                        and handle.startswith("raw:") and handle not in self.ground):
                    if len(self.ground) < 128:
                        self.ground.append(handle)
                self.touch(handle)
            if produced or inputs:
                self.last_inputs = (produced or inputs)[-12:]

    def remember_files(self, log: list[dict], store: Any) -> None:
        """Preserve complete paths from actual tool results, never assistant prose."""
        import hashlib
        for entry in log:
            if not entry.get('ok'):continue
            exported=entry.get('export_result') or {}
            path=entry.get('plot') or exported.get('path')
            if not isinstance(path,str):continue
            try:
                if not Path(path).is_file():continue
                digest=hashlib.sha256(Path(path).read_bytes()).hexdigest()
            except OSError:continue
            row={'kind':'plot' if entry.get('plot') else 'archive','path':str(Path(path).resolve()),
                 'sha256':digest,
                 'inputs':list(entry.get('resolved_handles') or [])}
            if any(store.get(h) is None for h in row['inputs']):continue
            row['input_sha256']={h:hashlib.sha256(store.get(h).to_csv(index=False).encode()).hexdigest() for h in row['inputs']}
            self.file_results=[r for r in self.file_results if r['path']!=row['path']][-11:]+[row]

    def file_context(self, store: Any, max_chars=1100) -> list[dict]:
        import hashlib,json
        valid=[]
        for row in reversed(self.file_results):
            path=Path(row['path'])
            try:
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:continue
            except OSError:continue
            if any(store.get(h) is None or hashlib.sha256(store.get(h).to_csv(index=False).encode()).hexdigest()!=sha
                   for h,sha in row.get('input_sha256',{}).items()):continue
            visible={k:row[k] for k in ('kind','path','inputs')}
            candidate=valid+[visible]
            if len(json.dumps(candidate,ensure_ascii=False))>max_chars:continue
            valid=candidate
        return valid  # entries are included whole; no broken path fragments

    def touch(self, handle: str) -> None:
        self.last_good = handle
        self.recent = [h for h in self.recent if h != handle][-11:] + [handle]

    @staticmethod
    def summary_requested(question: str) -> bool:
        q = question.lower()
        assets = bool(re.search(r"станц|дат|файл|результат|handle|files|dates|results", q))
        summary = bool(re.search(r"сводк|\bsummary\b", q))
        enumerate_session = (bool(re.search(r"перечисл|подведи\s+итог|\blist\b", q))
                             and bool(re.search(r"использован|разговор|диалог|контекст|подтверд", q)))
        return assets and (summary or enumerate_session)

    def prepare(self, question: str, store: Any, intent: dict | None = None) -> Request:
        q = question.lower()
        request = Request(question)
        placeholders = list(dict.fromkeys(re.findall(r"\{[A-Z][A-Z0-9_]*\}", question)))
        if placeholders:
            request.clarification = ("В запросе остались незаполненные поля: " + ", ".join(placeholders)
                                     + ". Укажите реальные имена, handle или параметры. Данные и станции по догадке не выбираю; инструменты не вызывались.")
            return request
        if intent and intent.get('status') == 'ok' and intent['mode'] in ('explain','plan','clarify'):
            request.apply_intent(intent)
            return request
        explicit = list(dict.fromkeys(h.lower() for h in HANDLE.findall(question)))
        days = list(dict.fromkeys(DATES.findall(question)))
        station = station_in(question)
        first = bool(re.search(r"перв\w*\s+(?:день|дн[яюе]|дат\w*)|first\s+day", q))
        same = bool(re.search(r"тех\s+же\s+данн|того\s+же\s+дня|(?:той|этой)\s+же\s+таблиц|same\s+(?:day|data|table)", q))
        correct = bool(re.search(r"корректн\w*\s+handle|правильн\w*\s+handle", q))
        if first and not days:
            candidates = ([h for h in self.ground if h.split(":")[1] == station]
                          if station else ([self.first_data] if self.first_data else []))
            candidates = [h for h in candidates[:1] if store.get(h) is not None]
            if not candidates:
                request.clarification = "Не могу подтвердить первый день по результатам этой сессии. Укажите дату YYYY-MM-DD и станцию."
                return request
            anchor = candidates[0]
            days = [anchor.split(":")[2]]
            if station:
                request.station = station
            request.query += f"\nПодтверждённая дата первого дня: {days[0]}; исходная таблица {anchor}."
        elif same and not days and self.last_good:
            if len(self.last_inputs) > 1 and not explicit:
                request.clarification = "Предыдущая операция использовала несколько таблиц. Уточните станцию и дату для продолжения."
                return request
            explicit = explicit or [self.last_good]
            request.query += f"\nПодтверждённая таблица предыдущей успешной операции: {self.last_good}."
        elif correct and not explicit:
            if len(self.last_inputs) > 1:
                request.clarification = "Есть несколько таблиц предыдущей успешной операции. Уточните нужную станцию и дату."
                return request
            if self.last_good and store.get(self.last_good) is not None:
                explicit = [self.last_good]
                request.query += f"\nПоследний подтверждённый handle: {self.last_good}."
            else:
                request.clarification = "Успешной таблицы в этой сессии нет. Укажите станцию и дату нужных измерений."
                return request
        # A single explicit table is a binding reference, not a hint to guess a sibling.
        if len(explicit) == 1:
            request.handle = explicit[0]
            if store.get(request.handle) is None:
                request.clarification = f"unknown_frame: таблица `{request.handle}` отсутствует в этой сессии. Подмена и загрузка другого набора не выполнены."
                return request
            days = days or [request.handle.split(":")[2]]
            if request.handle.startswith(("raw:", "derived:")):
                station = request.handle.split(":")[1]
        if len(days) == 1:
            try:
                date.fromisoformat(days[0])
                request.fetch_date = days[0]
                # Two-day comparisons deliberately retain both independent dates.
                if not re.search(r"два\s+дня|двух\s+дн|two\s+days|plot_comparison", q):
                    request.date = days[0]
            except ValueError:
                request.clarification = "Укажите существующую дату YYYY-MM-DD."
                return request
        request.station = request.station or station
        request.no_fetch = forbids_download(q)
        request.no_source_substitution = forbids_source_substitution(q)
        outlier_text = re.sub(r'(?:а\s+)?не\s+поиск\s+выбросов|не\s+ищи\s+выбросы', '', q)
        outliers = bool(re.search(r'выброс|detect_anomalies|sigma_threshold|\boutliers?\b', outlier_text))
        request.wants_stats = bool(re.search(r"статист|медиан|\bget_statistics\b|\bstatistics\b|\bmedian\b", q)) and not outliers
        request.wants_plot = bool(re.search(r"постро|построй|график|сопостав|сравн|наложи|\bplot_overlay\b|\bcompar|\bplot\b|\bchart\b", q))
        if same and not (request.wants_stats or request.wants_plot) and re.search(r"\b[XYZFHDI]\b", question):
            request.wants_stats = request.wants_stats or self.last_stats
            request.wants_plot = request.wants_plot or self.last_plot
            request.query += ("\nПолучи статистику." if request.wants_stats else "") + (" Построй график." if request.wants_plot else "")
        stats_start = re.search(r"статист\w*|медиан\w*|\bget_statistics\b|\bstatistics\b|\bmedian\b", question, re.I)
        stats_text = question[stats_start.end():] if stats_start else question
        stats_text = re.split(r"постро|график|\bplot\b", stats_text, maxsplit=1, flags=re.I)[0]
        request.components = tuple(dict.fromkeys(re.findall(r"\b(?:FORMULA|Dst|Kp|[XYZFHDI])\b", stats_text, re.I))) if request.wants_stats else ()
        request.components = tuple(c.upper() if c.casefold() == 'formula' else c for c in request.components)
        request.no_derive = forbids_derivation(q)
        request.wants_derived = bool(re.search(r"\bh\s*[/,]\s*d\s*[/,]\s*i\b", q)) and not request.wants_stats and not request.no_derive
        action_text = re.sub(r"не\s+(?:рассчитывай|вычисляй|считай|применяй|вызывай|используй)\b", "", q)
        computing = bool(re.search(r"рассчита|вычисл|посчита|получи|найди|определ|примени|вызови|выполни|через|\b(?:calculate|compute|evaluate|apply|find|call|run)\b", action_text))
        required = [name for name in sorted(CALCULATION_TOOLS) if (computing or q.lstrip().startswith(name)) and re.search(r"\b" + name + r"\b", q)
                    and not re.search(r"не\s+(?:вызывай|используй|применяй|рассчитывай)\s+" + name + r"\b", q)]
        if computing and re.search(r"\bbaseline\b|базов\w*\s+лини", q) and not required:
            required.append("calculate_baseline")
        if request.wants_derived and "calculate_derived_components" not in required:
            required.append("calculate_derived_components")
        if request.no_derive:
            required = [name for name in required if name != 'calculate_derived_components']
        if outliers and 'detect_anomalies' not in required:
            required.append('detect_anomalies')
        operations = []
        for name, pattern in (
            ('export_project', r'экспортируй|экспортировать'),
            ('list_projects', r'перечисли.*проект|список.*проект'),
            ('get_noaa_space_weather_context', r'получи.*noaa'),
            ('get_iswa_forecast', r'получи.*прогноз.*iswa'),
            ('group_stations_by_mlt', r'сгруппируй.*mlt'),
            ('plot_overlay', r'\bplot_overlay\b'),
        ):
            if (computing and name in q) or re.search(pattern, q):
                forbidden = re.search(r'не\s+(?:вызывай|используй)\s+' + name + r'|' + name + r'\s+не\s+вызывай', q)
                if name == 'export_project' and re.search(r'не\s+экспортир', q):
                    forbidden = True
                if not forbidden:
                    operations.append(name)
        request.required_operations = tuple(operations)
        metric = re.search(r"\bmetric\s*=\s*['\"]?([a-z_]+)", q)
        if metric:
            request.requested_metric = metric[1]
        baseline_mode = re.search(r"\bmode\s*=\s*(night|full)\b", q)
        if baseline_mode:
            request.baseline_mode = baseline_mode[1]
        request.calculation_tools = tuple(required)
        formula = re.search(r"выражение\s+(.+?)\s+для\s+(?:raw|derived|formula|math):", question, re.I)
        if formula:
            request.requested_formula = formula[1].strip().strip('`')
        hours = re.search(r"night_hours\s*=\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]", q)
        if hours:
            request.baseline_hours = (int(hours[1]), int(hours[2]))
        fetch_asked = bool(re.search(r"загруз|скача|получ[иь]\w*|\bfetch\b|\bload\b", q))
        if fetch_asked and request.fetch_date and not request.handle:
            if re.search(r"\bomni\b|солнечн\w*\s+вет", q):
                request.target = f"sw:omni:{request.fetch_date}"
            elif re.search(r"\bkyoto\b|\bdst\b|\bkp\b", q):
                request.target = f"idx:kyoto:{request.fetch_date}"
            elif station:
                request.target = f"raw:{station}:{request.fetch_date}"
        request.routine = bool(request.target or request.wants_stats or request.wants_plot) and not re.search(
            r"проанализ|объясн|почему|\b(?:ssc|gic|burton|proxy|epsilon|formula)\b|формул|метрик|аномал|размах|производн|mlt|налож", q)
        request.wants_local_time = bool(re.search(r"calculate_local_time|(?:местн\w*\s+солнечн|солнечн\w*\s+врем)|mean\s+solar\s+time", q))
        if request.wants_local_time:
            request.routine = True
        if request.calculation_tools or request.wants_derived:
            request.routine = True
        if request.wants_stats and request.components:
            request.query += (f"\nПараметры статистики текущего запроса: components={list(request.components)!r}. "
                              "Не переноси компоненты предыдущих реплик в этот вызов get_statistics.")
        return request

    def context(self) -> str:
        return (self.request_context()+"Подтверждённое состояние сессии (не заменяет вызов статистики):\n"
                + "Первая успешная таблица: " + str(self.first_data or "не задана") + ". "
                + "Первые успешные наземные загрузки в порядке получения: " + ", ".join(self.ground[:12])
                + ". Последние использованные таблицы: " + ", ".join(self.recent) + ".\n"
                + self.evidence_context())

    def evidence_context(self) -> str:
        if not self.evidence:return ''
        from research_context import render
        return render(self.evidence,max_chars=1100,with_notes=False)

    def summary(self, store: Any, saved: list[dict]) -> str:
        lines = ["Сводка по фактическому состоянию этой сессии:"]
        for handle in store.names():
            lines.append(f"- Таблица `{handle}`: {len(store.get(handle))} строк.")
        for item in saved:
            path = Path(item["path"])
            lines.append(f"- Файл `{path.name}`: " + ("существует" if path.is_file() else "отсутствует на диске") + ".")
        if len(lines) == 1:
            lines.append("Подтверждённых таблиц и графиков нет.")
        lines.append("Это реестр доступных таблиц и зарегистрированных файлов; он не является полным архивом текста разговора или научной проверкой содержимого.")
        return "\n".join(lines)
