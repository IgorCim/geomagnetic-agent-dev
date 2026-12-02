# Read-only diagnostic cell. No agent imports, model calls or extraction.
from pathlib import Path
from contextlib import nullcontext
import json
import zipfile

qa_zip_path = Path(globals().get("qa_evidence_zip", "/kaggle/working/geomag_qa_evidence_882ulpn1.zip"))
qa_run_path = Path(globals().get("qa_evidence_dir", "/kaggle/working/geomagnetic_dev_utg6uaoi/verification/paired_language_lxqez6fz"))
assert qa_zip_path.is_file() or (qa_run_path / "report.json").is_file(), "Не найдены ни ZIP, ни папка этого прогона."
qa_targets = {("original", "tool-05", "TOOL-05"), ("natural", "tool-18", "TOOL-18"), ("natural", "context-19", "CONTEXT-19")}

with (zipfile.ZipFile(qa_zip_path) if qa_zip_path.is_file() else nullcontext(None)) as qa_zip:
    def qa_read(name):
        data = qa_zip.read(name) if qa_zip else (qa_run_path / name).read_bytes()
        return json.loads(data.decode("utf-8-sig"))
    def qa_show(value):
        print(json.dumps(value, ensure_ascii=False, indent=2, default=str), flush=True)
    qa_report = qa_read("report.json")
    assert qa_report.get("source_snapshots", {}).get("candidate", {}).get("revision") == "8fba4cf76453526a762f9658ef16c817c50c89a0", "Это архив другого кандидата."
    for qa_job in qa_report.get("jobs", []):
        if qa_job.get("source") != "candidate":
            continue
        for qa_phase in qa_job.get("phases", []):
            for qa_turn in qa_phase.get("turns", []):
                if (qa_job.get("wording"), qa_phase.get("id"), qa_turn.get("id")) not in qa_targets:
                    continue
                print("\n=== ИТОГ:", qa_job["wording"], qa_turn["id"], "===", flush=True)
                qa_show({k: qa_turn.get(k) for k in ("prompt", "answer", "check")})
                for qa_engine in qa_turn.get("engine_results", []):
                    qa_result = qa_engine.get("result") or {}
                    qa_show({k: qa_result.get(k) for k in ("ok", "error", "stop_reason", "draft_text", "tool_calls", "request_plan")})
    qa_names = sorted(n for n in qa_zip.namelist() if n.startswith("model_calls/") and n.endswith(".json")) if qa_zip else sorted(p.relative_to(qa_run_path).as_posix() for p in (qa_run_path / "model_calls").glob("*.json"))
    qa_seen = set()
    for qa_name in qa_names:
        qa_call = qa_read(qa_name)
        qa_parts = qa_call.get("tag", "").split("/")
        if len(qa_parts) != 4 or qa_parts[0] != "candidate" or tuple(qa_parts[1:]) not in qa_targets:
            continue
        qa_request = qa_call.get("request", {})
        if qa_request.get("tool_choice"):
            continue  # selection stage is already visible in the main log
        print("\n=== СЫРОЙ ОТВЕТ:", qa_call["tag"], qa_name, "===", flush=True)
        if qa_call["tag"] not in qa_seen:
            qa_show({"actual_messages": qa_request.get("messages"), "temperature": qa_request.get("temperature"), "max_tokens": qa_request.get("max_tokens")})
            qa_seen.add(qa_call["tag"])
        else:
            qa_show({"tool_feedback": [m for m in qa_request.get("messages", []) if m.get("role") == "tool"]})
        qa_show(qa_call.get("response") or {"error": qa_call.get("error")})
print("\nКОНЕЦ. Скопируй вывод ячейки. Новых запросов к модели не было.", flush=True)
