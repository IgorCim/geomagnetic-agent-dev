"""Run repository tests in a disposable checkout, preserving demo artifacts.

Usage: python -B tools/verify_offline.py
This does not load a model or run tests marked ``network``.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = root / "verification" / stamp
    output.mkdir(parents=True, exist_ok=True)
    files = sorted(root.glob("*.py")) + sorted((root / "tests").glob("*.py"))
    files += [root / "pytest.ini"]
    # The replay-runner tests read the same checked-in prompt documents as Kaggle.
    files += [root / name for name in [
        'tools/run_chat_acceptance.py', 'tools/kaggle_chat_acceptance.py', 'docs/LONG_CHAT.md',
        'tools/probe_causal_executor.py', 'tools/audit_request_layers.py',
        'tools/probe_native_selection_transport.py', 'tools/recover_selection_inputs.py',
        'tools/probe_fresh_selection_transport.py', 'tests/fixtures/native_selection_schema_5d662d2.json',
        'tools/probe_executor_envelope.py', 'tests/fixtures/executor_envelope_v1.json',
        'tools/probe_request_boundary.py', 'tools/print_candidate_failure_details.py',
        'tools/run_native_acceptance.py', 'cases/long_prompts/video_1.md',
        'tools/paired_language_cases.py', 'tools/paired_language_worker.py', 'tools/run_paired_language_review.py',
        'tests/fixtures/paired_language_v1.json', 'tests/fixtures/testing_md_triplets_v2.json',
        'tools/testing_md_cases.py', 'tools/reassess_paired_review.py', 'docs/TESTING.md',
        'tools/run_full_evidence.py', 'tools/run_request_planner_review.py', 'tools/probe_request_planner.py',
        'tools/run_dual_stage_review.py', 'tools/run_language_acceptance.py', 'tools/probe_request_grounding.py', 'tools/probe_request_scope.py', 'tools/probe_request_flow.py', 'tools/probe_planner_state.py', 'tools/probe_request_runtime.py',
        'tests/fixtures/request_planner_v1_replies.json', 'tests/fixtures/request_planner_v2_replies.json',
        'tests/fixtures/planner_grounding_ab8aa2a.json', 'tests/fixtures/request_scope_previous_probe.json', 'tests/fixtures/request_scope_v2_previous.json', 'tests/fixtures/request_scope_v3_previous.json', 'tests/fixtures/request_scope_v3_pass.json', 'tests/fixtures/request_flow_failure.json', 'tests/fixtures/planner_prompt_freeze.json', 'tests/fixtures/planner_state_live.json', 'tests/fixtures/planner_holdout_20261130.json', 'tests/fixtures/legacy_download_guard.json', 'tests/fixtures/planner_required_failure_1e716a1.json', 'tests/fixtures/dual_stage_5e46603.json',
        'tools/check_review_grammar.py', 'tests/fixtures/review_schema_3168e77.json',
        'tests/fixtures/station_registry_snapshot.json',
        'docs/qa/SCIENTIFIC_ADVISOR_CASES.json', 'docs/evidence/scientific_advisor_before.txt',
        'tools/run_prompt_diagnostics.py', 'tools/kaggle_prompt_diagnostics.py',
        'tools/kaggle_prompt_diagnostics_remaining.py',
        'tools/run_focused_review.py', 'tools/kaggle_focused_review.py',
        'docs/qa/ready_tool_cases.json', 'docs/qa/TOOL_RUNBOOK.md',
        'docs/qa/FORMULA_RUNBOOK.md', 'docs/qa/inventory.json',
    ]]
    hashes = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    versions = {}
    for name in ("gradio", "pytest", "numpy", "pandas", "plotly", "requests", "pyarrow", "llama-cpp-python"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    env = os.environ.copy()
    env.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", GRADIO_ANALYTICS_ENABLED="False", GEOMAG_REQUEST_FLOW="legacy")
    # A developer credential must not leak into a test request or its output.
    env.pop("SUPERMAG_LOGON", None)
    command = [sys.executable, "-B", "-m", "pytest", "-q", "-m", "not network and not live_model", "-p", "offline_test_guard", "-p", "no:cacheprovider", f"--junitxml={output / 'pytest.xml'}"]
    with tempfile.TemporaryDirectory(prefix="geomag_verify_") as directory:
        checkout = Path(directory)
        for source in files:
            destination = checkout / source.relative_to(root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        # Explicit recorded input for coordinate unit tests, not a live-source PASS.
        # Only the disposable cache timestamp is current; provenance retains the
        # original retrieval time. The real project's cache is never overwritten.
        fixture = json.loads((checkout/'tests/fixtures/station_registry_snapshot.json').read_text(encoding='utf-8'))
        (checkout/'cache').mkdir(exist_ok=True)
        (checkout/'cache/_stations.json').write_text(json.dumps(
            {'fetched_at':time.time(), 'stations':fixture['stations']}), encoding='utf-8')
        # Pin checks need historical script bytes, not a .git directory in the
        # disposable copy. Export exactly the immutable blobs named by launchers.
        pinned_hashes = {}
        for name in ('tools/kaggle_prompt_diagnostics.py', 'tools/kaggle_prompt_diagnostics_remaining.py'):
            tree = ast.parse((root / name).read_text(encoding='utf-8'))
            assignment = next(n for n in tree.body if isinstance(n, ast.Assign)
                              and any(isinstance(t, ast.Name) and t.id == 'qa_files' for t in n.targets))
            for commit, script, expected in ast.literal_eval(assignment.value):
                blob = subprocess.check_output(['git', 'show', f'{commit}:tools/{script}'], cwd=root)
                digest = hashlib.sha256(blob).hexdigest()
                if digest != expected:
                    raise RuntimeError(f'Pinned QA script hash mismatch: {commit}:tools/{script}')
                destination = checkout / 'tests' / 'qa_pins' / commit / script
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(blob)
                pinned_hashes[f'{commit}:tools/{script}'] = digest
        # Historical worker integration uses the exact accepted Git tree; its
        # model is explicitly a fixture, never a live-Qwen acceptance claim.
        baseline_revision = '9a9e21193cbdf9403e6526003effa17ff7b370a6'
        baseline_archive = subprocess.check_output(['git', 'archive', '--format=tar', baseline_revision], cwd=root)
        baseline_pin = checkout/'tests/qa_pins/paired_baseline.tar'
        baseline_pin.parent.mkdir(parents=True, exist_ok=True)
        baseline_pin.write_bytes(baseline_archive)
        native_archive = subprocess.check_output(['git', 'archive', '--format=tar', '9526cbffc2a368d657216af89f13345b239c9488'], cwd=root)
        (checkout/'tests/qa_pins/paired_native.tar').write_bytes(native_archive)
        print(f"Evidence: {output}", flush=True)
        print(f"Disposable checkout: {checkout}", flush=True)
        with (output / "pytest.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=checkout, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            returncode = process.wait()
    changed = [name for name, digest in hashes.items() if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest]
    report = {"time_utc": stamp, "revision": revision, "source_sha256": hashes, "pinned_qa_sha256": pinned_hashes, "versions": versions, "python": sys.version, "command": command, "exit_code": returncode, "original_files_changed_during_test": changed, "station_registry_fixture": {"source":"tests/fixtures/station_registry_snapshot.json", "retrieved_at_utc":fixture['original_fetched_at_utc'], "rows":len(fixture['stations'])}, "network_guard":"External DNS and socket connections blocked in pytest; loopback allowed.", "flow_test_policy": "Legacy compatibility fixtures run with legacy; native integration tests explicitly select native.", "scope": "Offline pytest in a disposable source copy using a recorded station catalogue. Does not verify real LLM, browser rendering or current service availability."}
    (output / "run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return returncode or (1 if changed else 0)


if __name__ == "__main__":
    raise SystemExit(main())
