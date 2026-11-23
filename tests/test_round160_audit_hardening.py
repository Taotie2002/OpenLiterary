"""Round 160: close audit gaps that bypassed production isolation/gates."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import src.test_golden_set as golden
from src.core.scheduler import TaskScheduler
from src.pipeline import run_final_gate
from src.rescue import write_qa_report


ROOT = Path(__file__).resolve().parent.parent
CHUNK = "ch01_chunk000"
CLEAN_BOOK = "# 第一章 起点\n\n他说：“你好。”然后[^1]。\n\n[^1]: 说明。\n"
AUDIT_PASS = (
    "# 转换完整性审计报告 (T1)\n\n"
    "- 全书覆盖率: 99.900%\n"
    "- 结论: ✅ 通过\n"
)


def _sha_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_json(path: Path, text: str, metadata: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "text": text,
        "metadata": metadata or {},
    }, ensure_ascii=False), encoding="utf-8")


class _FakeLLM:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def generate(self, prompt, model_name=None, extra_body=None, **params):
        self.calls.append({
            "prompt": prompt,
            "model_name": model_name,
            "extra_body": extra_body,
            "params": params,
        })
        return "直译稿"


class _FakeAgent:
    def __init__(self, output):
        self.output = output

    def process_chunk(self, *args, **kwargs):
        return self.output


class _FakeDb:
    def format_prompt_context(self, source_text: str = "") -> str:
        return "glossary"


class _FakeGoldenEvaluator:
    last_init: dict | None = None
    instance = None

    def __init__(self, db_path=None, literal_role=None):
        type(self).last_init = {"db_path": db_path, "literal_role": literal_role}
        type(self).instance = self
        self.llm = _FakeLLM()
        self.db = _FakeDb()
        self.ref_agent = _FakeAgent(None)
        self.rewriter_agent = _FakeAgent("润色稿")
        self.critic_agent = _FakeAgent({
            "scores": {"fluency": 8.0}, "_backend_path": "jev"})
        self.judge_agent = _FakeAgent({
            "decision": "PASS",
            "_backend_path": "jev",
            "_typesafe_verdict": {"confidence_source": "jev"},
        })

    def evaluate_style_collapse(self, source_text, translated_text):
        return {
            "style_collapse_rate": 0.1,
            "average_preservation": 0.9,
            "preservation_per_dimension": {"avg_sentence_length": 0.9},
        }


class _FakeChunker:
    def __init__(self, soft_limit=1000, hard_limit=2500):
        self.soft_limit = soft_limit
        self.hard_limit = hard_limit

    def split_markdown(self, text):
        return ["chunk one", "chunk two"]


class _FakeConfig:
    chunker = {"soft_limit": 1000, "hard_limit": 2500}
    style_guide = {"genre": "测试"}

    def get_task_role(self, task_name):
        return "literal_translator"

    def resolve_task_model(self, task_name):
        return "literal_translator", {"temperature": 0.1}


def _prepare_golden_env(tmp_path: Path, monkeypatch) -> Path:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    golden_dir = tmp_path / "input" / "golden"
    golden_dir.mkdir(parents=True)
    (golden_dir / "hyperion_5k.md").write_text("source text", encoding="utf-8")
    monkeypatch.setattr(golden, "__file__", str(src_dir / "test_golden_set.py"))
    monkeypatch.setattr(golden, "_config", _FakeConfig())
    monkeypatch.setattr(golden, "GoldenSetEvaluator", _FakeGoldenEvaluator)
    monkeypatch.setattr(golden, "SmartChunker", _FakeChunker)
    monkeypatch.setattr(golden, "get_role_model_name", lambda role: f"model:{role}")
    return src_dir


def _make_decision_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    try:
        con.execute("CREATE TABLE sentinel (value TEXT NOT NULL)")
        con.execute("INSERT INTO sentinel(value) VALUES ('production')")
        con.commit()
    finally:
        con.close()


class TestGoldenDecisionDbIsolation:
    def test_default_run_snapshots_production_db(self, tmp_path, monkeypatch):
        _prepare_golden_env(tmp_path, monkeypatch)
        production = tmp_path / "db" / "decision_db.sqlite"
        _make_decision_db(production)
        before = _sha_bytes(production.read_bytes())

        report = tmp_path / "golden.json"
        golden.run_golden_test(report_path=report)

        used = Path(_FakeGoldenEvaluator.last_init["db_path"])
        assert used != production
        assert "sagatrans_golden_db_" in str(used)
        assert not used.exists(), "temporary decision DB should be cleaned up"
        assert _sha_bytes(production.read_bytes()) == before
        summary = json.loads(report.read_text(encoding="utf-8"))["summary"]
        assert summary["decision_db_mode"] == "temporary_snapshot"

    def test_explicit_db_path_is_honored_without_resnapshot(self, tmp_path, monkeypatch):
        _prepare_golden_env(tmp_path, monkeypatch)
        explicit = tmp_path / "isolated" / "decision.sqlite"

        golden.run_golden_test(
            report_path=tmp_path / "explicit.json", db_path=explicit)

        assert Path(_FakeGoldenEvaluator.last_init["db_path"]) == explicit
        summary = json.loads(
            (tmp_path / "explicit.json").read_text(encoding="utf-8"))["summary"]
        assert summary["decision_db_mode"] == "explicit"

    def test_golden_commands_take_the_instance_lock(self):
        from src.main import _MUTATING_COMMANDS
        assert {"golden", "golden-gate"} <= _MUTATING_COMMANDS


def _mk_gate_project(tmp_path: Path, final_text: str, report: dict) -> None:
    (tmp_path / "db").mkdir()
    (tmp_path / "input").mkdir()
    out = tmp_path / "output"
    out.mkdir()
    sched = TaskScheduler(db_path=str(tmp_path / "db" / "workflow.db"))
    sched.conn.execute(
        "INSERT INTO chunk_tasks (chunk_id, chapter_id, text_content, state) "
        "VALUES (?, ?, ?, ?)",
        (CHUNK, "ch01", "source", "COMPLETED"),
    )
    sched.conn.commit()
    sched.conn.close()
    chapter = out / "ch01"
    chapter.mkdir()
    _write_json(chapter / f"{CHUNK}_final.json", final_text)
    (chapter / f"{CHUNK}_critic_report.json").write_text(
        json.dumps(report, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "input" / "_conversion_audit.md").write_text(
        AUDIT_PASS, encoding="utf-8")
    (out / "translated_full.md").write_text(final_text, encoding="utf-8")
    write_qa_report(tmp_path, out)


def _repair_payload() -> dict:
    return {
        "ok": True,
        "scanned": 1,
        "pending_chunks": [],
        "blocking_issues": [],
        "manifest_present": True,
        "manifest_current": True,
        "stale_manifest": [],
        "missing_sources": [],
        "malformed_finals": [],
    }


def _patch_clean_book_repair(monkeypatch) -> None:
    import src.book_repair as book_repair
    monkeypatch.setattr(
        book_repair, "verify_book_repairs", lambda **_kwargs: _repair_payload())


def _patch_gate_cfg(monkeypatch, **overrides) -> None:
    import src.pipeline as pipeline
    real = pipeline._config
    base = dict(real.get("pipeline.final_gate", {}) or {})
    base.update(overrides)

    class _CfgProxy:
        def get(self, key, default=None):
            if key == "pipeline.final_gate":
                return dict(base)
            return real.get(key, default)

        def __getattr__(self, name):
            return getattr(real, name)

    monkeypatch.setattr(pipeline, "_config", _CfgProxy())


class TestGateCriticEvidenceIsNotOptional:
    def test_min_calibrated_ratio_zero_does_not_skip_stale_evidence(
            self, tmp_path, monkeypatch):
        _mk_gate_project(tmp_path, CLEAN_BOOK, {
            "_backend_path": "jev",
            "_reaudit": {"final_sha256": "0" * 64},
        })
        _patch_clean_book_repair(monkeypatch)
        _patch_gate_cfg(monkeypatch, min_calibrated_ratio=0.0)

        result = run_final_gate(project_root=str(tmp_path))

        assert result["ok"] is False
        assert any("⑧ critic 证据与当前 final 不符" in item
                   for item in result["failures"]), result["failures"]

    def test_enforce_false_does_not_skip_stale_evidence(
            self, tmp_path, monkeypatch):
        _mk_gate_project(tmp_path, CLEAN_BOOK, {
            "_backend_path": "jev",
            "_reaudit": {"final_sha256": "0" * 64},
        })
        _patch_clean_book_repair(monkeypatch)
        _patch_gate_cfg(monkeypatch, enforce_calibrated_ratio=False)

        result = run_final_gate(project_root=str(tmp_path))

        assert result["ok"] is False
        assert any("⑧ critic 证据与当前 final 不符" in item
                   for item in result["failures"]), result["failures"]

    def test_min_calibrated_ratio_zero_still_requires_critic_report(
            self, tmp_path, monkeypatch):
        _mk_gate_project(tmp_path, CLEAN_BOOK, {
            "_backend_path": "jev",
            "_reaudit": {"final_sha256": "0" * 64},
        })
        (tmp_path / "output" / "ch01" / f"{CHUNK}_critic_report.json").unlink()
        _patch_clean_book_repair(monkeypatch)
        _patch_gate_cfg(monkeypatch, min_calibrated_ratio=0.0)

        result = run_final_gate(project_root=str(tmp_path))

        assert result["ok"] is False
        assert any("⑧ 校准审计缺少 critic_report" in item
                   for item in result["failures"]), result["failures"]

    def test_import_failure_makes_evidence_gate_red(self, tmp_path, monkeypatch):
        _mk_gate_project(tmp_path, CLEAN_BOOK, {
            "_backend_path": "jev",
            "_reaudit": {"final_sha256": "0" * 64},
        })
        _patch_clean_book_repair(monkeypatch)
        monkeypatch.setitem(sys.modules, "src.recalibrate", None)

        result = run_final_gate(project_root=str(tmp_path))

        assert result["ok"] is False
        assert any("⑧ critic 证据核验不可用" in item
                   for item in result["failures"]), result["failures"]


class TestGateBookLinkConfig:
    def test_unparseable_config_is_fail_closed(self, tmp_path, monkeypatch):
        _mk_gate_project(tmp_path, CLEAN_BOOK, {"_backend_path": "jev"})
        (tmp_path / "config.yaml").write_text("gate: [unterminated\n", encoding="utf-8")
        _patch_clean_book_repair(monkeypatch)

        result = run_final_gate(project_root=str(tmp_path))

        assert result["ok"] is False
        assert any(str(item).startswith("⑫ config.yaml 存在但")
                   for item in result["failures"]), result["failures"]
        assert (result["stats"].get("book_link") or {}).get("config_error")


class TestIntegratedSnapshotContract:
    def _load_builder(self):
        path = ROOT / "scripts" / "build_integrated.py"
        spec = importlib.util.spec_from_file_location("round160_builder", path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module

    def test_lazy_src_import_scanner_reports_unshimmed_modules(self):
        builder = self._load_builder()
        source = '''
_SRC_SUBMODULES = {"src.covered": ["thing"]}
for _mod, _attrs in {"src.second_table": ["thing"]}.items():
    pass

def good():
    from src.covered import thing
    return thing

def also_good():
    from src.second_table import thing
    return thing

def bad():
    from src.missing import other
    from src import absent
    return other, absent

from src.top_level_missing import ignored
'''
        uncovered = builder.find_uncovered_lazy_src_imports(source)
        assert {module for module, _line in uncovered} == {
            "src.missing", "src.absent"}


_MONOLITH_PROBE = r'''
import importlib.util
import json
import sys

src_spec_before = importlib.util.find_spec("src")
spec = importlib.util.spec_from_file_location("sagatrans_probe", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
resolved_key, _resolved_params = module._config.resolve_task_model("literal_translation")
print(json.dumps({
    "src_importable_at_start": src_spec_before is not None,
    "source": module._config_source,
    "batch_size": module._config.get("pipeline.batch_size"),
    "backtrack_mode": module._config.get("decision_engine.backtrack_mode"),
    "literal": module._config.models["literal_translator"]["model_name"],
    "secondary": module._config.models["secondary"]["model_name"],
    "resolved_key": resolved_key,
    "critic_evidence_callable": callable(
        getattr(module, "critic_evidence_state", None)),
}, ensure_ascii=False))
'''


class TestBuiltinConfigContract:
    def _env(self) -> dict:
        env = dict(os.environ)
        env["PYTHONPATH"] = ""
        for key in ("SAGATRANS__CONFIG_MODULE", "SAGATRANS__STRICT",
                    "SAGATRANS_ALLOW_BUILTIN"):
            env.pop(key, None)
        return env

    def test_standalone_import_refuses_mock_without_explicit_opt_in(self, tmp_path):
        monolith = ROOT / "src" / "translator_agent.py"
        env = self._env()
        proc = subprocess.run(
            [sys.executable, "-c", _MONOLITH_PROBE, str(monolith)],
            cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=120)
        assert proc.returncode != 0
        assert "拒绝用 builtin-mock" in proc.stderr

    def test_explicit_builtin_config_fixes_dotted_get_and_roles(self, tmp_path):
        monolith = ROOT / "src" / "translator_agent.py"
        env = self._env()
        env["SAGATRANS_ALLOW_BUILTIN"] = "1"
        proc = subprocess.run(
            [sys.executable, "-c", _MONOLITH_PROBE, str(monolith)],
            cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, proc.stderr
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert payload["src_importable_at_start"] is False
        assert payload["source"] == "builtin"
        assert payload["batch_size"] == 50
        assert payload["backtrack_mode"] == "deferred"
        assert "Qwen" in payload["literal"]
        assert payload["secondary"].lower().startswith("deepseek")
        assert payload["resolved_key"] == "literal_translator"
        assert payload["critic_evidence_callable"] is True
