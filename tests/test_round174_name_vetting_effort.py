"""Round 174: name-vetting must honor task_routing effort/max_tokens.

Production evidence (at diagnosis time): 74 ``name_vetting`` calls used max_tokens=4000 and
effort=None, all ended with finish_reason=length and reasoning-only output.
Healthy tasks in the same ledger carried effort="none".  The vetting helper
passed only extra_body, bypassing resolve_task_model(), so config effort was
silently omitted.
"""
from __future__ import annotations

import json


class _FakeConfig:
    def get_task_role(self, task_name: str) -> str:
        assert task_name == "name_vetting"
        return "literal_translator"

    def resolve_task_model(self, task_name: str):
        assert task_name == "name_vetting"
        return "literal_translator", {
            "temperature": 0.0,
            "max_tokens": 4000,
            "effort": "none",
            "extra_body": {},
        }


class _FakeClient:
    def __init__(self):
        self.calls = []

    def generate(self, prompt: str, model_name: str, **kwargs) -> str:
        self.calls.append({"prompt": prompt, "model_name": model_name, **kwargs})
        return json.dumps({
            "results": [{
                "from": "玛丽安",
                "to": "玛莉安",
                "is_name_drift": True,
            }]
        }, ensure_ascii=False)


def _patch_route(monkeypatch):
    import src.config as config_mod
    import src.utils.llm_adapter as adapter_mod

    client = _FakeClient()
    monkeypatch.setattr(config_mod, "config", _FakeConfig())
    monkeypatch.setattr(adapter_mod, "get_llm_client", lambda role: client)
    monkeypatch.setattr(adapter_mod, "get_role_model_name", lambda role: "Qwen-Test")
    return client


def test_name_vetting_passes_effort_and_task_params(tmp_path, monkeypatch):
    from src.consistency import _vet_name_drift_candidates

    client = _patch_route(monkeypatch)
    approved = _vet_name_drift_candidates(
        {"玛丽安": {"to": "玛莉安", "count": 3, "contexts": ["玛丽安笑了"],
                   "entity": "玛莉安", "sources": ["Marian"]}},
        {"llm_vetting": True},
        tmp_path / "cache.json",
    )

    assert approved == {"玛丽安": "玛莉安"}
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model_name"] == "Qwen-Test"
    assert call["effort"] == "none"
    assert call["max_tokens"] == 4000
    assert call["temperature"] == 0.0
    assert call["extra_body"] == {}


def test_name_vetting_failure_diagnostic_includes_route(tmp_path, monkeypatch, capsys):
    from src.consistency import _vet_name_drift_candidates

    import src.config as config_mod
    import src.utils.llm_adapter as adapter_mod

    class _BrokenClient:
        def generate(self, *args, **kwargs):
            raise RuntimeError("reasoning-only")

    monkeypatch.setattr(config_mod, "config", _FakeConfig())
    monkeypatch.setattr(adapter_mod, "get_llm_client", lambda role: _BrokenClient())
    monkeypatch.setattr(adapter_mod, "get_role_model_name", lambda role: "Qwen-Test")

    approved = _vet_name_drift_candidates(
        {"玛丽安": {"to": "玛莉安", "count": 3, "contexts": [],
                   "entity": "玛莉安", "sources": ["Marian"]}},
        {"llm_vetting": True},
        tmp_path / "cache.json",
    )

    assert approved == {}
    err = capsys.readouterr().err
    assert "role=literal_translator" in err
    assert "model=Qwen-Test" in err
    assert "effort=none" in err
    assert "max_tokens=4000" in err
