"""Round 162: hybrid entity-question triage.

The per-entity primitive is mechanically "canonical/variant appears in the
literary translation".  Round 110 already overrode every positive hit to
``noul=1.0`` after the paid LLM call.  Hybrid mode performs that deterministic
check first, skips LLM questions for positive hits, and keeps LLM adjudication
only for the small set of misses.  Decision semantics stay equivalent while
the dominant source of System One question/token inflation is removed.
"""
from __future__ import annotations

import pytest

from src.config import config as _config
from src.judges.primitives import (
    PER_ENTITY_KEY_PREFIX,
    build_entity_question_key_map,
    build_per_entity_questions,
    triage_entity_presence,
)
from src.judges.typesafe_spec import ChoiceAnswer, NoulAnswer, ScoreAnswer
from src.judges.verdict import synthesize_verdict


REGISTRY = {
    "Paul": {"canonical": "保罗", "variants": []},
    "Jessica": {"canonical": "杰西卡", "variants": []},
    "Great Erg": {"canonical": "大厄格", "variants": []},
}
FLAT_REGISTRY = {name: info["canonical"] for name, info in REGISTRY.items()}
LIT = "保罗和杰西卡走进沙漠，提起了大沙海。远处还有一段足够长的中文叙述。"
SOURCE = "Paul and Jessica crossed the desert toward the Great Erg."


def _answers(questions, *, absent_noul: float = 0.0) -> dict:
    out = {}
    for qid, question in questions.items():
        if qid.startswith(PER_ENTITY_KEY_PREFIX):
            out[qid] = NoulAnswer(absent_noul)
        elif qid == "entity_consistency":
            out[qid] = NoulAnswer(0.2)
        elif qid == "voice_drift":
            out[qid] = ChoiceAnswer(
                "none", {"none": 0.95, "subtle": 0.03, "severe": 0.02}, 0.95
            )
        elif qid == "register_match":
            out[qid] = ChoiceAnswer(
                "match", {"under": 0.02, "match": 0.96, "over": 0.02}, 0.96
            )
        elif question.get("type") == "score":
            out[qid] = ScoreAnswer(
                score=8.5,
                probabilities={i: (0.8 if i == 8 else 0.025) for i in range(9)},
                confidence=0.8,
            )
        else:
            out[qid] = NoulAnswer(0.0)
    return out


class _CapturingBackend:
    timeout = 30.0

    def __init__(self, absent_noul: float = 0.0):
        self.absent_noul = absent_noul
        self.questions = {}

    def evaluate(self, state, questions, timeout=None):
        self.questions = dict(questions)
        return _answers(questions, absent_noul=self.absent_noul)


class TestConfigAndKeyStability:
    def test_default_mode_is_hybrid(self, monkeypatch):
        monkeypatch.setitem(_config._data.setdefault("typesafe", {}),
                            "entity_question_mode", "hybrid")
        assert _config.typesafe_entity_question_mode == "hybrid"

    def test_unknown_mode_falls_back_to_hybrid(self, monkeypatch):
        monkeypatch.setitem(_config._data.setdefault("typesafe", {}),
                            "entity_question_mode", "typo")
        assert _config.typesafe_entity_question_mode == "hybrid"

    def test_subset_keeps_full_registry_collision_suffix(self):
        registry = {
            "Mr. Lomax": {"canonical": "乔治·洛马克斯", "variants": []},
            "Mr__Lomax": {"canonical": "另一个洛马克斯", "variants": []},
        }
        full = build_per_entity_questions(registry)
        subset = build_per_entity_questions(
            registry, only_source_names={"Mr__Lomax"}
        )
        assert len(full) == 2
        assert list(subset) == [PER_ENTITY_KEY_PREFIX + "Mr__Lomax_2"]
        assert build_entity_question_key_map(registry)["Mr__Lomax"].endswith("_2")


class TestTriage:
    def test_present_entities_are_local_and_misses_remain(self):
        local, absent, stats = triage_entity_presence(REGISTRY, LIT)
        assert stats == {"total": 3, "present": 2, "absent": 1}
        assert set(absent) == {"Great Erg"}
        assert set(local) == {
            PER_ENTITY_KEY_PREFIX + "Paul",
            PER_ENTITY_KEY_PREFIX + "Jessica",
        }
        assert all(ans.noul == 1.0 and ans.confidence == 1.0 for ans in local.values())

    def test_variant_counts_as_present(self):
        registry = {"Lomax": {"canonical": "乔治·洛马克斯先生", "variants": ["洛马克斯"]}}
        local, absent, stats = triage_entity_presence(registry, "洛马克斯走过来。")
        assert stats["present"] == 1
        assert not absent
        assert len(local) == 1

    def test_per_entity_aggregate_wins_over_compound_uncertain_zone(self):
        """chunk074 regression: compound 0.70 in zone must not mask aggregate 0.92."""
        answers = _answers({
            "voice_drift": {"type": "choice"},
            "register_match": {"type": "choice"},
            "entity_consistency": {"type": "noul"},
            "literal_residue": {"type": "noul"},
            "semantic_loss": {"type": "noul"},
            "style_compliance_score": {"type": "score"},
            PER_ENTITY_KEY_PREFIX + "A": {"type": "noul"},
            PER_ENTITY_KEY_PREFIX + "B": {"type": "noul"},
        })
        answers["entity_consistency"] = NoulAnswer(0.70)
        answers[PER_ENTITY_KEY_PREFIX + "A"] = NoulAnswer(1.0)
        answers[PER_ENTITY_KEY_PREFIX + "B"] = NoulAnswer(0.08)
        verdict = synthesize_verdict(
            answers,
            lit_text=LIT,
            raw_text=LIT,
            entity_registry_full={
                "A": {"canonical": "甲", "variants": []},
                "B": {"canonical": "乙", "variants": []},
            },
            confidence_source="jev",
        )
        assert verdict.decision == "REJECT"
        assert "entity_consistency" not in verdict.skipped_dimensions
        assert any("实体一致性违反" in reason for reason in verdict.reject_reasons)


class TestCriticHybridIntegration:
    def _run(self, monkeypatch, mode: str):
        from src.agents.critic_agent import CriticAgent

        monkeypatch.setitem(_config._data.setdefault("typesafe", {}),
                            "entity_question_mode", mode)
        backend = _CapturingBackend(absent_noul=1.0 if mode == "llm" else 0.0)
        monkeypatch.setattr("src.judges.get_backend", lambda: backend)
        critic = CriticAgent.__new__(CriticAgent)
        critic.llm = None
        critic.role = "critic_scoring"
        report = critic.process_chunk(
            "ch_test_chunk000",
            source_text=SOURCE,
            raw_trans=LIT,
            lit_trans=LIT,
            style_guide={},
            entity_registry=FLAT_REGISTRY,
            entity_variants={name: [] for name in REGISTRY},
        )
        return report, backend

    def test_hybrid_skips_present_questions_and_keeps_absent_gate(self, monkeypatch):
        report, backend = self._run(monkeypatch, "hybrid")
        per_qids = [q for q in backend.questions if q.startswith(PER_ENTITY_KEY_PREFIX)]
        assert per_qids == [PER_ENTITY_KEY_PREFIX + "Great_Erg"]
        assert len(backend.questions) == 7  # 6 base + one ambiguous miss
        assert report["_typesafe_verdict"]["decision"] == "REJECT"
        summary = report["_typesafe_verdict"]["primitive_summary"]
        assert summary[PER_ENTITY_KEY_PREFIX + "Paul"]["noul"] == 1.0
        assert summary[PER_ENTITY_KEY_PREFIX + "Jessica"]["noul"] == 1.0
        assert summary[PER_ENTITY_KEY_PREFIX + "Great_Erg"]["noul"] == 0.0
        diag = report["_backend_diagnostics"]
        assert diag["entity_question_mode"] == "hybrid"
        assert diag["entity_questions_asked"] == 1
        assert diag["entity_questions_skipped"] == 2
        assert diag["entity_present_local"] == 2
        assert diag["entity_absent_local"] == 1

    def test_llm_mode_keeps_legacy_full_question_set(self, monkeypatch):
        report, backend = self._run(monkeypatch, "llm")
        per_qids = [q for q in backend.questions if q.startswith(PER_ENTITY_KEY_PREFIX)]
        assert len(backend.questions) == 9  # 6 base + 3 entities
        assert len(per_qids) == 3
        assert report["_typesafe_verdict"]["decision"] == "PASS"
        assert report["_backend_diagnostics"]["entity_questions_asked"] == 3
        assert report["_backend_diagnostics"]["entity_questions_skipped"] == 0


class TestJudgeHybridIntegration:
    def test_evaluate_chunk_uses_hybrid_questions(self, monkeypatch):
        from src.judges import judge as judge_mod

        monkeypatch.setitem(_config._data.setdefault("typesafe", {}),
                            "entity_question_mode", "hybrid")
        backend = _CapturingBackend(absent_noul=0.0)
        monkeypatch.setattr(judge_mod, "get_backend", lambda: backend)
        verdict = judge_mod.evaluate_chunk(
            source_text=SOURCE,
            raw_translation=LIT,
            literary_translation=LIT,
            style_guide_stats={},
            entity_registry=FLAT_REGISTRY,
            entity_variants={name: [] for name in REGISTRY},
        )
        per_qids = [q for q in backend.questions if q.startswith(PER_ENTITY_KEY_PREFIX)]
        assert per_qids == [PER_ENTITY_KEY_PREFIX + "Great_Erg"]
        assert verdict.decision == "REJECT"
        assert verdict.primitive_summary[PER_ENTITY_KEY_PREFIX + "Paul"]["noul"] == 1.0
        assert verdict.primitive_summary[PER_ENTITY_KEY_PREFIX + "Great_Erg"]["noul"] == 0.0

    def test_empty_registry_is_still_six_questions(self, monkeypatch):
        from src.judges import judge as judge_mod

        monkeypatch.setitem(_config._data.setdefault("typesafe", {}),
                            "entity_question_mode", "hybrid")
        backend = _CapturingBackend()
        monkeypatch.setattr(judge_mod, "get_backend", lambda: backend)
        judge_mod.evaluate_chunk(
            source_text="Plain English source.",
            raw_translation="普通的中文译文，足够长以通过基本检查。",
            literary_translation="普通的中文译文，足够长以通过基本检查。",
            style_guide_stats={},
        )
        assert len(backend.questions) == 6
        assert not any(q.startswith(PER_ENTITY_KEY_PREFIX) for q in backend.questions)
