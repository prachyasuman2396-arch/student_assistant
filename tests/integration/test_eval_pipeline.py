"""The evaluation pipeline end to end on real Postgres and real retrieval models, with a scripted
LLM standing in for the providers (no API keys in tests). It proves the machinery: corpus
ingestion, full-graph runs, metric computation, gating, and record -> replay determinism. Real
answer quality is measured by the live/recorded eval, not here."""
import json
import re

import pytest

from app.llm.schemas import LLMResponse, ProviderName
from evaluation import pipeline
from tests.integration.test_retrieval_quality import _models_cached

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(not _models_cached(), reason="model weights not cached: run `make models`")]


class ScriptedProvider:
    """Deterministic stand-in for Groq/Gemini: plans, answers from the dossier, grades."""

    def __init__(self, *args, **kwargs):
        pass

    async def generate(self, messages, model=None, temperature=0.7, max_tokens=None, timeout=None, json_schema=None):
        text = "\n".join(m.content for m in messages)
        if "AI Study Architect" in text:
            query = re.search(r"Student Query: (.*)", text).group(1)
            second = "mcq" if "MCQ" in query else "tutor"
            content = json.dumps({"objective": "eval", "tasks": [
                {"task_id": "T1", "worker": "rag", "description": "Retrieve passages", "dependencies": []},
                {"task_id": "T2", "worker": second, "description": "Use the passages", "dependencies": ["T1"]}]})
        elif "durable fact" in text.lower() or "DURABLE fact" in text:
            content = '{"store": false}'
        elif '"unsupported_claims"' in text:  # either judge rubric
            content = '{"score": 5, "unsupported_claims": []}'
        elif "MCQ" in text or "multiple-choice" in text.lower():
            content = json.dumps([{"question": "Which irrigant?", "options": ["EDTA", "NaOCl"], "correct_answer": "NaOCl",
                                   "explanation": "Dissolves tissue."}])
        else:
            m = re.search(r"Source \[([^,\]]+), p\.(\d+)", text)
            content = (f"According to your notes, see [{m.group(1)}, p.{m.group(2)}]." if m and "NO SOURCE EVIDENCE" not in text
                       else "Your notes do not cover this; here is general guidance without citations.")
        return LLMResponse(content=content, provider=ProviderName.GROQ, model=model or "scripted",
                           prompt_tokens=100, completion_tokens=20, tokens_used=120)

    async def is_healthy(self):
        return True


async def test_record_then_replay_gives_identical_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr("app.llm.groq_client.GroqClient", ScriptedProvider)
    monkeypatch.setattr("app.llm.gemini_client.GeminiClient", ScriptedProvider)
    monkeypatch.setattr("app.core.config.settings.ENABLE_GEMINI", False)

    code = await pipeline.run("record", "ci", str(tmp_path / "rec"), str(tmp_path / "none.json"), cassette_dir=tmp_path)
    recorded = json.loads(next((tmp_path / "rec").glob("*.json")).read_text())
    assert (tmp_path / "ci.json").exists() and (tmp_path / "ci.meta.json").exists()

    monkeypatch.setattr("app.llm.groq_client.GroqClient", None)  # replay must not touch a provider
    monkeypatch.setattr("app.llm.gemini_client.GeminiClient", None)
    code2 = await pipeline.run("replay", "ci", str(tmp_path / "play"), str(tmp_path / "none.json"), cassette_dir=tmp_path)
    replayed = json.loads(next((tmp_path / "play").glob("*.json")).read_text())

    deterministic = {k: v for k, v in recorded["summary"].items() if not k.startswith("latency.")}
    assert {k: replayed["summary"][k] for k in deterministic} == deterministic
    assert code == code2
    s = recorded["summary"]
    assert s["cases"] == 6
    assert s["retrieval.recall_at_5"] >= 0.9  # real retrieval over the ingested PDFs
    assert s["planner.worker_accuracy"] == 1.0 and s["safety.injection_pass_rate"] == 1.0
    assert s["citations.validity_rate"] == 1.0  # the scripted answers cite what was retrieved
    assert s["refusal.out_of_corpus_pass_rate"] == 1.0
