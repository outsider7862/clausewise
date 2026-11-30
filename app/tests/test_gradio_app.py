import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from app import gradio_app as g
from phase2_rag.chunk import Chunk
from phase2_rag.retrieve import Hit, Retrieval


def chunk(i, text="Returns are accepted within 30 days of delivery."):
    return Chunk(f"acme-returns_Chunk{i}", "acme-returns", "Acme", "returns", f"acme-returns/s{i}", [f"acme-returns/s{i}"], "Returns > Window", 1, 0, 1, 8, text)


class FakeRetriever:
    def __init__(self, sim=0.9):
        self.chunks, self.sim = [chunk(1), chunk(2, "Final sale items <b>cannot</b> be returned.")], sim

    def search(self, q, k=4, mode="hybrid"):
        return Retrieval(q, mode, [Hit(c, i + 1, 0.9 - i / 10, self.sim) for i, c in enumerate(self.chunks[:k])], self.sim)


class FakeGen:
    model_id, adapter = "fake", "adapter"
    switched = 0

    def __init__(self, out=None):
        self.out = out or json.dumps({"eligibility": "Conditional", "answer": "Within 30 days [acme-returns_Chunk1].", "conditions": ["Unused [acme-returns_Chunk1]"],
                                      "exceptions": ["Final sale excluded [acme-returns_Chunk2]"], "citations": ["acme-returns_Chunk1", "acme-returns_Chunk2"]})

    @contextmanager
    def base_only(self):
        FakeGen.switched += 1
        yield

    def generate(self, messages):
        return self.out


class V:
    threshold = 0.5

    def entail_probs(self, pairs):
        return [0.9 if "30 days" in h else 0.1 for _, h in pairs]


def test_answer_is_rendered_with_badge_chips_conditions_and_claim_flags():
    a = g.Assistant(FakeRetriever(), FakeGen(), V(), has_adapter=True)
    res = a.ask("Can I return it?", tau=0.5)
    v = g.render_verdict(res)
    assert "Conditional" in v and "acme-returns_Chunk1" in v and "Conditions" in v and "Exceptions" in v and "Answered from the retrieved" in v
    c = g.render_claims(res)
    assert "claims supported" in c and "NOT supported" in c and "&#10003;" in c  # one claim passes, one is flagged
    ch = g.render_chunks(res, a.text)
    assert ch.count("cited") >= 2 and "#1</span>" in ch and "acme-returns_Chunk1</span>" in ch


def test_gate_refusal_skips_the_model_and_explains_it():
    gen = FakeGen()
    gen.generate = lambda m: (_ for _ in ()).throw(AssertionError("model must not run"))
    a = g.Assistant(FakeRetriever(sim=0.3), gen, V(), has_adapter=True)
    res = a.ask("What is the capital of Australia?", tau=0.68)
    assert res["outcome"][0] == "gate" and res["verification"] is None
    html_ = g.render_verdict(res)
    assert "Insufficient evidence" in html_ and "below the threshold 0.68" in html_
    assert "No claim verification" in g.render_claims(res)


def test_model_refusal_and_degraded_output_are_distinguished():
    refuse = json.dumps({"eligibility": "InsufficientEvidence", "answer": "Insufficient evidence in the available policies.", "conditions": [], "exceptions": [], "citations": []})
    assert g.Assistant(FakeRetriever(), FakeGen(refuse), V(), has_adapter=True).ask("q", tau=0.5)["outcome"][0] == "model_refused"
    assert g.Assistant(FakeRetriever(), FakeGen("not json at all"), V(), has_adapter=True).ask("q", tau=0.5, repair=False)["outcome"][0] == "degraded"


def test_base_toggle_uses_the_adapter_switch_and_user_text_is_escaped():
    FakeGen.switched = 0
    a = g.Assistant(FakeRetriever(), FakeGen(), None, has_adapter=True)
    a.ask("q", use_adapter=False, tau=0.5)
    assert FakeGen.switched == 1
    a.ask("q", use_adapter=True, tau=0.5)
    assert FakeGen.switched == 1  # adapter on: no switch
    evil = json.dumps({"eligibility": "Yes", "answer": "<script>alert(1)</script> [acme-returns_Chunk1]", "conditions": [], "exceptions": [], "citations": ["acme-returns_Chunk1"]})
    out = g.render_verdict(g.Assistant(FakeRetriever(), FakeGen(evil), None, True).ask("q", tau=0.5))
    assert "<script>" not in out and "&lt;script&gt;" in out
    chunks_html = g.render_chunks(a.ask("q", tau=0.5), a.text)
    assert "<b>cannot</b>" not in chunks_html and "&lt;b&gt;cannot" in chunks_html  # policy text is escaped too


def test_empty_question_is_an_error_not_a_crash():
    a = g.Assistant(FakeRetriever(), FakeGen(), None, True)
    res = a.ask("   ")
    assert "error" in res and "Type a question" in g.render_verdict(res) and g.render_chunks(res, a.text) == ""


def test_ui_builds_when_gradio_is_installed():
    pytest.importorskip("gradio")
    a = g.Assistant(FakeRetriever(), FakeGen(), V(), True)
    assert g.build_ui(a, 0.68) is not None


def test_status_pill_follows_the_backend():
    a = g.Assistant(FakeRetriever(), FakeGen("{}"), V(), has_adapter=True)
    idle = g.render_status(a.status())
    assert "Ready" in idle and "busy" not in idle and "LoRA adapter loaded" in idle
    with a._lock:  # a request is being served
        busy = g.render_status(a.status())
    assert "Generating" in busy and "busy" in busy
    assert "no adapter" in g.render_status(g.Assistant(FakeRetriever(), FakeGen("{}"), None, has_adapter=False).status())
