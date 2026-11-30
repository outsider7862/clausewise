"""Gradio demo of the policy assistant (bonus +3).

What it shows for one question:
    * the structured verdict (eligibility badge, answer with highlighted citations, conditions, exceptions, cited ids)
    * how the system got there: refused by the similarity gate, refused by the model, answered, repaired, or fell back
      because the output was unusable
    * the retrieved chunks with their scores and metadata, the cited ones highlighted
    * claim-level verification: every claim checked against the chunk it cites by a local NLI model (bonus +3 feature)
    * the raw JSON

Controls: Base model vs LoRA adapter (same weights, adapter switched off for "Base"), retrieval mode (dense / BM25 / hybrid),
top-k, the refusal threshold tau, an optional one-shot repair retry, and claim verification on/off.

The logic is in `Assistant` and the `render_*` functions, which need neither a GPU nor gradio, so they are unit-tested on CPU.
gradio is imported only inside `build_ui`.

Run on Colab:  python -m app.gradio_app --adapter $DATA_ROOT/phase3/runs/r16_a32/adapter_best --share
CPU smoke:     python -m app.gradio_app --smoke --check     (stub model and hashing embedder on the smoke index; prints one answer)
"""
from __future__ import annotations

import argparse
import html
import threading
import time

from common.logging import get_logger
from phase2_rag.generate import answer_question
from phase2_rag.schema import INLINE_CITATION

log = get_logger("app")

# Interface theme: a black screen, stark white type, one red accent, wide-tracked capitals (a nod to the Samaritan terminal in
# Person of Interest; CSS and inline SVG only, no assets from the show). Everything custom is styled through the .cw-* classes below, and every
# colour is forced with !important so Gradio's own dark-mode styles cannot wash it out.
INK, MUTED, RED, AMBER, LINE = "#f2f2f2", "#9a9a9a", "#ff2b2b", "#ffb000", "#262626"
BADGE = {  # eligibility -> (colour, label)
    "Yes": ("#f2f2f2", "Yes"),
    "No": (RED, "No"),
    "Conditional": (AMBER, "Conditional"),
    "NotApplicable": ("#7fb2ff", "Informational"),
    "InsufficientEvidence": ("#8a8a8a", "Insufficient evidence"),
}
HEADER_HTML = (
    '<div class="sam-head">'
    '<svg class="sam-logo" width="34" height="31" viewBox="0 0 46 42"><polygon points="23,4 42,38 4,38" fill="none" stroke="#ff2b2b" stroke-width="3" stroke-linejoin="round"/>'
    '<polygon points="23,17 32,33 14,33" fill="#ff2b2b" opacity="0.2"/></svg>'
    '<div class="sam-title">CLAUSEWISE<span class="sam-cursor">_</span></div>'
    '</div>'
    '<div class="sam-hero"><h1>Ask about any policy.</h1>'
    '<p>Returns, refunds, warranties, terms and privacy across 29 company policies. Every answer cites the exact text it came from, '
    'and when the policies do not cover your question, it says so instead of guessing.</p></div>')
EMPTY_HTML = (
    '<div class="cw cw-empty"><div class="cw-empty-title">Your answer will appear here</div>'
    '<div class="cw-empty-text">You will get a verdict, the conditions and exceptions that apply, and the policy passages it relied on. '
    'A second tab checks every claim against the text it cites.</div></div>')
CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
:root, .dark, .gradio-container {
  --body-background-fill:#000; --background-fill-primary:#000; --background-fill-secondary:#0a0a0a;
  --block-background-fill:transparent; --block-border-color:transparent; --block-border-width:0px; --block-label-background-fill:transparent;
  --body-text-color:#f2f2f2; --body-text-color-subdued:#9a9a9a; --block-label-text-color:#9a9a9a; --block-title-text-color:#b5b5b5;
  --input-background-fill:transparent; --input-border-color:transparent; --input-border-color-focus:transparent; --input-shadow-focus:none;
  --border-color-primary:#242424; --border-color-accent:#ff2b2b; --color-accent:#ff2b2b; --color-accent-soft:#1a0000;
  --button-primary-background-fill:#ff2b2b; --button-primary-background-fill-hover:#ff4d4d; --button-primary-text-color:#0b0b0b;
  --button-primary-border-color:transparent; --button-secondary-background-fill:#111; --button-secondary-text-color:#e8e8e8;
  --button-secondary-border-color:#2a2a2a; --slider-color:#ff2b2b; --checkbox-background-color-selected:#ff2b2b;
  --checkbox-border-color-selected:#ff2b2b; --radio-circle:#ff2b2b; --table-even-background-fill:#000; --table-odd-background-fill:#070707;
  --radius-xs:6px; --radius-sm:8px; --radius-md:12px; --radius-lg:14px; --radius-xl:18px; --shadow-drop:none; --shadow-drop-lg:none;
}
body, .gradio-container { background:#000 !important; font-family:'Inter','Helvetica Neue',Arial,sans-serif !important; }
.gradio-container { max-width:880px !important; margin:0 auto !important; padding:18px 18px 40px !important; }
body::before { content:""; position:fixed; inset:0; pointer-events:none; z-index:0;
  background:radial-gradient(760px 340px at 50% -6%, rgba(255,43,43,0.13), transparent 70%); }
.gradio-container .block { border:0 !important; box-shadow:none !important; }
.gradio-container label span, .gradio-container .block-title { font-size:0.78rem !important; font-weight:500 !important; letter-spacing:0.02em !important; text-transform:none !important; }
footer { opacity:0.3; }

/* header and hero */
.sam-head { display:flex; align-items:center; gap:12px; position:relative; z-index:1; }
.sam-logo { filter:drop-shadow(0 0 8px rgba(255,43,43,0.5)); flex:none; }
.sam-title { font-size:1.05rem; font-weight:500; letter-spacing:0.34em; color:#f2f2f2; flex:1; }
.sam-cursor { color:#ff2b2b; animation:sam-blink 1.1s steps(1) infinite; }
.gradio-container { position:relative; }
.status-slot { position:absolute !important; top:14px; right:22px; z-index:5; width:auto !important; min-width:0 !important; padding:0 !important; }
.sam-pill { display:inline-flex; align-items:center; gap:8px; padding:5px 13px; border:1px solid #242424; border-radius:999px; font-size:0.74rem; color:#c8c8c8; background:#0b0b0b; cursor:default; }
.sam-dot { display:inline-block; width:7px; height:7px; border-radius:50%; background:#3ddc84; box-shadow:0 0 10px #3ddc84; animation:sam-pulse 2.4s ease-in-out infinite; }
.sam-pill.busy { border-color:rgba(255,176,0,0.45); }
.sam-pill.busy .sam-dot { background:#ffb000; box-shadow:0 0 10px #ffb000; animation-duration:0.9s; }
.sam-pill.off .sam-dot { background:#666; box-shadow:none; animation:none; }
.sam-hero { text-align:center; margin:44px 0 26px; position:relative; z-index:1; }
.sam-hero h1 { font-size:2.5rem; font-weight:300; letter-spacing:-0.02em; margin:0 0 14px; color:#f6f6f6; line-height:1.15; }
.sam-hero p { max-width:600px; margin:0 auto; color:#8f8f8f; font-size:1rem; line-height:1.7; }
@keyframes sam-blink { 50% { opacity:0; } }
@keyframes sam-pulse { 50% { opacity:0.35; } }
@keyframes cw-in { from { opacity:0; transform:translateY(8px); } to { opacity:1; transform:none; } }

/* composer */
.composer { background:linear-gradient(180deg,#101010,#0a0a0a) !important; border:1px solid #262626 !important; border-radius:20px !important; padding:16px 18px 14px !important;
  box-shadow:0 18px 60px -28px rgba(255,43,43,0.35) !important; transition:border-color 0.25s ease, box-shadow 0.25s ease; position:relative; z-index:1; }
.composer:focus-within { border-color:#ff2b2b !important; box-shadow:0 0 0 3px rgba(255,43,43,0.12), 0 18px 60px -24px rgba(255,43,43,0.5) !important; }
.composer > *, .composer .block, .composer .form, .composer .container, .composer .input-container, .composer label, .composer .wrap-inner { background:transparent !important; border:0 !important; box-shadow:none !important; }
.composer textarea { background:transparent !important; font-family:'Inter','Helvetica Neue',Arial,sans-serif !important; font-size:1.08rem !important; line-height:1.6 !important; color:#f2f2f2 !important; }
.composer textarea::placeholder { color:#5d5d5d; }
.composer-bar { align-items:center !important; gap:12px !important; margin-top:6px; }
.composer button.primary { border-radius:12px !important; font-weight:600; font-size:0.92rem; letter-spacing:0.02em; padding:12px 26px !important; min-width:130px;
  transition:box-shadow 0.25s ease, transform 0.15s ease; box-shadow:0 8px 26px -12px rgba(255,43,43,0.8); }
.composer button.primary:hover { box-shadow:0 10px 34px -10px rgba(255,43,43,0.95); transform:translateY(-1px); }
.composer .wrap label { border-radius:999px !important; padding:7px 16px !important; font-size:0.82rem !important; background:#111 !important; border:1px solid #2a2a2a !important; transition:border-color 0.2s ease; }
.composer .wrap label.selected { border-color:#ff2b2b !important; background:rgba(255,43,43,0.1) !important; }
.composer .wrap label:hover { border-color:#555 !important; }
.composer { overflow:hidden; }

/* example pills */
.chips { gap:8px !important; margin:16px 0 4px !important; flex-wrap:wrap !important; justify-content:center; position:relative; z-index:1; }
.chip button, button.chip { border-radius:999px !important; background:#0d0d0d !important; border:1px solid #242424 !important; color:#cfcfcf !important; font-size:0.82rem !important;
  padding:8px 16px !important; font-weight:400 !important; white-space:nowrap !important; width:auto !important; min-width:0 !important; flex:0 0 auto !important; transition:border-color 0.2s ease, color 0.2s ease, transform 0.15s ease; }
.chip button:hover, button.chip:hover { border-color:#ff2b2b !important; color:#fff !important; transform:translateY(-1px); }
.chips-label { text-align:center; color:#666; font-size:0.74rem; margin-top:22px; letter-spacing:0.04em; position:relative; z-index:1; }

/* model switch: exactly one option is selected and it is solid red */
.composer .model-switch .wrap { gap:8px !important; flex-wrap:nowrap !important; }
.composer .model-switch label { cursor:pointer; }
.composer .model-switch label input { display:none !important; }
.composer .model-switch label span { color:#cfcfcf !important; font-weight:500 !important; }
.composer .model-switch label.selected { background:#ff2b2b !important; border-color:#ff2b2b !important; box-shadow:0 6px 22px -10px rgba(255,43,43,0.9) !important; }
.composer .model-switch label.selected span { color:#0b0b0b !important; font-weight:600 !important; }
.composer .model-switch label.selected span::before { content:"\2713\a0 "; }
.model-fixed { display:flex; align-items:center; gap:10px; font-size:0.84rem; color:#cfcfcf; padding:8px 14px; border:1px solid #2a2a2a; border-radius:999px; background:#111; white-space:nowrap; }
.model-fixed b { color:#fff; font-weight:600; }
.model-fixed-sub { color:#6a6a6a; font-size:0.74rem; padding-left:10px; border-left:1px solid #2e2e2e; }

/* tabs as pills */
.results-tabs { margin-top:30px; position:relative; z-index:1; }
.results-tabs .tab-wrapper, .results-tabs .tab-container, .results-tabs .tab-nav { border-bottom:0 !important; }
.results-tabs .tab-container::after { display:none !important; }
.results-tabs [role=tab] { border-radius:999px !important; padding:8px 18px !important; font-size:0.84rem !important; color:#9a9a9a !important; border:1px solid transparent !important; margin-right:6px; transition:color 0.2s ease, background 0.2s ease; }
.results-tabs [role=tab]:hover { color:#f2f2f2 !important; }
.results-tabs [role=tab][aria-selected=true] { color:#fff !important; background:rgba(255,43,43,0.14) !important; border-color:rgba(255,43,43,0.45) !important; }
.results-tabs .tabitem, .results-tabs [role=tabpanel] { border:0 !important; padding-top:14px !important; }

/* result cards */
.cw, .cw p, .cw li, .cw b, .cw td, .cw th, .cw div, .cw span { color:#f2f2f2; }
.cw { font-family:'Inter','Helvetica Neue',Arial,sans-serif; background:#0b0b0b; border:1px solid #202020; border-radius:18px; padding:26px 28px;
  box-shadow:0 20px 60px -34px rgba(255,43,43,0.28); animation:cw-in 0.4s ease-out; }
.cw-empty { text-align:center; padding:38px 28px; box-shadow:none; background:transparent; border-style:dashed; }
.cw-empty-title { font-size:1.02rem; font-weight:500; margin-bottom:8px; }
.cw-empty-text { color:#7d7d7d !important; font-size:0.9rem; line-height:1.7; max-width:520px; margin:0 auto; }
.cw-top { display:flex; align-items:center; gap:14px; flex-wrap:wrap; }
.cw-badge { display:inline-flex; align-items:center; gap:8px; padding:7px 16px; border:1px solid var(--c); border-radius:999px; color:var(--c) !important; font-weight:600; font-size:0.84rem;
  letter-spacing:0.06em; text-transform:uppercase; background:color-mix(in srgb, var(--c) 11%, transparent); }
.cw-badge::before { content:""; width:7px; height:7px; border-radius:50%; background:var(--c); box-shadow:0 0 10px var(--c); }
.cw-meta { color:#7d7d7d !important; font-size:0.78rem; }
.cw-meta i { display:inline-block; width:3px; height:3px; border-radius:50%; background:#555; margin:0 9px; vertical-align:middle; }
.cw .cw-answer { margin:20px 0 8px !important; font-size:1.06rem; line-height:1.75; font-weight:300; }
.cw-why { border-radius:12px; background:rgba(255,255,255,0.03); border:1px solid #1f1f1f; padding:12px 16px; margin:16px 0; font-size:0.92rem; line-height:1.6; }
.cw-note { color:#7d7d7d !important; font-size:0.8rem; margin:2px 0 14px; }
.cw-label { display:block; margin:22px 0 8px; color:#8a8a8a !important; font-size:0.74rem; letter-spacing:0.12em; text-transform:uppercase; font-weight:500; }
.cw ul.cw-list { list-style:none; margin:0; padding:0; }
.cw ul.cw-list li { position:relative; padding:9px 0 9px 24px; border-bottom:1px solid #161616; font-size:0.96rem; line-height:1.65; }
.cw ul.cw-list li:last-child { border-bottom:0; }
.cw ul.cw-list li::before { content:""; position:absolute; left:4px; top:17px; width:7px; height:7px; border-radius:2px; background:#ff2b2b; opacity:0.85; }
.cw-chip { display:inline-block; padding:2px 10px; margin:1px 2px; border:1px solid #2e2e2e; border-radius:999px; background:#111; font-family:'JetBrains Mono','Courier New',monospace;
  font-size:0.74rem; color:#d8d8d8 !important; transition:border-color 0.2s ease; }
.cw-chip:hover { border-color:#ff2b2b; }
.cw-warn { color:#ffb000 !important; margin-top:14px; font-size:0.84rem; }

/* retrieved chunks */
.cw-hit { position:relative; border:1px solid #1d1d1d; border-radius:14px; background:#080808; padding:16px 18px; margin:12px 0; transition:border-color 0.2s ease; }
.cw-hit:hover { border-color:#383838; }
.cw-hit.on { border-color:rgba(255,43,43,0.5); background:linear-gradient(90deg, rgba(255,43,43,0.07), #080808 45%); }
.cw-hit-head { display:flex; align-items:baseline; gap:12px; flex-wrap:wrap; }
.cw-rank { font-family:'JetBrains Mono','Courier New',monospace; color:#5a5a5a !important; font-size:0.8rem; }
.cw-id { font-family:'JetBrains Mono','Courier New',monospace; font-size:0.88rem; font-weight:500; }
.cw-tag { color:#ff2b2b !important; background:rgba(255,43,43,0.12); border-radius:999px; padding:2px 10px; font-weight:600; font-size:0.68rem; letter-spacing:0.08em; text-transform:uppercase; }
.cw-meta2 { color:#7d7d7d !important; font-size:0.78rem; margin:5px 0 0; }
.cw-bar { position:relative; height:4px; border-radius:99px; background:#1a1a1a; margin:12px 0 6px; }
.cw-bar > span { position:absolute; left:0; top:0; bottom:0; border-radius:99px; background:linear-gradient(90deg, #7a1515, #ff2b2b); }
.cw-bar > em { position:absolute; top:-4px; bottom:-4px; width:2px; border-radius:2px; background:#f2f2f2; opacity:0.75; }
.cw-score { color:#8a8a8a !important; font-size:0.74rem; }
.cw-body { font-size:0.9rem; line-height:1.7; margin-top:10px; color:#c9c9c9 !important; }
.cw-gate { color:#9a9a9a !important; font-size:0.84rem; margin-bottom:6px; }
.cw-gate b { color:#f2f2f2 !important; }

/* claim verification */
.cw-meter { height:6px; border-radius:99px; background:#1a1a1a; margin:12px 0 16px; position:relative; overflow:hidden; }
.cw-meter > span { position:absolute; left:0; top:0; bottom:0; background:linear-gradient(90deg, #ff2b2b, #f2f2f2); border-radius:99px; }
.cw-claim { display:grid; grid-template-columns:28px 1fr; gap:10px; padding:13px 0; border-top:1px solid #181818; }
.cw-claim .mark { font-size:1rem; line-height:1.4; }
.cw-claim.ok .mark { color:#f2f2f2 !important; }
.cw-claim.bad .mark, .cw-claim.bad .st { color:#ff2b2b !important; }
.cw-claim .st { font-size:0.7rem; letter-spacing:0.1em; text-transform:uppercase; font-weight:600; }
.cw-claim .sub { color:#7d7d7d !important; font-size:0.76rem; margin-top:4px; }
.cw-claim .txt { font-size:0.94rem; line-height:1.6; }
@media (max-width:720px) { .sam-hero h1 { font-size:1.8rem; } .cw { padding:18px; } .composer button.primary { min-width:100px; } }
"""
EXAMPLES = [  # (pill label, question): a normal case, an exception clause, an in-domain gap and an out-of-scope question
    ("Return a Samsung refrigerator", "I bought a Samsung refrigerator 10 days ago. Can I return it, and will I be charged a fee?"),
    ("Walmart gift card refund", "I bought a gift card at Walmart. Can I return it for a refund?"),
    ("Netflix student discount", "Does Netflix offer a student discount?"),
    ("Capital of Australia", "What is the capital of Australia?"),
]

# ------------------------------------------------------------------------------------------------ logic
class Assistant:
    """Retrieve -> gate -> generate -> guardrails -> verify, for one question at a time."""

    def __init__(self, retriever, generator, verifier=None, has_adapter: bool = False):
        self.retriever, self.generator, self.verifier, self.has_adapter = retriever, generator, verifier, has_adapter
        self.text = {c.chunk_id: c for c in retriever.chunks}
        self._lock = threading.Lock()  # the adapter switch is a context manager on shared weights: one request at a time

    def status(self) -> dict:
        """What the backend is doing right now, for the status pill: idle or generating, and what is loaded."""
        return {"state": "busy" if self._lock.locked() else "ready", "model": getattr(self.generator, "model_id", "model"),
                "adapter": self.has_adapter, "verifier": self.verifier is not None}

    def ask(self, question: str, use_adapter: bool = True, mode: str = "hybrid", k: int = 4, tau: float | None = 0.68,
            repair: bool = True, verify: bool = True) -> dict:
        question = (question or "").strip()
        if not question:
            return {"error": "Type a question first."}
        t0 = time.time()
        with self._lock:
            if use_adapter and self.has_adapter:
                rec = answer_question(question, self.retriever, self.generator, k=k, mode=mode, tau=tau, repair=repair)
            else:
                with self.generator.base_only():
                    rec = answer_question(question, self.retriever, self.generator, k=k, mode=mode, tau=tau, repair=repair)
        verification = None
        answered = not rec.get("gate_refused") and rec["final"]["eligibility"] != "InsufficientEvidence" and not rec.get("degraded")
        if verify and self.verifier is not None and answered:
            from phase2_rag.verify_claims import verify_answer

            verification = verify_answer(self.verifier, rec["final"], {c["chunk_id"]: self.text[c["chunk_id"]].text for c in rec["retrieved"] if c["chunk_id"] in self.text})
        return {"rec": rec, "verification": verification, "model": "LoRA adapter" if use_adapter and self.has_adapter else "Base model",
                "seconds": time.time() - t0, "outcome": outcome(rec, tau)}


def outcome(rec: dict, tau: float | None) -> tuple[str, str]:
    """(kind, human explanation) of how the answer came about."""
    if rec.get("gate_refused"):
        return "gate", f"Refused before the model ran: the best similarity between the question and any policy text is {rec['max_dense_sim']:.2f}, below the threshold {tau:.2f}."
    if rec.get("degraded"):
        why = rec.get("parse_error") or ", ".join(rec.get("schema_problems", [])) or "unusable output"
        return "degraded", f"The model's output could not be used ({why}); the fixed fallback is shown."
    if rec["final"]["eligibility"] == "InsufficientEvidence":
        return "model_refused", "The model decided that the retrieved policy text does not answer the question."
    if rec.get("repaired"):
        return "repaired", "Answered after one repair retry (the first output failed the schema check)."
    return "answered", "Answered from the retrieved policy text."


# ------------------------------------------------------------------------------------------------ rendering (pure, tested)
# Markup uses the .cw-* classes from CSS above; every dynamic string goes through html.escape.
def _chip(text: str) -> str:
    return f'<span class="cw-chip">{text}</span>'


def _cite_chips(text: str) -> str:
    """Escape text and turn [chunk_id] marks into small chips."""
    return INLINE_CITATION.sub(lambda m: _chip(m.group(1)), html.escape(text))


def render_verdict(result: dict) -> str:
    if "error" in result:
        return f'<div class="cw"><span class="cw-warn">{html.escape(result["error"])}</span></div>'
    rec, (kind, why) = result["rec"], result["outcome"]
    final = rec["final"]
    colour, label = BADGE.get(final["eligibility"], (MUTED, final["eligibility"]))
    parts = [
        f'<div class="cw" style="--c:{colour}"><div class="cw-top"><span class="cw-badge">{html.escape(label)}</span>'
        f'<span class="cw-meta">{html.escape(result["model"])}<i></i>{result["seconds"]:.1f}s</span></div>',
        f'<p class="cw-answer">{_cite_chips(final["answer"])}</p>',
    ]
    if kind in ("gate", "model_refused", "degraded"):
        parts.append(f'<div class="cw-why">{html.escape(why)}</div>')
    else:
        parts.append(f'<div class="cw-note">{html.escape(why)}</div>')
    for title, items in (("Conditions", final["conditions"]), ("Exceptions", final["exceptions"])):
        if items:
            parts.append(f'<span class="cw-label">{title}</span><ul class="cw-list">' + "".join(f"<li>{_cite_chips(x)}</li>" for x in items) + "</ul>")
    if final["citations"]:
        parts.append('<span class="cw-label">Cited</span><div>' + " ".join(_chip(html.escape(c)) for c in final["citations"]) + "</div>")
    if rec.get("invented"):
        parts.append(f'<div class="cw-warn">Removed {len(rec["invented"])} citation(s) that were not in the retrieved set: {html.escape(", ".join(rec["invented"]))}</div>')
    parts.append("</div>")
    return "".join(parts)


def render_chunks(result: dict, text_by_id: dict, limit: int = 700) -> str:
    if "error" in result:
        return ""
    rec = result["rec"]
    cited = set(rec["final"]["citations"]) | set(rec.get("cited", []))
    tau = rec.get("tau")
    rows = []
    for h in rec["retrieved"]:
        c = text_by_id.get(h["chunk_id"])
        is_cited = h["chunk_id"] in cited
        meta = f"{html.escape(c.company)} &middot; {html.escape(c.policy_type)} &middot; {html.escape(c.section_path)}" if c else ""
        body = html.escape((c.text[:limit] + ("..." if len(c.text) > limit else "")) if c else "")
        tag = '<span class="cw-tag">cited</span>' if is_cited else ""
        width = max(0.0, min(1.0, h["dense_sim"])) * 100
        tick = f'<em style="left:{tau * 100:.1f}%"></em>' if tau else ""
        rows.append(
            f'<div class="cw-hit{" on" if is_cited else ""}"><div class="cw-hit-head"><span class="cw-rank">#{h["rank"]}</span>'
            f'<span class="cw-id">{html.escape(h["chunk_id"])}</span>{tag}</div>'
            f'<div class="cw-meta2">{meta}</div>'
            f'<div class="cw-bar"><span style="width:{width:.1f}%"></span>{tick}</div>'
            f'<span class="cw-score">cosine {h["dense_sim"]:.3f} &middot; fused score {h["score"]:.3f}</span>'
            f'<div class="cw-body">{body}</div></div>')
    tick_note = "; the white tick on each bar marks it" if tau else ", gate off"
    head = (f'<div class="cw-gate">Best cosine similarity to any chunk: <b>{rec["max_dense_sim"]:.3f}</b> (threshold {tau}{tick_note})</div>'
            if tau is not None else "")
    return '<div class="cw">' + head + "".join(rows) + "</div>"


def render_claims(result: dict) -> str:
    v = result.get("verification") if "error" not in result else None
    if v is None:
        return '<div class="cw">No claim verification for this answer (refusal, fallback, or verification switched off).</div>'
    if not v["claims"]:
        return '<div class="cw">The answer contained no checkable claims.</div>'
    rows = []
    for c in v["claims"]:
        ok = c["supported"]
        p = "no evidence" if c["p_entail"] is None else f'p(entail) {c["p_entail"]:.2f}'
        rows.append(f'<div class="cw-claim {"ok" if ok else "bad"}"><div class="mark">{"&#10003;" if ok else "&#9888;"}</div><div>'
                    f'<div class="txt">{html.escape(c["claim"])}</div>'
                    f'<div class="sub"><span class="st">{"supported" if ok else "NOT supported"}</span> &middot; from {html.escape(c["source"])} &middot; {p}</div></div></div>')
    frac = v["supported_frac"]
    n_ok = sum(c["supported"] for c in v["claims"])
    return (f'<div class="cw"><b>{n_ok} of {v["n_claims"]} claims supported by the text they cite</b> ({frac:.0%})'
            f'<div class="cw-meter"><span style="width:{frac * 100:.0f}%"></span></div>'
            '<div class="cw-note">Checked by a local NLI model, independent of the answering model. Free-form answer sentences often score low even when correct, '
            f'so read the flags as prompts to check, not verdicts.</div>{"".join(rows)}</div>')


def render_status(st: dict) -> str:
    """The pill in the top corner: reflects the backend (idle, generating) and, on hover, what is loaded."""
    busy = st["state"] == "busy"
    loaded = [str(st["model"]), "LoRA adapter loaded" if st["adapter"] else "no adapter", "claim verifier loaded" if st["verifier"] else "no claim verifier"]
    return (f'<div class="sam-pill {"busy" if busy else "ready"}" title="{html.escape(" | ".join(loaded))}">'
            f'<span class="sam-dot"></span>{"Generating" if busy else "Ready"}</div>')


# ------------------------------------------------------------------------------------------------ wiring
def build_assistant(args) -> Assistant:
    from phase2_rag.chunk import load_config
    from phase2_rag.generate import Generator, StubGenerator
    from phase2_rag.index import HashEmbedder
    from phase2_rag.retrieve import Retriever

    cfg = load_config()
    strategy = cfg["default_chunking"]
    if args.smoke:
        class _StubNLI:
            model_name, threshold = "stub-nli", 0.5

            def entail_probs(self, pairs):
                return [0.9] * len(pairs)

        return Assistant(Retriever.load(strategy, embedder=HashEmbedder(), smoke=True), StubGenerator(), _StubNLI(), has_adapter=False)
    import os

    retriever = Retriever.load(strategy)
    adapter = args.adapter if args.adapter and os.path.isdir(args.adapter) else None
    if args.adapter and not adapter:
        log.warning("adapter path %s not found: running the base model only", args.adapter)
    gen = Generator(cfg["generation"]["model_id"], adapter, max_new_tokens=cfg["generation"]["max_new_tokens"])
    verifier = None
    if not args.no_verify:
        from phase2_rag.verify_claims import NLIVerifier

        verifier = NLIVerifier()
    return Assistant(retriever, gen, verifier, has_adapter=adapter is not None)


def build_ui(assistant: Assistant, default_tau: float, mode: str = "hybrid", k: int = 4):
    import gradio as gr

    use_verify = assistant.verifier is not None

    def run(question, model):
        res = assistant.ask(question, use_adapter=(model == "LoRA adapter"), mode=mode, k=k, tau=default_tau, repair=True, verify=use_verify)
        raw = res["rec"]["parsed"] if "rec" in res else None
        return render_verdict(res), render_chunks(res, assistant.text), render_claims(res), raw or {}

    with gr.Blocks(title="CLAUSEWISE // policy analysis") as demo:
        gr.HTML(f"<style>{CSS}</style>" + HEADER_HTML)  # inline style tag works on every Gradio version (css= moved to launch() in 6.x)
        status = gr.HTML(render_status(assistant.status()), elem_classes="status-slot")
        if hasattr(gr, "Timer"):  # poll the backend every 2 s so the pill follows what the server is doing
            gr.Timer(2).tick(lambda: render_status(assistant.status()), None, status, show_progress="hidden")
        with gr.Group(elem_classes="composer"):
            question = gr.Textbox(show_label=False, container=False, lines=3, max_lines=8,
                                  placeholder="I bought headphones from Daraz 10 days ago and opened the box. Can I return them?")
            with gr.Row(elem_classes="composer-bar"):
                if assistant.has_adapter:  # a two-way switch: exactly one model is always selected, shown solid red
                    model = gr.Radio(["LoRA adapter", "Base model"], value="LoRA adapter", show_label=False, container=False, scale=3, elem_classes="model-switch")
                else:  # nothing to switch between: say which model answers instead of showing a button that does nothing
                    with gr.Column(scale=3, min_width=0):
                        gr.HTML('<div class="model-fixed"><span class="sam-dot"></span>Answering with the <b>Base model</b><span class="model-fixed-sub">no adapter loaded</span></div>')
                    model = gr.State("Base model")
                go = gr.Button("Analyse", variant="primary", scale=1, min_width=130)
        gr.HTML('<div class="chips-label">Try one of these</div>')
        with gr.Row(elem_classes="chips"):
            chip_buttons = [(gr.Button(label, size="sm", elem_classes="chip"), text) for label, text in EXAMPLES]
        with gr.Tabs(elem_classes="results-tabs"):
            with gr.Tab("Answer"):
                out_verdict = gr.HTML(EMPTY_HTML)
            with gr.Tab("Retrieved chunks"):
                out_chunks = gr.HTML()
            with gr.Tab("Claim verification"):
                out_claims = gr.HTML()
            with gr.Tab("Raw JSON"):
                out_json = gr.JSON()
        inputs, outputs = [question, model], [out_verdict, out_chunks, out_claims, out_json]
        go.click(run, inputs, outputs)
        question.submit(run, inputs, outputs)
        for btn, text in chip_buttons:  # an example fills the box and runs straight away
            btn.click(lambda t=text: t, None, question).then(run, inputs, outputs)
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None, help="path to the trained LoRA adapter (omit for the base model only)")
    ap.add_argument("--tau", type=float, default=None, help="default refusal threshold (default: configs/phase2.yaml)")
    ap.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid", help="retrieval mode")
    ap.add_argument("--k", type=int, default=4, help="chunks passed to the model")
    ap.add_argument("--share", action="store_true", help="public link (Colab)")
    ap.add_argument("--no-verify", action="store_true", help="do not load the NLI verifier")
    ap.add_argument("--smoke", action="store_true", help="stub model + hashing embedder on the smoke index (CPU, no downloads)")
    ap.add_argument("--check", action="store_true", help="answer one example, print the outcome and exit (no UI)")
    args = ap.parse_args()

    from phase2_rag.chunk import load_config

    tau = args.tau if args.tau is not None else float(load_config()["guardrail"]["tau"])
    assistant = build_assistant(args)
    if args.check:
        res = assistant.ask(EXAMPLES[0][1], use_adapter=True, tau=0.0 if args.smoke else tau)
        print(res["outcome"], res["rec"]["final"]["eligibility"], res["rec"]["final"]["citations"])
        return
    build_ui(assistant, tau, args.mode, args.k).launch(share=args.share)


if __name__ == "__main__":
    main()
