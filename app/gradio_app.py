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
    '<svg class="sam-logo" width="46" height="42" viewBox="0 0 46 42"><polygon points="23,4 42,38 4,38" fill="none" stroke="#ff2b2b" stroke-width="2.6" stroke-linejoin="round"/>'
    '<polygon points="23,17 32,33 14,33" fill="#ff2b2b" opacity="0.18"/></svg>'
    '<div class="sam-titles"><div class="sam-title">CLAUSEWISE<span class="sam-cursor">_</span></div>'
    '<div class="sam-sub">POLICY ANALYSIS SYSTEM &nbsp;//&nbsp; QUERY INTERFACE</div></div>'
    '<div class="sam-status"><span class="sam-dot"></span>SYSTEM ONLINE<br><span class="sam-status-sub">DS-462 &middot; GIKI</span></div></div>'
    '<div class="sam-note">ANSWERS ARE DERIVED ONLY FROM THE RETRIEVED POLICY TEXT AND CITE THE CHUNKS THEY USE. WHEN THE POLICIES DO NOT COVER A QUESTION, THE SYSTEM REFUSES.</div>')
CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
:root, .dark, .gradio-container {
  --body-background-fill:#000; --background-fill-primary:#000; --background-fill-secondary:#070707;
  --block-background-fill:#060606; --block-border-color:#262626; --block-border-width:1px; --block-label-background-fill:#000;
  --body-text-color:#f2f2f2; --body-text-color-subdued:#9a9a9a; --block-label-text-color:#9a9a9a; --block-title-text-color:#9a9a9a;
  --input-background-fill:#000; --input-border-color:#2a2a2a; --input-border-color-focus:#ff2b2b; --input-shadow-focus:0 0 0 1px #ff2b2b, 0 0 18px rgba(255,43,43,0.25);
  --border-color-primary:#262626; --border-color-accent:#ff2b2b; --color-accent:#ff2b2b; --color-accent-soft:#1a0000;
  --button-primary-background-fill:#ff2b2b; --button-primary-background-fill-hover:#ff5a5a; --button-primary-text-color:#000;
  --button-primary-border-color:#ff2b2b; --button-secondary-background-fill:#000; --button-secondary-text-color:#f2f2f2;
  --button-secondary-border-color:#333; --slider-color:#ff2b2b; --checkbox-background-color-selected:#ff2b2b;
  --checkbox-border-color-selected:#ff2b2b; --radio-circle:#ff2b2b; --table-even-background-fill:#000; --table-odd-background-fill:#070707;
  --radius-xs:0; --radius-sm:0; --radius-md:0; --radius-lg:0; --radius-xl:0; --shadow-drop:none; --shadow-drop-lg:none;
}
body, .gradio-container { background:#000 !important; font-family:'Inter','Helvetica Neue',Arial,sans-serif !important; }
.gradio-container { max-width:1180px !important; margin:0 auto !important; padding-top:10px !important; }
body::before { content:""; position:fixed; inset:0; pointer-events:none; z-index:0;
  background:radial-gradient(900px 380px at 18% -8%, rgba(255,43,43,0.11), transparent 70%), radial-gradient(700px 300px at 100% 0%, rgba(255,255,255,0.04), transparent 70%); }
body::after { content:""; position:fixed; inset:0; pointer-events:none; z-index:9999; opacity:0.5;
  background:repeating-linear-gradient(to bottom, rgba(255,255,255,0.018) 0, rgba(255,255,255,0.018) 1px, transparent 1px, transparent 3px); }
.gradio-container label span, .gradio-container .block-title, .gradio-container .label-wrap span { text-transform:uppercase; letter-spacing:0.18em; font-size:0.7rem !important; font-weight:500 !important; }
.gradio-container .block { transition:border-color 0.25s ease, box-shadow 0.25s ease; }
.gradio-container .block:hover { border-color:#3a3a3a !important; }
.gradio-container button.primary { text-transform:uppercase; letter-spacing:0.34em; font-weight:700; font-size:0.85rem; padding:14px 0 !important;
  transition:box-shadow 0.25s ease, transform 0.15s ease; box-shadow:0 0 0 rgba(255,43,43,0); }
.gradio-container button.primary:hover { box-shadow:0 0 26px rgba(255,43,43,0.45); transform:translateY(-1px); }
.gradio-container button.primary:active { transform:translateY(0); }
.gradio-container .tab-nav button, .gradio-container [role=tab] { text-transform:uppercase; letter-spacing:0.2em; font-size:0.74rem; padding:12px 18px; }
.gradio-container [role=tab][aria-selected=true] { color:#ff2b2b !important; border-color:#ff2b2b !important; }
textarea, input[type=text] { font-family:'JetBrains Mono','Courier New',monospace !important; font-size:0.92rem !important; line-height:1.6 !important; }
input[type=range] { height:3px; }
.gradio-container .gr-examples, .gradio-container .examples { margin-top:6px; }
.gradio-container table.table button, .gradio-container .examples button, .gradio-container .gallery button { font-size:0.8rem; transition:border-color 0.2s ease, color 0.2s ease; }
.gradio-container .examples button:hover, .gradio-container .gallery button:hover { border-color:#ff2b2b !important; color:#ff2b2b !important; }
footer { opacity:0.3; }

/* header */
.sam-head { display:flex; align-items:center; gap:18px; margin:6px 0 6px; position:relative; z-index:1; }
.sam-logo { filter:drop-shadow(0 0 10px rgba(255,43,43,0.55)); flex:none; }
.sam-titles { flex:1; }
.sam-title { font-size:2.2rem; font-weight:300; letter-spacing:0.52em; color:#f2f2f2; line-height:1.1; }
.sam-sub { font-size:0.7rem; letter-spacing:0.4em; color:#9a9a9a; margin-top:6px; }
.sam-cursor { color:#ff2b2b; animation:sam-blink 1.1s steps(1) infinite; }
.sam-status { text-align:right; font-size:0.66rem; letter-spacing:0.3em; color:#d8d8d8; line-height:1.9; white-space:nowrap; }
.sam-status-sub { color:#6f6f6f; letter-spacing:0.25em; }
.sam-dot { display:inline-block; width:7px; height:7px; border-radius:50%; background:#ff2b2b; margin-right:10px; box-shadow:0 0 10px #ff2b2b; animation:sam-pulse 2s ease-in-out infinite; }
.sam-note { font-size:0.64rem; letter-spacing:0.22em; line-height:1.8; color:#7a7a7a; border-top:1px solid #262626; border-bottom:1px solid #262626; padding:10px 0; margin:12px 0 18px; position:relative; z-index:1; }
.sam-note::before { content:""; position:absolute; left:0; top:-1px; width:64px; height:1px; background:#ff2b2b; }
@keyframes sam-blink { 50% { opacity:0; } }
@keyframes sam-pulse { 50% { opacity:0.35; } }
@keyframes cw-in { from { opacity:0; transform:translateY(6px); } to { opacity:1; transform:none; } }

/* result cards */
.cw, .cw p, .cw li, .cw b, .cw td, .cw th, .cw div, .cw span { color:#f2f2f2; }
.cw { position:relative; font-family:'Inter','Helvetica Neue',Arial,sans-serif; background:linear-gradient(180deg,#0a0a0a,#020202); border:1px solid #262626;
  padding:22px 24px; letter-spacing:0.01em; animation:cw-in 0.4s ease-out; }
.cw::before, .cw::after { content:""; position:absolute; width:14px; height:14px; border:0 solid #ff2b2b; pointer-events:none; }
.cw::before { top:-1px; left:-1px; border-top-width:2px; border-left-width:2px; }
.cw::after { bottom:-1px; right:-1px; border-bottom-width:2px; border-right-width:2px; }
.cw-top { display:flex; align-items:center; gap:14px; flex-wrap:wrap; }
.cw-badge { display:inline-block; padding:6px 18px; border:1px solid var(--c); color:var(--c) !important; letter-spacing:0.28em; text-transform:uppercase; font-weight:600; font-size:0.86rem;
  background:linear-gradient(180deg, transparent, rgba(255,255,255,0.03)); box-shadow:0 0 22px -6px var(--c), inset 0 0 14px -10px var(--c); }
.cw-meta { color:#7d7d7d !important; font-size:0.7rem; letter-spacing:0.18em; text-transform:uppercase; }
.cw-meta i { display:inline-block; width:1px; height:10px; background:#333; margin:0 10px; vertical-align:middle; }
.cw .cw-answer { margin:20px 0 8px !important; font-size:1.02rem; line-height:1.75; font-weight:300; }
.cw-why { border-left:2px solid var(--c); background:rgba(255,255,255,0.025); padding:10px 14px; margin:14px 0; font-size:0.9rem; line-height:1.6; }
.cw-note { color:#7d7d7d !important; font-size:0.74rem; letter-spacing:0.06em; margin:2px 0 14px; }
.cw-label { display:block; margin:18px 0 8px; color:#8a8a8a !important; font-size:0.66rem; letter-spacing:0.3em; text-transform:uppercase; font-weight:500; }
.cw-label::after { content:""; display:inline-block; vertical-align:middle; margin-left:12px; width:46px; height:1px; background:#2e2e2e; }
.cw ul.cw-list { list-style:none; margin:0; padding:0; }
.cw ul.cw-list li { position:relative; padding:7px 0 7px 22px; border-bottom:1px solid #161616; font-size:0.94rem; line-height:1.6; }
.cw ul.cw-list li:last-child { border-bottom:0; }
.cw ul.cw-list li::before { content:"\25B8"; position:absolute; left:2px; top:7px; color:#ff2b2b; font-size:0.8rem; }
.cw-chip { display:inline-block; padding:1px 8px; margin:1px 2px; border:1px solid #3a3a3a; background:#0c0c0c; font-family:'JetBrains Mono','Courier New',monospace; font-size:0.74rem;
  color:#d8d8d8 !important; letter-spacing:0.02em; transition:border-color 0.2s ease; }
.cw-chip:hover { border-color:#ff2b2b; }
.cw-warn { color:#ffb000 !important; margin-top:14px; font-size:0.82rem; }

/* retrieved chunks */
.cw-hit { position:relative; border:1px solid #1f1f1f; background:#050505; padding:14px 16px 14px 18px; margin:12px 0; transition:border-color 0.2s ease; }
.cw-hit:hover { border-color:#3a3a3a; }
.cw-hit.on { border-color:#5a1414; background:linear-gradient(90deg, rgba(255,43,43,0.06), #050505 40%); }
.cw-hit.on::before { content:""; position:absolute; left:-1px; top:-1px; bottom:-1px; width:3px; background:#ff2b2b; box-shadow:0 0 14px #ff2b2b; }
.cw-hit-head { display:flex; align-items:baseline; gap:12px; flex-wrap:wrap; }
.cw-rank { font-family:'JetBrains Mono','Courier New',monospace; color:#555 !important; font-size:0.8rem; }
.cw-id { font-family:'JetBrains Mono','Courier New',monospace; font-size:0.88rem; font-weight:500; }
.cw-tag { color:#ff2b2b !important; font-weight:600; letter-spacing:0.22em; text-transform:uppercase; font-size:0.62rem; }
.cw-meta2 { color:#7d7d7d !important; font-size:0.74rem; margin:4px 0 0; }
.cw-bar { position:relative; height:3px; background:#1a1a1a; margin:10px 0 4px; }
.cw-bar > span { position:absolute; left:0; top:0; bottom:0; background:linear-gradient(90deg, #7a1515, #ff2b2b); }
.cw-bar > em { position:absolute; top:-4px; bottom:-4px; width:1px; background:#f2f2f2; opacity:0.7; }
.cw-score { color:#8a8a8a !important; font-size:0.68rem; letter-spacing:0.14em; text-transform:uppercase; }
.cw-body { font-size:0.88rem; line-height:1.65; margin-top:10px; color:#cfcfcf !important; }
.cw-gate { color:#9a9a9a !important; font-size:0.8rem; letter-spacing:0.08em; margin-bottom:6px; }
.cw-gate b { color:#f2f2f2 !important; }

/* claim verification */
.cw-meter { height:4px; background:#1a1a1a; margin:12px 0 16px; position:relative; }
.cw-meter > span { position:absolute; left:0; top:0; bottom:0; background:linear-gradient(90deg, #ff2b2b, #f2f2f2); }
.cw-claim { display:grid; grid-template-columns:26px 1fr; gap:10px; padding:11px 0; border-top:1px solid #1a1a1a; }
.cw-claim .mark { font-size:1rem; line-height:1.4; }
.cw-claim.ok .mark { color:#f2f2f2 !important; }
.cw-claim.bad .mark, .cw-claim.bad .st { color:#ff2b2b !important; }
.cw-claim .st { font-size:0.64rem; letter-spacing:0.22em; text-transform:uppercase; }
.cw-claim .sub { color:#7d7d7d !important; font-size:0.7rem; letter-spacing:0.1em; margin-top:3px; }
.cw-claim .txt { font-size:0.92rem; line-height:1.55; }
@media (max-width:720px) { .sam-title { font-size:1.4rem; letter-spacing:0.3em; } .sam-status { display:none; } .cw { padding:16px; } }
"""
EXAMPLES = [
    ["I bought a Samsung refrigerator 10 days ago. Can I return it, and will I be charged a fee?"],  # normal
    ["I bought a gift card at Walmart. Can I return it for a refund?"],  # exception-clause case
    ["Does Netflix offer a student discount?"],  # in-domain, not covered by the corpus
    ["What is the capital of Australia?"],  # out of scope
]


# ------------------------------------------------------------------------------------------------ logic
class Assistant:
    """Retrieve -> gate -> generate -> guardrails -> verify, for one question at a time."""

    def __init__(self, retriever, generator, verifier=None, has_adapter: bool = False):
        self.retriever, self.generator, self.verifier, self.has_adapter = retriever, generator, verifier, has_adapter
        self.text = {c.chunk_id: c for c in retriever.chunks}
        self._lock = threading.Lock()  # the adapter switch is a context manager on shared weights: one request at a time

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


def build_ui(assistant: Assistant, default_tau: float):
    import gradio as gr

    def run(question, model, mode, k, tau, repair, verify):
        res = assistant.ask(question, use_adapter=(model == "LoRA adapter"), mode=mode, k=int(k), tau=float(tau), repair=repair, verify=verify)
        raw = res["rec"]["parsed"] if "rec" in res else None
        return render_verdict(res), render_chunks(res, assistant.text), render_claims(res), raw or {}

    with gr.Blocks(title="CLAUSEWISE // policy analysis") as demo:
        gr.HTML(f"<style>{CSS}</style>" + HEADER_HTML)  # inline style tag works on every Gradio version (css= moved to launch() in 6.x)
        with gr.Row():
            with gr.Column(scale=2):
                question = gr.Textbox(label="Query", lines=3, placeholder="I bought headphones from Daraz 10 days ago and opened the box. Can I return them?")
                go = gr.Button("Analyse", variant="primary")
                gr.Examples(EXAMPLES, inputs=[question], label="Examples: normal, exception clause, not covered, out of scope")
            with gr.Column(scale=1):
                gr.HTML('<span class="cw-label" style="margin-top:2px">Parameters</span>')
                model = gr.Radio(["LoRA adapter", "Base model"] if assistant.has_adapter else ["Base model"], value="LoRA adapter" if assistant.has_adapter else "Base model", label="Model")
                mode = gr.Radio(["hybrid", "dense", "bm25"], value="hybrid", label="Retrieval mode")
                k = gr.Slider(1, 8, value=4, step=1, label="Top-k chunks")
                tau = gr.Slider(0.0, 1.0, value=default_tau, step=0.01, label="Refusal threshold tau (min cosine similarity to answer; 0 = gate off)")
                repair = gr.Checkbox(True, label="Allow one repair retry if the output is invalid")
                verify = gr.Checkbox(assistant.verifier is not None, label="Verify claims with the NLI model", interactive=assistant.verifier is not None)
        with gr.Tabs():
            with gr.Tab("Answer"):
                out_verdict = gr.HTML()
            with gr.Tab("Retrieved chunks"):
                out_chunks = gr.HTML()
            with gr.Tab("Claim verification"):
                out_claims = gr.HTML()
            with gr.Tab("Raw JSON"):
                out_json = gr.JSON()
        inputs, outputs = [question, model, mode, k, tau, repair, verify], [out_verdict, out_chunks, out_claims, out_json]
        go.click(run, inputs, outputs)
        question.submit(run, inputs, outputs)
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None, help="path to the trained LoRA adapter (omit for the base model only)")
    ap.add_argument("--tau", type=float, default=None, help="default refusal threshold (default: configs/phase2.yaml)")
    ap.add_argument("--share", action="store_true", help="public link (Colab)")
    ap.add_argument("--no-verify", action="store_true", help="do not load the NLI verifier")
    ap.add_argument("--smoke", action="store_true", help="stub model + hashing embedder on the smoke index (CPU, no downloads)")
    ap.add_argument("--check", action="store_true", help="answer one example, print the outcome and exit (no UI)")
    args = ap.parse_args()

    from phase2_rag.chunk import load_config

    tau = args.tau if args.tau is not None else float(load_config()["guardrail"]["tau"])
    assistant = build_assistant(args)
    if args.check:
        res = assistant.ask(EXAMPLES[0][0], use_adapter=True, tau=0.0 if args.smoke else tau)
        print(res["outcome"], res["rec"]["final"]["eligibility"], res["rec"]["final"]["citations"])
        return
    build_ui(assistant, tau).launch(share=args.share)


if __name__ == "__main__":
    main()
