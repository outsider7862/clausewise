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
# Person of Interest; CSS only, no assets from the show). Every custom colour is forced with !important so Gradio's own styles cannot wash it out.
INK, MUTED, RED, AMBER, LINE = "#f2f2f2", "#9a9a9a", "#ff2b2b", "#ffb000", "#2b2b2b"
BADGE = {  # eligibility -> (colour, label)
    "Yes": ("#f2f2f2", "Yes"),
    "No": (RED, "No"),
    "Conditional": (AMBER, "Conditional"),
    "NotApplicable": ("#7fb2ff", "Informational"),
    "InsufficientEvidence": ("#8a8a8a", "Insufficient evidence"),
}
CARD = f"font-family:'Helvetica Neue',Arial,sans-serif;background:#000;color:{INK}!important;border:1px solid {LINE};padding:14px 16px;letter-spacing:0.02em"
STYLE = (f"<style>.cw, .cw p, .cw li, .cw b, .cw td, .cw th, .cw div {{color:{INK}!important;}} .cw table, .cw td, .cw th {{background:transparent;border-color:{LINE};}} "
         ".cw {animation:sam-in 0.45s ease-out;} @keyframes sam-in {from {opacity:0;transform:translateY(4px);} to {opacity:1;transform:none;}}</style>")
LABEL = f"letter-spacing:0.2em;text-transform:uppercase;font-size:0.75em;color:{MUTED}!important"
CITED_TAG = f' <span style="color:{RED}!important;font-weight:600;letter-spacing:0.18em;text-transform:uppercase;font-size:0.75em">cited</span>'
HEADER_HTML = (
    '<div class="sam-head"><svg width="38" height="34" viewBox="0 0 38 34"><polygon points="19,3 35,31 3,31" fill="none" stroke="#ff2b2b" stroke-width="2.6"/></svg>'
    '<div><div class="sam-title">CLAUSEWISE<span class="sam-cursor">_</span></div>'
    '<div class="sam-sub">POLICY ANALYSIS SYSTEM &nbsp;//&nbsp; QUERY INTERFACE</div></div></div>'
    '<div class="sam-note">ANSWERS ARE DERIVED ONLY FROM THE RETRIEVED POLICY TEXT AND CITE THE CHUNKS THEY USE. WHEN THE POLICIES DO NOT COVER A QUESTION, THE SYSTEM REFUSES.</div>')
CSS = """
:root, .dark, .gradio-container {
  --body-background-fill:#000; --background-fill-primary:#000; --background-fill-secondary:#070707;
  --block-background-fill:#050505; --block-border-color:#2b2b2b; --block-border-width:1px; --block-label-background-fill:#000;
  --body-text-color:#f2f2f2; --body-text-color-subdued:#9a9a9a; --block-label-text-color:#9a9a9a; --block-title-text-color:#9a9a9a;
  --input-background-fill:#000; --input-border-color:#2b2b2b; --input-border-color-focus:#ff2b2b;
  --border-color-primary:#2b2b2b; --border-color-accent:#ff2b2b; --color-accent:#ff2b2b; --color-accent-soft:#1a0000;
  --button-primary-background-fill:#ff2b2b; --button-primary-background-fill-hover:#ff5a5a; --button-primary-text-color:#000;
  --button-primary-border-color:#ff2b2b; --button-secondary-background-fill:#000; --button-secondary-text-color:#f2f2f2;
  --button-secondary-border-color:#3a3a3a; --slider-color:#ff2b2b; --checkbox-background-color-selected:#ff2b2b;
  --checkbox-border-color-selected:#ff2b2b; --radio-circle:#ff2b2b; --table-even-background-fill:#000; --table-odd-background-fill:#070707;
  --radius-xs:0; --radius-sm:0; --radius-md:0; --radius-lg:0; --radius-xl:0; --shadow-drop:none; --shadow-drop-lg:none;
}
body, .gradio-container { background:#000 !important; font-family:'Helvetica Neue', Arial, sans-serif !important; }
.gradio-container label span, .gradio-container .block-title, .gradio-container .label-wrap span { text-transform:uppercase; letter-spacing:0.16em; font-size:0.74rem !important; }
.gradio-container button.primary { text-transform:uppercase; letter-spacing:0.28em; font-weight:700; }
.gradio-container .tab-nav button, .gradio-container [role=tab] { text-transform:uppercase; letter-spacing:0.18em; font-size:0.78rem; }
.gradio-container [role=tab][aria-selected=true] { color:#ff2b2b !important; border-color:#ff2b2b !important; }
textarea, input[type=text] { font-family:'Courier New', monospace !important; }
.sam-head { display:flex; align-items:center; gap:16px; margin:8px 0 4px; }
.sam-title { font-size:2.1rem; font-weight:300; letter-spacing:0.5em; color:#f2f2f2; }
.sam-sub { font-size:0.72rem; letter-spacing:0.38em; color:#9a9a9a; margin-top:2px; }
.sam-cursor { color:#ff2b2b; animation:sam-blink 1.1s steps(1) infinite; }
@keyframes sam-blink { 50% { opacity:0; } }
.sam-note { font-size:0.68rem; letter-spacing:0.2em; color:#7a7a7a; border-top:1px solid #2b2b2b; border-bottom:1px solid #2b2b2b; padding:8px 0; margin:10px 0 14px; }
footer { opacity:0.35; }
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
CHIP = f'<span style="border:1px solid #8a8a8a;padding:0 5px;font-size:0.8em;font-family:\'Courier New\',monospace;color:#d8d8d8!important">{{}}</span>'


def _cite_chips(text: str) -> str:
    """Escape text and turn [chunk_id] marks into small chips."""
    return INLINE_CITATION.sub(lambda m: CHIP.format(m.group(1)), html.escape(text))


def render_verdict(result: dict) -> str:
    if "error" in result:
        return f'<div style="color:{RED}!important;letter-spacing:0.12em">{html.escape(result["error"])}</div>'
    rec, (kind, why) = result["rec"], result["outcome"]
    final = rec["final"]
    colour, label = BADGE.get(final["eligibility"], (MUTED, final["eligibility"]))
    parts = [
        STYLE + f'<div class="cw" style="{CARD}">',
        f'<span style="border:1px solid {colour};color:{colour}!important;padding:3px 14px;letter-spacing:0.24em;text-transform:uppercase;font-weight:600;font-size:0.9em">{html.escape(label)}</span>',
        f' <span style="color:{MUTED}!important;font-size:0.78em;letter-spacing:0.12em;text-transform:uppercase">{html.escape(result["model"])} &middot; {result["seconds"]:.1f}s</span>',
        f'<p style="margin:14px 0;line-height:1.55">{_cite_chips(final["answer"])}</p>',
    ]
    if kind in ("gate", "model_refused", "degraded"):
        parts.append(f'<div style="border-left:3px solid {colour};background:#0b0b0b;padding:8px 12px;margin:8px 0">{html.escape(why)}</div>')
    else:
        parts.append(f'<div style="color:{MUTED}!important;font-size:0.8em;margin-bottom:8px">{html.escape(why)}</div>')
    for title, items in (("Conditions", final["conditions"]), ("Exceptions", final["exceptions"])):
        if items:
            parts.append(f'<b style="{LABEL}">{title}</b><ul style="margin:6px 0 12px 18px">' + "".join(f"<li>{_cite_chips(x)}</li>" for x in items) + "</ul>")
    if final["citations"]:
        parts.append(f'<b style="{LABEL}">Cited</b> ' + " ".join(CHIP.format(html.escape(c)) for c in final["citations"]))
    if rec.get("invented"):
        parts.append(f'<div style="color:{AMBER}!important;margin-top:8px;font-size:0.85em">Removed {len(rec["invented"])} citation(s) that were not in the retrieved set: {html.escape(", ".join(rec["invented"]))}</div>')
    parts.append("</div>")
    return "".join(parts)


def render_chunks(result: dict, text_by_id: dict, limit: int = 700) -> str:
    if "error" in result:
        return ""
    rec = result["rec"]
    cited = set(rec["final"]["citations"]) | set(rec.get("cited", []))
    rows = []
    for h in rec["retrieved"]:
        c = text_by_id.get(h["chunk_id"])
        is_cited = h["chunk_id"] in cited
        border = f"1px solid {RED};border-left:4px solid {RED}" if is_cited else f"1px solid {LINE}"
        meta = f"{html.escape(c.company)} | {html.escape(c.policy_type)} | {html.escape(c.section_path)}" if c else ""
        body = html.escape((c.text[:limit] + ("..." if len(c.text) > limit else "")) if c else "")
        rows.append(
            f'<div style="border:{border};padding:8px 12px;margin:8px 0;background:#050505;color:{INK}!important">'
            f'<div><b>#{h["rank"]} {html.escape(h["chunk_id"])}</b>{CITED_TAG if is_cited else ""}'
            f' <span style="color:{MUTED}!important;font-size:0.8em;letter-spacing:0.08em">score {h["score"]:.3f} &middot; cosine {h["dense_sim"]:.3f}</span></div>'
            f'<div style="color:{MUTED}!important;font-size:0.8em">{meta}</div><div style="font-size:0.9em;margin-top:6px;line-height:1.5">{body}</div></div>')
    head = f'<div style="color:{MUTED}!important;letter-spacing:0.08em">Best cosine similarity to any chunk: <b>{rec["max_dense_sim"]:.3f}</b> (threshold {rec["tau"]})</div>' if rec.get("tau") is not None else ""
    return STYLE + f'<div class="cw" style="{CARD}">' + head + "".join(rows) + "</div>"


def render_claims(result: dict) -> str:
    v = result.get("verification") if "error" not in result else None
    if v is None:
        return STYLE + f'<div class="cw" style="{CARD}">No claim verification for this answer (refusal, fallback, or verification switched off).</div>'
    if not v["claims"]:
        return STYLE + f'<div class="cw" style="{CARD}">The answer contained no checkable claims.</div>'
    rows = []
    for c in v["claims"]:
        ok = c["supported"]
        col = INK if ok else RED
        p = "no evidence" if c["p_entail"] is None else f'{c["p_entail"]:.2f}'
        rows.append(f'<tr style="border-top:1px solid {LINE}"><td style="padding:5px 8px;color:{col}!important">{"&#10003;" if ok else "&#9888;"}</td>'
                    f'<td style="padding:5px 8px;color:{col}!important;text-transform:uppercase;letter-spacing:0.1em;font-size:0.8em">{"supported" if ok else "NOT supported"}</td>'
                    f'<td style="padding:5px 8px">{html.escape(c["source"])}</td><td style="padding:5px 8px">{p}</td><td style="padding:5px 8px">{html.escape(c["claim"])}</td></tr>')
    frac = v["supported_frac"]
    return (STYLE + f'<div class="cw" style="{CARD}"><b>{sum(c["supported"] for c in v["claims"])} of {v["n_claims"]} claims supported by the text they cite</b>'
            f' ({frac:.0%}); checked by a local NLI model, independent of the answering model. Free-form answer sentences often score low even when correct, so read the flags as prompts to check, not verdicts.'
            f'<table style="border-collapse:collapse;margin-top:10px;width:100%"><tr style="text-align:left;color:{MUTED}"><th></th><th>status</th><th>from</th><th>p(entail)</th><th>claim</th></tr>{"".join(rows)}</table></div>')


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
