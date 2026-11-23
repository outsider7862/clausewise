import collections

import pytest

from phase2_rag.chunk import _windows, build_stream, chunk_document, word_offsets
from phase2_rag.ingest import (
    Block, chrome_reason, html_blocks, normalize, pdf_blocks, promote_title_lines, sectionize, slugify,
    split_inline_heading, txt_blocks,
)


# ------------------------------------------------------------------------------------------------ cleaning
def test_normalize_removes_zero_width_and_collapses_space():
    assert normalize("Re​fund policy \n\t applies﻿") == "Refund policy applies"


def test_shop_header_with_personal_data_is_dropped_but_legal_prose_is_kept():
    assert chrome_reason("Deliver to Jane Doe Springfield 12345") == "personal_data"
    assert chrome_reason("Hello, Jane Search Amazon") == "personal_data"
    assert chrome_reason("We will deliver to you at the address on your order within five business days.") is None


def test_all_caps_legal_text_is_content_not_menu():
    liability = "ANY INDIRECT, SPECIAL, INCIDENTAL, PUNITIVE, EXEMPLARY, OR CONSEQUENTIAL DAMAGES, OR LOSS OF PROFITS"
    assert chrome_reason(liability) is None
    menu = "Home Discovery Queue Wishlist Points Shop News Charts"
    assert chrome_reason(menu) == "menu_like"
    assert chrome_reason("Hardware Software Sales Support Internet Services Intellectual Property More Resources", heading=True) is None


def test_navigation_and_footer_and_junk_are_chrome():
    assert chrome_reason("Yes No Back to top Customer Service About Amazon Gift Cards Registry Buy Again") in ("navigation", "chrome_phrase")
    assert chrome_reason("Customer Service About Amazon Gift Cards Registry Buy Again Browsing History") == "navigation"
    assert chrome_reason("© 2026 Best Buy. All rights reserved.") == "footer"
    assert chrome_reason("undefined") == "junk"


# ------------------------------------------------------------------------------------------------ headings and sections
def test_inline_headings_numbered_lettered_and_caps():
    assert split_inline_heading("4.3 Liability for Content . Under no circumstances will Zoom be liable.") == ("4.3 Liability for Content", "Under no circumstances will Zoom be liable.")
    assert split_inline_heading("a. Mass Action Waiver. The parties agree to waive mass actions.") == ("a. Mass Action Waiver", "The parties agree to waive mass actions.")
    h, rest = split_inline_heading("ELECTRONIC COMMUNICATIONS When you use Amazon Services you may be contacted.")
    assert h == "Electronic Communications" and rest.startswith("When you use")
    assert split_inline_heading("This is a normal sentence that happens to begin with a capital letter.") is None


def _sections(blocks):
    return sectionize(blocks, "acme", "Acme returns", collections.Counter())


def test_section_ids_use_clause_numbers_slugs_and_unique_suffixes():
    blocks = [
        Block("1. Returns", "heading", 1), Block("You may return items within 30 days of delivery.", "para"),
        Block("1.1 Exceptions", "heading", 2), Block("Final sale items cannot be returned under any circumstance.", "para"),
        Block("Late Fees", "heading", 1), Block("A late fee applies when the return is not dropped off by the date.", "para"),
        Block("Late Fees", "heading", 1), Block("A second late fee paragraph about carriers and pickup dates here.", "para"),
    ]
    secs = _sections(blocks)
    assert [s.section_id for s in secs] == ["acme/1", "acme/1.1", "acme/late-fees", "acme/late-fees-2"]
    assert secs[1].section_path == "1. Returns > 1.1 Exceptions"


def test_lettered_subsections_are_siblings_under_their_number():
    blocks = [Block("2. Arbitration", "heading", 1), Block("Disputes go to arbitration under these rules.", "para"),
              Block("a. Mass Action Waiver. You waive mass actions in every dispute with the company.", "para"),
              Block("b. Dispute Procedure. Send a written notice before starting any arbitration case.", "para")]
    ids = [s.section_id for s in _sections(blocks)]
    assert ids == ["acme/2", "acme/2.a", "acme/2.b"]


def test_text_before_the_first_heading_gets_the_document_title_and_tiny_sections_are_dropped():
    secs = _sections([Block("Welcome. These terms govern your purchases from Acme and its affiliates.", "para"),
                      Block("Short", "heading", 1), Block("ok", "para")])
    assert secs[0].section_path == "Acme returns" and len(secs) == 1


# ------------------------------------------------------------------------------------------------ parsers
def test_html_parser_reads_headings_lists_and_drops_scripts(tmp_path):
    p = tmp_path / "x.html"
    p.write_text("<html><body><nav>Menu Menu Menu</nav><main><h1>Returns</h1><p>Items may be returned within 30 days.</p>"
                 "<h2>Exceptions</h2><ul><li>Final sale items</li></ul><script>var a=1;</script></main></body></html>", encoding="utf-8")
    kinds = [(b.kind, b.text) for b in html_blocks(p)]
    assert ("heading", "Returns") in kinds and ("li", "Final sale items") in kinds
    assert not any("Menu" in t or "var a" in t for _, t in kinds)


def test_text_file_one_element_per_line_vs_blank_line_paragraphs(tmp_path):
    web = tmp_path / "web.txt"
    web.write_text("Return Policy\nItems may be returned within thirty days of delivery.\nRefund Timeline\n"
                   "Refunds are issued within ten business days of receiving the item.\n", encoding="utf-8")
    kinds = [b.kind for b in txt_blocks(web)]
    assert kinds == ["heading", "para", "heading", "para"]
    wrapped = tmp_path / "wrapped.txt"
    wrapped.write_text("Items may be returned within thirty days of\ndelivery when they are unused.\n\nRefunds are issued within ten\nbusiness days of receipt.\n", encoding="utf-8")
    assert [b.kind for b in txt_blocks(wrapped)] == ["para", "para"]


def test_title_lines_are_promoted_only_before_prose():
    blocks = [Block("Your Responsibilities", "para"), Block("Keep your password safe and do not share your account with anyone else.", "para"),
              Block("Bank Deposit", "para"), Block("ok", "para")]
    assert promote_title_lines(blocks) == 1 and blocks[0].kind == "heading" and blocks[2].kind == "para"


def test_pdf_parser_finds_bold_headings_and_hyphenated_words(tmp_path):
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 80), "Return Window", fontsize=18, fontname="hebo")  # Helvetica-Bold
    page.insert_text((72, 120), "Items can be returned within thirty days of purchase when they are", fontsize=11)
    page.insert_text((72, 136), "unused and in the original packaging.", fontsize=11)
    path = tmp_path / "t.pdf"
    doc.save(path)
    blocks = pdf_blocks(path)
    assert blocks[0].kind == "heading" and blocks[0].text == "Return Window"
    assert any("original packaging" in b.text for b in blocks if b.kind == "para")


def test_slugify_is_ascii_and_bounded():
    assert slugify("Late fee & Refunds: What's covered?") == "late-fee-refunds-what-s-covered"
    assert len(slugify("x" * 200)) <= 70


# ------------------------------------------------------------------------------------------------ chunking
def _doc(n_sections=3, words=60):
    return [{"doc_id": "acme", "company": "Acme", "policy_type": "returns", "section_id": f"acme/{i}", "section_path": f"Section {i}",
             "page": 1, "text": " ".join(f"w{i}x{j}" for j in range(words))} for i in range(1, n_sections + 1)]


def test_windows_cover_all_tokens_with_overlap_and_end_at_the_last_token():
    w = _windows(100, 40, 10)
    assert w[0] == (0, 40) and w[-1][1] == 100
    assert all(b[0] == a[0] + 30 for a, b in zip(w[:-2], w[1:-1]))  # stride = size - overlap
    assert _windows(30, 40, 10) == [(0, 30)]


def test_fixed_chunks_keep_text_equal_to_the_stream_slice_and_ids_are_sequential():
    sections = _doc(3, 60)
    chunks = chunk_document(sections, {"kind": "fixed", "size": 50, "overlap": 10}, word_offsets)
    stream, _ = build_stream(sections)
    assert [c.chunk_id for c in chunks] == [f"acme_Chunk{i}" for i in range(1, len(chunks) + 1)]
    assert all(c.text == stream[c.char_start:c.char_end] for c in chunks)
    assert all(c.n_tokens <= 50 for c in chunks)
    assert any(len(c.section_ids) > 1 for c in chunks)  # a window straddles a section boundary
    assert all(c.section_id in c.section_ids for c in chunks)


def test_structure_chunks_follow_sections_and_split_only_long_ones():
    sections = _doc(2, 40) + [dict(_doc(1, 400)[0], section_id="acme/long", section_path="Long")]
    cfg = {"kind": "structure", "max_tokens": 100, "window": 80, "overlap": 10, "min_tokens": 20}
    chunks = chunk_document(sections, cfg, word_offsets)
    assert [c.section_id for c in chunks[:2]] == ["acme/1", "acme/2"]  # short sections stay whole
    long = [c for c in chunks if c.section_id == "acme/long"]
    assert len(long) > 1 and all(c.n_tokens <= 80 for c in long)
    assert long[1].char_start < long[0].char_end  # overlap inside the long section


def test_structure_merges_tiny_sections_into_a_neighbour():
    sections = _doc(1, 60) + [dict(_doc(1, 5)[0], section_id="acme/tiny", section_path="Tiny")] + [dict(_doc(1, 60)[0], section_id="acme/after", section_path="After")]
    cfg = {"kind": "structure", "max_tokens": 200, "window": 100, "overlap": 10, "min_tokens": 20}
    chunks = chunk_document(sections, cfg, word_offsets)
    assert len(chunks) == 2 and set(chunks[1].section_ids) == {"acme/tiny", "acme/after"}
    assert chunks[1].section_id == "acme/after"  # the larger share of tokens decides the primary section


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError):
        chunk_document(_doc(1), {"kind": "magic"}, word_offsets)
