from phase2_rag import verify_claims as vc


class Stub:
    threshold = 0.5

    def __init__(self, p):
        self.p, self.seen = p, []

    def entail_probs(self, pairs):
        self.seen += pairs
        return [self.p(h) for _, h in pairs]


ANSWER = {"eligibility": "Conditional", "answer": "You can return it within 30 days [a_Chunk1]. Opened items are excluded [a_Chunk2].",
          "conditions": ["The item is unused [a_Chunk1]"], "exceptions": ["Final sale items are excluded [a_Chunk2]", "ok [a_Chunk2]"], "citations": ["a_Chunk1", "a_Chunk2"]}


def test_split_claims_separates_sentences_strips_citations_and_keeps_cited_ids():
    cl = vc.split_claims(ANSWER)
    assert [c["source"] for c in cl] == ["answer", "answer", "condition", "exception"]  # "ok [..]" is too short to be a claim
    assert cl[0]["claim"] == "You can return it within 30 days." and cl[0]["cited"] == ["a_Chunk1"]
    assert "[" not in " ".join(c["claim"] for c in cl)


def test_each_claim_is_checked_against_its_own_cited_chunk():
    v = Stub(lambda h: 0.9 if "30 days" in h else 0.1)
    res = vc.verify_answer(v, ANSWER, {"a_Chunk1": "Returns within 30 days.", "a_Chunk2": "Final sale items excluded."})
    premises = {h: p for p, h in v.seen}
    assert premises["You can return it within 30 days."] == "Returns within 30 days."
    assert premises["Final sale items are excluded"] == "Final sale items excluded."
    assert res["n_claims"] == 4 and res["supported_frac"] == 0.25


def test_claim_without_readable_evidence_counts_as_unsupported():
    res = vc.verify_answer(Stub(lambda h: 0.99), {"answer": "The refund is paid in 5 days [x_Chunk9].", "conditions": [], "exceptions": []}, {})
    assert res["supported_frac"] == 0.0 and res["claims"][0]["p_entail"] is None


def test_uncited_claim_is_checked_against_all_cited_chunks():
    v = Stub(lambda h: 0.9)
    vc.verify_answer(v, {"answer": "Returns take 30 days. Refunds follow after the return [a_Chunk2].", "conditions": [], "exceptions": []}, {"a_Chunk2": "Refunds follow returns."})
    assert v.seen[0][0] == "Refunds follow returns."


def test_claims_without_inline_marks_fall_back_to_the_citations_list():
    v = Stub(lambda h: 0.9)
    res = vc.verify_answer(v, {"answer": "Returns take 30 days.", "conditions": ["The item is unused"], "exceptions": [], "citations": ["a_Chunk1"]},
                           {"a_Chunk1": "Returns take 30 days if unused."})
    assert res["n_claims"] == 2 and all(c["p_entail"] == 0.9 for c in res["claims"])


def test_best_window_of_a_long_chunk_decides_not_the_whole_chunk():
    long_chunk = "Shipping is free. Returns are accepted within 30 days. Gift cards cannot be returned. Contact support for help."
    seen = {}

    class Picky(Stub):
        def entail_probs(self, pairs):
            seen["n"] = len(pairs)
            return [0.9 if "within 30 days" in p else 0.05 for p, _ in pairs]

    res = vc.verify_answer(Picky(None), {"answer": "Returns are accepted within 30 days [a_Chunk1].", "conditions": [], "exceptions": []}, {"a_Chunk1": long_chunk})
    assert seen["n"] == 3 and res["supported_frac"] == 1.0  # three two-sentence windows; one of them entails the claim
    assert vc.premise_windows("One. Two.") == ["One. Two."]
