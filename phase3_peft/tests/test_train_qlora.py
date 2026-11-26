import copy

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from phase3_peft import train_qlora as tq


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", local_files_only=True)
    except Exception:
        pytest.skip("Qwen tokenizer not in the local cache")


def msgs(answer="{\"eligibility\": \"Yes\"}"):
    return [{"role": "system", "content": "You are a policy assistant."}, {"role": "user", "content": "Policy excerpts: [d_Chunk1] text. Question: can I return it?"},
            {"role": "assistant", "content": answer}]


def test_loss_is_masked_to_the_assistant_reply(tok):
    e = tq.encode_example(tok, msgs(), 512)
    kept = [t for t, l in zip(e["input_ids"], e["labels"]) if l != tq.IGNORE]
    assert tok.decode(kept) == "{\"eligibility\": \"Yes\"}<|im_end|>"  # reply plus end-of-turn, nothing from the prompt
    n_prompt = sum(1 for l in e["labels"] if l == tq.IGNORE)
    assert tok.decode(e["input_ids"][:n_prompt]).endswith("assistant\n")  # the model is trained from the generation prompt onward


def test_over_length_examples_are_dropped_not_truncated(tok):
    assert tq.encode_example(tok, msgs(), 20) is None


def test_masked_nll_ignores_masked_positions_and_shifts():
    logits = torch.zeros(1, 4, 5)
    logits[0, 0, 2] = 10.0  # position 0 predicts token 1 (label[1])
    labels = torch.tensor([[tq.IGNORE, 2, tq.IGNORE, tq.IGNORE]])
    low = float(tq.masked_nll_sum(logits, labels))
    labels_wrong = torch.tensor([[tq.IGNORE, 3, tq.IGNORE, tq.IGNORE]])
    assert low < 0.01 < float(tq.masked_nll_sum(logits, labels_wrong))
    assert float(tq.masked_nll_sum(logits, torch.full((1, 4), tq.IGNORE))) == 0.0


def test_epoch_groups_are_deterministic_and_cover_all_examples():
    a = tq.epoch_groups(10, 2, 2, seed=0, epoch=1)
    assert a == tq.epoch_groups(10, 2, 2, seed=0, epoch=1) and a != tq.epoch_groups(10, 2, 2, seed=0, epoch=2)
    flat = sorted(i for g in a for mb in g for i in mb)
    assert flat == list(range(10)) and tq.schedule_shape(10, 2, 2, 3) == (3, 9)


def test_resume_reproduces_an_uninterrupted_run(tok, tmp_path):
    import yaml
    from common.paths import REPO_ROOT

    cfg = yaml.safe_load((REPO_ROOT / "configs" / "phase3.yaml").read_text())
    cfg["training"].update(epochs=2, batch_size=1, grad_accum=2, save_every_steps=1, max_seq_len=512)
    cfg["training"]["lora"].update(r=4, alpha=8)
    rows = [{"messages": msgs(f"{{\"eligibility\": \"Yes\", \"n\": {i}}}")} for i in range(4)]
    full = tq.run_training(copy.deepcopy(cfg), rows, rows[:1], tok, tmp_path / "a", tmp_path / "ra", smoke=True)
    tq.run_training(copy.deepcopy(cfg), rows, rows[:1], tok, tmp_path / "b", tmp_path / "rb", smoke=True, max_steps=2)
    resumed = tq.run_training(copy.deepcopy(cfg), rows, rows[:1], tok, tmp_path / "b", tmp_path / "rb", smoke=True, resume=True)
    assert resumed["steps"] == full["steps"] == 4
    for (s1, l1), (s2, l2) in zip(full["history"]["train"], resumed["history"]["train"]):
        assert s1 == s2 and l1 == pytest.approx(l2, rel=1e-4)
