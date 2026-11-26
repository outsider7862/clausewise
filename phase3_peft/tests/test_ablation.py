from types import SimpleNamespace

from phase2_rag.chunk import Chunk
from phase2_rag.retrieve import Hit, Retrieval
from phase3_peft import ablation as ab


def test_paired_bootstrap_detects_a_clear_gain_and_a_tie():
    gain = ab.paired_bootstrap([0.0] * 20, [1.0] * 20)
    assert gain["mean_diff"] == 1.0 and gain["ci95"] == [1.0, 1.0]
    tie = ab.paired_bootstrap([0.0, 1.0] * 10, [1.0, 0.0] * 10)
    assert tie["mean_diff"] == 0.0 and tie["ci95"][0] < 0 < tie["ci95"][1]


def test_retrieval_cache_round_trip_reuses_entries(tmp_path):
    chunks = [Chunk(f"d_Chunk{i}", "d", "Acme", "returns", f"d/s{i}", [f"d/s{i}"], "p", 1, 0, 1, 3, "t") for i in range(1, 4)]
    calls = []

    class R:
        def __init__(self):
            self.chunks = chunks

        def search(self, q, k, mode):
            calls.append(q)
            return Retrieval(q, mode, [Hit(chunks[i], i + 1, 1.0 - i / 10, 0.9 - i / 10) for i in range(k)], 0.9)

    bench = [{"id": "t-001", "question": "q1"}, {"id": "t-002", "question": "q2"}]
    path = tmp_path / "cache.jsonl"
    first = ab.retrieve_cached(R(), bench, "test", "structure", "hybrid", 2, path)
    second = ab.retrieve_cached(R(), bench, "test", "structure", "hybrid", 2, path)
    assert len(calls) == 2  # the second call was served from the file
    assert [h.chunk.chunk_id for h in first["t-001"].hits] == [h.chunk.chunk_id for h in second["t-001"].hits] == ["d_Chunk1", "d_Chunk2"]
    assert second["t-002"].max_dense_sim == 0.9
