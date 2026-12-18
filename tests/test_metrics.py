from hybridrank.evaluator import compute_metrics


def test_compute_metrics_rank_one():
    texts = ["BM25 excels at exact keyword matches.", "Unrelated sentence."]
    hit, rr = compute_metrics(texts, ["BM25", "exact keyword"])
    assert hit == 1.0
    assert rr == 1.0


def test_compute_metrics_rank_two():
    texts = ["Nothing here.", "Mean Reciprocal Rank gives 0.5 at rank 2."]
    hit, rr = compute_metrics(texts, ["Mean Reciprocal Rank", "0.5"])
    assert hit == 1.0
    assert rr == 0.5


def test_compute_metrics_miss():
    texts = ["Alpha", "Beta"]
    hit, rr = compute_metrics(texts, ["gamma"])
    assert hit == 0.0
    assert rr == 0.0
