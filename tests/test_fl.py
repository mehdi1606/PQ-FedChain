import numpy as np

from src.pqfc import data, fl


def test_dataset_files_and_shapes():
    total = 0
    for s in data.SITES:
        X, y = data.load_site(s)
        assert X.shape[1] == len(data.FEATURES) == 13
        total += len(y)
    assert total == 920


def test_secure_equals_plain_within_fixed_point_error():
    wp, _ = fl.run_federation(3, fl.PlainAggregation(), rounds=3)
    ws, _ = fl.run_federation(3, fl.SecureAggregation(4), rounds=3)
    assert np.max(np.abs(wp - ws)) < 1e-8
