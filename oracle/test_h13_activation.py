import numpy as np
from silicon import h13_activation as act


def test_all_activation_transfers():
    with np.load(act.ARCHIVE) as data:
        assert len(list(act.vectors(data))) == 26
