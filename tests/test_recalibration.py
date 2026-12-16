import numpy as np

from voiceguard.eval_itw import recalibration_study, speaker_split


def data(seed=0):
    rng = np.random.default_rng(seed)
    speakers = np.repeat(np.arange(30), 80)
    y = rng.integers(0, 2, len(speakers))
    # scores that rank well but are badly calibrated (shifted towards "fake")
    raw = 1 / (1 + np.exp(-(2.5 * (y - 0.5) + 2.0 + rng.normal(0, 1, len(y)))))
    return raw, y, speakers


def test_speaker_split_is_disjoint():
    raw, y, spk = data()
    cal, ev = speaker_split(spk, y, 100, np.random.default_rng(1))
    assert len(cal) >= 100 and not set(spk[cal]) & set(spk[ev]) and set(y[cal]) == {0, 1}


def test_recalibration_lowers_cllr_towards_min():
    raw, y, spk = data()
    r = recalibration_study(raw, y, spk, sizes=(200,), reps=5)["200"]
    assert r["cllr"]["mean"] < 1.0 and r["cllr"]["mean"] >= r["min_cllr"]["mean"] - 0.05
