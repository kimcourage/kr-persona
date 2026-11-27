"""PHQ-9 / GAD-7 subscale attributes: item assignment, band bounds and consistency with the total score."""
import json
import numpy as np
from krpersona import paths
from krpersona.blocks import health as HM


def test_items_and_bounds():
    S = HM.SUBSCALES
    assert [k + 1 for k in S['kr_depression_cogaff_level'][0]] == [1, 2, 6, 7, 8, 9]
    assert [k + 1 for k in S['kr_depression_somatic_level'][0]] == [3, 4, 5]
    assert [k - 8 for k in S['kr_anxiety_cogemo_level'][0]] == [1, 2, 3, 7]
    assert [k - 8 for k in S['kr_anxiety_somatic_level'][0]] == [4, 5, 6]
    assert S['kr_depression_cogaff_level'][1] == [4, 7, 10, 14]
    assert S['kr_depression_somatic_level'][1] == [2, 4, 5, 7]
    assert S['kr_anxiety_cogemo_level'][1] == [3, 6, 9]
    assert S['kr_anxiety_somatic_level'][1] == [3, 5, 7]
    # each scale's items split into exactly its two subscales
    assert sorted(S['kr_depression_cogaff_level'][0] + S['kr_depression_somatic_level'][0]) == list(range(9))
    assert sorted(S['kr_anxiety_cogemo_level'][0] + S['kr_anxiety_somatic_level'][0]) == list(range(9, 16))


def test_same_item_mean_as_total_cuts():
    for a, (pos, lo, labs, _) in HM.SUBSCALES.items():
        K, cuts = (9, HM.PHQ_CUTS) if pos[0] < 9 else (7, HM.GAD_CUTS)
        k = len(pos)
        for score in range(3 * k + 1):
            band = int(np.digitize(score, lo))
            assert band == sum(score / k >= c / K - 1e-12 for c in cuts)
        assert len(labs) == len(cuts) + 1


def test_scores_sum_to_total_and_labels():
    rng = np.random.default_rng(0); Y = rng.integers(0, 4, (2000, 16))
    B = HM.subscale_bands(Y)
    assert np.array_equal(B['kr_depression_cogaff_level'][0] + B['kr_depression_somatic_level'][0], Y[:, :9].sum(1))
    assert np.array_equal(B['kr_anxiety_cogemo_level'][0] + B['kr_anxiety_somatic_level'][0], Y[:, 9:].sum(1))
    for a, (score, lab) in B.items():
        assert set(lab) <= set(HM.SUBSCALES[a][2])


def test_dimension_catalog_entries():
    dims = {d['id']: d for d in json.load(open(paths.ROOT / 'krpersona' / 'render' / 'dimensions_kr.json', encoding='utf-8'))['dimensions']}
    for a, (_, _, labs, _) in HM.SUBSCALES.items():
        assert dims[a]['values'] == labs and dims[a]['category'] == 'Health: Mental'
