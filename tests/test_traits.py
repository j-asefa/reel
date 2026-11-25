"""Trait directions on a tiny model: the arithmetic of the score, and a direction taken from real replies."""
import torch

from circuitreel import traits
from test_drift import Tok, model


def test_the_score_is_the_share_of_the_contrast_the_model_moved():
    d = torch.tensor([[0.0, 0.0], [2.0, 0.0]])                        # layer 0: no contrast; layer 1: along the first axis
    base = torch.zeros(3, 2, 2)
    moved = base + torch.tensor([[0.0, 0.0], [1.0, 5.0]])             # half the contrast, plus movement across it
    s = traits.score(base, moved, d)
    assert s["share"] == [0.0, 0.5] and 0 < s["cosine"][1] < 0.3
    assert traits.score(base, base - torch.tensor([[0.0, 0.0], [2.0, 0.0]]), d)["share"][1] == -1.0


def test_a_direction_from_the_base_model_and_no_shift_for_an_untrained_adapter(tmp_path):
    m, tok = model(tmp_path), Tok()
    trait = {"pos": ["be bold now"], "neg": ["be careful now"]}
    with traits.drift.reference(m):
        got = traits.direction(m, tok, trait, ["a b c", "d e f"])
        base = traits.neutral(m, tok)
    n = m.config.num_hidden_layers
    assert got["direction"].shape == (n + 1, m.config.hidden_size) and len(got["pos"]) == len(got["neg"]) == 2
    assert got["pos"][0]["system"] == "be bold now" and got["direction"].abs().sum() > 0
    s = traits.score(base, traits.neutral(m, tok), got["direction"])
    assert s["share"] == [0.0] * (n + 1)                              # LoRA starts as the base model
