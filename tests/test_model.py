import pytest
import torch

from alzprog.data.dataset import FeatureLayout
from alzprog.models.cnn3d import MRIVolumeEncoder
from alzprog.models.model import MultimodalLongitudinalNet

LAYOUT = FeatureLayout(["mri", "pet", "cog"], {"mri": ["a", "b"], "pet": ["c"], "cog": ["d", "e", "f"]})


def _batch(b=6, t=3):
    f = 6
    feat = (torch.rand(b, t, f) > 0.3).float()
    mod = torch.stack([feat[..., 0:2].amax(-1), feat[..., 2:3].amax(-1), feat[..., 3:6].amax(-1)], -1)
    vm = (mod.amax(-1) > 0).float()
    vm[0] = 0  # subject with no data at all
    mod[0] = 0
    feat[0] = 0
    vm[1, 1:] = 0  # single visit subject
    mod[1, 1:] = 0
    return {"x": torch.randn(b, t, f) * feat, "feat_mask": feat, "mod_mask": mod, "visit_mask": vm,
            "dt": -torch.rand(b, t), "y": torch.randint(0, 2, (b,)).float()}


@pytest.mark.parametrize("temporal", ["gru", "transformer", "mean", "last"])
@pytest.mark.parametrize("fusion", ["attention", "mean"])
def test_forward_backward_with_missing_data(temporal, fusion):
    torch.manual_seed(0)
    model = MultimodalLongitudinalNet(LAYOUT, d_model=16, fusion=fusion, temporal=temporal, modality_dropout=0.3)
    batch = _batch()
    out = model(batch)
    assert out.shape == (6,) and torch.isfinite(out).all()
    torch.nn.functional.binary_cross_entropy_with_logits(out, batch["y"]).backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_masked_values_are_ignored():
    torch.manual_seed(0)
    model = MultimodalLongitudinalNet(LAYOUT, d_model=16).eval()
    batch = _batch()
    out1 = model(batch)
    noisy = dict(batch, x=batch["x"] + 100 * (1 - batch["feat_mask"]))
    assert torch.allclose(out1, model(noisy), atol=1e-5)


def test_modality_dropout_never_empties_a_visit():
    model = MultimodalLongitudinalNet(LAYOUT, modality_dropout=0.99)
    mod = (torch.rand(64, 3, 3) > 0.4).float()
    kept = model._drop_modalities(mod)
    assert torch.all(kept <= mod)
    assert torch.equal(kept.sum(-1) > 0, mod.sum(-1) > 0)


def test_modality_attention_shape():
    model = MultimodalLongitudinalNet(LAYOUT, d_model=16)
    att = model.modality_attention(_batch())
    assert att.shape == (6, 3)


def test_cnn3d_encoder():
    enc = MRIVolumeEncoder(d_model=16, channels=(4, 8))
    assert enc(torch.randn(2, 1, 32, 32, 32)).shape == (2, 16)
    assert enc(torch.randn(2, 3, 1, 32, 32, 32)).shape == (2, 3, 16)
