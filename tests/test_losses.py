"""TGFR losses: symmetric InfoNCE and the weighted multi-term objective."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tgfr.losses.align import info_nce, tgfr_loss


def test_info_nce_is_lower_for_matched_pairs_than_shuffled_pairs():
    torch.manual_seed(0)
    a = F.normalize(torch.randn(8, 16), dim=1)
    aligned = info_nce(a, a)
    shuffled = info_nce(a, a[torch.randperm(8)])
    assert float(aligned) < float(shuffled)


def test_tgfr_loss_combines_weighted_terms():
    torch.manual_seed(1)
    B, C, D, A = 4, 10, 16, 5
    out = {
        "logits": torch.randn(B, C),
        "global": F.normalize(torch.randn(B, D), dim=1),
        "local": F.normalize(torch.randn(B, D), dim=1),
        "text": F.normalize(torch.randn(B, D), dim=1),
        "attr_logits": torch.randn(B, A),
    }
    labels = torch.randint(0, C, (B,))
    attrs = torch.randint(0, 2, (B, A)).float()
    total, parts = tgfr_loss(out, labels, attrs)
    assert torch.isfinite(total)
    assert set(parts) == {"total", "id", "global", "local", "attr"}
    assert abs(parts["total"] - float(total)) < 1e-5


def test_tgfr_loss_with_zero_auxiliary_weights_keeps_only_identity_term():
    torch.manual_seed(2)
    B, C, D, A = 4, 10, 16, 5
    out = {
        "logits": torch.randn(B, C),
        "global": torch.randn(B, D),
        "local": torch.randn(B, D),
        "text": torch.randn(B, D),
        "attr_logits": torch.randn(B, A),
    }
    labels = torch.randint(0, C, (B,))
    attrs = torch.randint(0, 2, (B, A)).float()
    total, parts = tgfr_loss(
        out, labels, attrs, lambda_global=0.0, lambda_local=0.0, lambda_attr=0.0
    )
    assert abs(parts["total"] - parts["id"]) < 1e-5
