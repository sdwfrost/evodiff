"""Unit tests for the forked EvoDiff KL-tilted, partial-mask, and truncated-D3PM divergence controllers."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from evodiff.divergence_control import (
    CANONICAL_20,
    apply_kl_tilt_single_site,
    sample_oadm_msa_controlled,
    sample_oadm_seq_controlled,
    solve_kl_tilt_mu,
)
from evodiff.utils import Tokenizer


class DummySiteModel(torch.nn.Module):
    """Synthetic sequence OA-DM returning higher WT confidence on core sites (0..L//2) than surface sites."""

    def __init__(self, wt_tok: np.ndarray, n_tokens: int = 31):
        super().__init__()
        self.wt_tok = wt_tok
        self.n_tokens = n_tokens

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        logits = torch.full((B, L, self.n_tokens), -2.0, device=x.device)
        for i in range(L):
            # Core first half: strong WT logit +4.0; surface second half: mild WT logit +0.5
            logits[:, i, int(self.wt_tok[i])] = 4.0 if i < (L // 2) else 0.5
        return logits


class DummyMSAModel(torch.nn.Module):
    """Synthetic MSA OA-DM returning [B, N, L, n_tokens] logits."""

    def __init__(self, wt_tok: np.ndarray, n_tokens: int = 31):
        super().__init__()
        self.wt_tok = wt_tok
        self.n_tokens = n_tokens

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, L = x.shape
        logits = torch.full((B, N, L, self.n_tokens), -2.0, device=x.device)
        for i in range(L):
            logits[:, 0, i, int(self.wt_tok[i])] = 3.5 if i < (L // 2) else 0.3
        return logits


def test_kl_tilt_exact_budget_and_non_wt_odds_preservation():
    rng = np.random.default_rng(11)
    p = rng.dirichlet(np.ones(20))
    wt_idx = 3
    q_tilted = apply_kl_tilt_single_site(p, wt_idx, mu=1.75)

    # Exact preservation of relative probabilities across all 19 non-WT amino acids!
    non_wt = [i for i in range(20) if i != wt_idx]
    ratios_orig = p[non_wt] / p[non_wt].sum()
    ratios_tilt = q_tilted[non_wt] / q_tilted[non_wt].sum()
    assert np.allclose(ratios_orig, ratios_tilt, atol=1e-13)

    # Exact root-finding of expected mutation count across a heterogeneous site vector
    p_wt_vec = rng.uniform(0.05, 0.99, size=100)
    mu = solve_kl_tilt_mu(p_wt_vec, target_muts_rem=37.0)
    em = np.exp(mu)
    exp_muts = float(np.sum((em * (1.0 - p_wt_vec)) / (p_wt_vec + em * (1.0 - p_wt_vec))))
    assert exp_muts == pytest.approx(37.0, abs=1e-5)


def test_controlled_seq_and_msa_hit_target_divergence_and_shield_core():
    tok = Tokenizer()
    wt_seq = (CANONICAL_20 * 5)[:80]
    wt_tok = np.array([tok.a_to_i[c] for c in wt_seq], dtype=np.int64)

    seq_model = DummySiteModel(wt_tok)
    msa_model = DummyMSAModel(wt_tok)

    # MSA KL-tilted generation hits target_divergence = 0.35 closely AND mutates surface > core!
    divs, core_divs, surf_divs = [], [], []
    for s in range(12):
        dom_s, _, info = sample_oadm_msa_controlled(
            msa_model,
            tok,
            msa_strings_N=[wt_seq, wt_seq],
            wt_query_seq=wt_seq,
            mode="kl_tilted",
            target_divergence=0.35,
            device="cpu",
            seed=100 + s,
        )
        divs.append(info["realized_divergence"])
        diffs = np.array([a != b for a, b in zip(dom_s, wt_seq)])
        core_divs.append(float(diffs[:40].mean()))
        surf_divs.append(float(diffs[40:].mean()))

    assert abs(float(np.mean(divs)) - 0.35) < 0.03
    assert float(np.mean(surf_divs)) > 3.0 * float(np.mean(core_divs))

    # Partial mask strictly bounds divergence <= mask_fraction
    s_pm, info_pm = sample_oadm_seq_controlled(
        seq_model, tok, wt_seq, mode="partial_mask", mask_fraction=0.25, device="cpu", seed=7
    )
    assert info_pm["realized_divergence"] <= 0.25 + 1e-9

    # Two-pass single-sequence KL-tilted controller hits high target divergence (0.55) while shielding core
    seq_divs, seq_core, seq_surf = [], [], []
    for s in range(10):
        s_kt, info_kt = sample_oadm_seq_controlled(
            seq_model, tok, wt_seq, mode="kl_tilted", target_divergence=0.55, device="cpu", seed=200 + s
        )
        seq_divs.append(info_kt["realized_divergence"])
        diffs = np.array([a != b for a, b in zip(s_kt, wt_seq)])
        seq_core.append(float(diffs[:40].mean()))
        seq_surf.append(float(diffs[40:].mean()))
    assert abs(float(np.mean(seq_divs)) - 0.55) < 0.04
    assert float(np.mean(seq_surf)) > float(np.mean(seq_core))

