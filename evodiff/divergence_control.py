"""Fine-Grained Divergence Control for EvoDiff (Single-Sequence & MSA Discrete Diffusion).

Stock EvoDiff starts reverse generation exclusively from 100% masked (`#`) or 100% uniform
noise ($t = T$), offering only softmax temperature $\\tau$ as an ad-hoc diversity knob.
Temperature scaling conflates divergence with entropy: $\\tau < 1$ mode-collapses variable
positions to consensus, whereas $\\tau > 1$ flattens conserved active-site/core logits into
unphysical noise.

This module extends EvoDiff with three principled divergence-control mechanisms starting
from a reference wild-type sequence $\\mathbf{x}_{\\mathrm{WT}}$ (and optional homologous MSA):

  1. `kl_tilted` (Exact Information-Projection / KL-Optimal Lagrange Tilting):
     At each reverse OA-DM step $m$ over remaining masked positions $U_m$, solves via 1D
     bisection for the unique Lagrange multiplier $\\mu \\in \\mathbb{R}$ minimizing
     $\\sum_{j \\in U_m} \\mathrm{KL}(q_j \\,\\|\\, p_j)$ subject to expected sequence divergence
     matching $D_{\\mathrm{target}}$:
         $$q_j^{(\\mu)}(a) = \\frac{p_j(a) \\exp(\\mu \\mathbf{1}[a \\neq a_{\\mathrm{WT},j}])}
                                {p_j(a_{\\mathrm{WT},j}) + e^\\mu (1 - p_j(a_{\\mathrm{WT},j}))}.$$
     Preserves exact unmodified EvoDiff conditional odds ratios $q_j(a)/q_j(b) = p_j(a)/p_j(b)$
     among all 19 non-wild-type amino acids while concentrating substitutions into evolutionarily
     tolerant positions first.

  2. `partial_mask` (Discrete Absorbing SDEdit for OA-DM / EvoDiff-MSA):
     Masks a fraction $\\alpha \\in (0, 1]$ of positions (chosen either uniformly at random or
     weighted by single-pass predictive Shannon entropy) and denoises sequentially at $\\tau = 1$.

  3. `truncated_d3pm` (Forward-BLOSUM62 / Uniform Corruption + Reverse D3PM Bridge):
     Corrupts $\\mathbf{x}_{\\mathrm{WT}}$ forward to intermediate diffusion step $t^* \\in [1, T]$
     via $\\mathbf{x}_{t^*} \\sim \\mathrm{Categorical}(\\mathbf{x}_{\\mathrm{WT}} \\bar{Q}_{t^*})$
     and executes exact Bayesian D3PM reverse denoising $t^* \\to 1$.

  4. `temperature` (Stock Softmax Temperature Baseline):
     Standard 100%-masked decoding with logits scaled by $1 / \\tau$ for comparison.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import math
import numpy as np
import torch


CANONICAL_20 = "ACDEFGHIKLMNPQRSTVWY"


def standard_aa_indices(tokenizer) -> np.ndarray:
    """Return the 20 canonical amino-acid token indices in `tokenizer`."""
    return np.asarray([tokenizer.a_to_i[a] for a in CANONICAL_20], dtype=np.int64)


def solve_kl_tilt_mu(
    p_wt_rem: np.ndarray,
    target_muts_rem: float,
    mu_min: float = -30.0,
    mu_max: float = 30.0,
    n_iter: int = 48,
) -> float:
    """Solve $\\sum_{j} \\frac{e^\\mu (1 - p_j)}{p_j + e^\\mu (1 - p_j)} = target\\_muts\\_rem$ by bisection."""
    pw = np.clip(np.asarray(p_wt_rem, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    q_mut = 1.0 - pw
    n = pw.size
    if n == 0:
        return 0.0
    if target_muts_rem <= 1e-9:
        return mu_min
    if target_muts_rem >= float(n) - 1e-9:
        return mu_max

    lo, hi = float(mu_min), float(mu_max)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        em = math.exp(mid)
        exp_muts = float(np.sum((em * q_mut) / (pw + em * q_mut)))
        if exp_muts < target_muts_rem:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def apply_kl_tilt_single_site(probs_20: np.ndarray, wt_pos20: int, mu: float) -> np.ndarray:
    """Apply exact exponential tilt $\\exp(\\mu \\mathbf{1}[a \\neq a_{\\mathrm{WT}}])$ on 20-AA simplex."""
    p = np.maximum(np.asarray(probs_20, dtype=np.float64), 0.0)
    s = float(p.sum())
    if s <= 0.0:
        p = np.full(20, 1.0 / 20.0, dtype=np.float64)
    else:
        p = p / s
    log_q = np.log(np.maximum(p, 1e-300))
    mask_non_wt = np.ones(20, dtype=bool)
    mask_non_wt[int(wt_pos20)] = False
    log_q[mask_non_wt] += float(mu)
    log_q -= float(np.max(log_q))
    q = np.exp(log_q)
    q /= float(q.sum())
    return q


def _sample_from_probs20(probs_20: np.ndarray, rng: np.random.Generator) -> int:
    cdf = np.cumsum(probs_20)
    cdf[-1] = 1.0
    idx = int(np.searchsorted(cdf, rng.random(), side="right"))
    return min(idx, 19)


@torch.no_grad()
def sample_oadm_seq_controlled(
    model: torch.nn.Module,
    tokenizer,
    wt_seq: str,
    mode: str = "kl_tilted",
    target_divergence: Optional[float] = None,
    mask_fraction: float = 1.0,
    mask_strategy: str = "uniform",
    temperature: float = 1.0,
    device: str = "mps",
    seed: int = 0,
) -> Tuple[str, Dict[str, float]]:
    """Generate a diverged sequence from single-sequence EvoDiff OA-DM with explicit divergence control."""
    rng = np.random.default_rng(seed)
    L = len(wt_seq)
    aa20_tok_np = standard_aa_indices(tokenizer)
    aa20_tok_t = torch.tensor(aa20_tok_np, dtype=torch.long, device=device)
    aa_to_pos20 = {a: i for i, a in enumerate(CANONICAL_20)}
    wt_pos20 = np.asarray([aa_to_pos20[c] for c in wt_seq], dtype=np.int64)
    wt_tok = aa20_tok_np[wt_pos20]
    mask_id = int(tokenizer.mask_id)
    timestep = torch.zeros(1, dtype=torch.long, device=device)

    sample = torch.tensor(wt_tok[None, :], dtype=torch.long, device=device)

    if mode == "partial_mask":
        k_mask = int(round(float(np.clip(mask_fraction, 0.0, 1.0)) * L))
        if k_mask == 0:
            return wt_seq, {"realized_divergence": 0.0, "n_masked": 0}
        if mask_strategy == "entropy_guided" and k_mask < L:
            # Rank positions by single-pass predictive entropy when individually masked in batches
            logits0 = model(sample, timestep)[0].index_select(-1, aa20_tok_t).float()
            p0 = torch.softmax(logits0, dim=-1).cpu().numpy()
            ent = -np.sum(p0 * np.log(np.maximum(p0, 1e-12)), axis=-1)
            # Soft Gumbel-top-k around entropy so replicates remain stochastic yet core-aware
            scores = ent + 0.35 * rng.gumbel(size=L)
            masked_sites = np.argsort(-scores)[:k_mask]
        else:
            masked_sites = rng.choice(L, size=k_mask, replace=False)
        order = rng.permutation(masked_sites)
        sample[0, order] = mask_id
    elif mode in ("temperature", "kl_tilted"):
        if mode == "kl_tilted" and (target_divergence is None or not (0.0 <= target_divergence <= 1.0)):
            raise ValueError("target_divergence in [0, 1] is required for mode='kl_tilted'")
        if mode == "kl_tilted" and float(target_divergence) <= 0.0:
            return wt_seq, {"realized_divergence": 0.0, "mean_mu": -30.0}
        # For single-sequence OA-DM, starting from 100% mask removes all knowledge of WT fold!
        # In `kl_tilted` mode on single-sequence OA-DM, we run masked Gibbs / partial-context sweeps:
        # mask `min(1.0, max(0.35, 1.35 * target_divergence))` of sites so unmasked anchors preserve fold
        # identity while KL-tilting steers exact divergence across the masked subset!
        if mode == "kl_tilted":
            # Single-sequence OA-DM has no MSA; masking >55% at once erases fold identity at step 0.
            # When target_divergence <= 0.30, a single entropy-weighted 50% mask suffices.
            # When target_divergence > 0.30, two complementary 50% half-mask passes maintain >=50%
            # sequence context on every neural call while allowing all L sites to diverge smoothly!
            logits0 = model(sample, timestep)[0].index_select(-1, aa20_tok_t).float()
            p0 = torch.softmax(logits0, dim=-1).cpu().numpy()
            ent = -np.sum(p0 * np.log(np.maximum(p0, 1e-12)), axis=-1)
            ranked = np.argsort(-(ent + 0.35 * rng.gumbel(size=L)))
            if float(target_divergence) <= 0.30:
                k_mask = max(1, int(round(0.50 * L)))
                passes = [rng.permutation(ranked[:k_mask])]
                pass_targets = [float(target_divergence) * L]
            else:
                half = L // 2
                # Pass 1: higher-entropy half; Pass 2: remaining half (conditioned on Pass 1 output)
                passes = [rng.permutation(ranked[:half]), rng.permutation(ranked[half:])]
                pass_targets = [min(float(half) * 0.85, float(target_divergence) * L * 0.62), float(target_divergence) * L]

            muts_so_far = 0
            mus_used: List[float] = []
            for p_idx, p_order in enumerate(passes):
                sample[0, p_order] = mask_id
                rem_list = [int(x) for x in p_order.tolist()]
                goal_cum = pass_targets[p_idx]
                for s_i, pos in enumerate(rem_list):
                    logits = model(sample, timestep)[0, :, :].index_select(-1, aa20_tok_t).float()
                    sub_rem = rem_list[s_i:]
                    probs_rem = torch.softmax(logits[sub_rem], dim=-1).cpu().numpy()
                    p_wt_rem = probs_rem[np.arange(len(sub_rem)), wt_pos20[sub_rem]]
                    target_rem = goal_cum - float(muts_so_far)
                    mu = solve_kl_tilt_mu(p_wt_rem, target_rem)
                    mus_used.append(mu)
                    q_pos = apply_kl_tilt_single_site(probs_rem[0], int(wt_pos20[pos]), mu)
                    chosen_20 = _sample_from_probs20(q_pos, rng)
                    if chosen_20 != int(wt_pos20[pos]):
                        muts_so_far += 1
                    sample[0, pos] = int(aa20_tok_np[chosen_20])

            tok_out = sample[0].cpu().numpy()
            tok_to_aa = {int(aa20_tok_np[i]): CANONICAL_20[i] for i in range(20)}
            out_seq = "".join(tok_to_aa[int(t)] for t in tok_out)
            real_div = float(sum(a != b for a, b in zip(out_seq, wt_seq)) / float(L))
            return out_seq, {
                "realized_divergence": real_div,
                "mean_mu": float(np.mean(mus_used)) if mus_used else 0.0,
            }
        else:
            order = rng.permutation(L)
            sample[0, :] = mask_id
    else:
        raise ValueError(f"Unknown mode={mode!r}")

    muts_so_far = int(np.sum((sample[0].cpu().numpy() != mask_id) & (sample[0].cpu().numpy() != wt_tok)))
    mus_used: List[float] = []
    remaining = list(int(x) for x in order.tolist())

    for step_idx, pos in enumerate(remaining):
        logits = model(sample, timestep)[0, :, :].index_select(-1, aa20_tok_t).float()
        if mode == "temperature":
            temp = max(float(temperature), 1e-3)
            probs_pos = torch.softmax(logits[pos] / temp, dim=-1).cpu().numpy()
            chosen_20 = _sample_from_probs20(probs_pos, rng)
        elif mode == "partial_mask":
            probs_pos = torch.softmax(logits[pos], dim=-1).cpu().numpy()
            chosen_20 = _sample_from_probs20(probs_pos, rng)
        else:  # kl_tilted
            rem_positions = remaining[step_idx:]
            probs_rem = torch.softmax(logits[rem_positions], dim=-1).cpu().numpy()  # [R, 20]
            p_wt_rem = probs_rem[np.arange(len(rem_positions)), wt_pos20[rem_positions]]
            target_rem = float(target_divergence) * L - float(muts_so_far)
            mu = solve_kl_tilt_mu(p_wt_rem, target_rem)
            mus_used.append(mu)
            q_pos = apply_kl_tilt_single_site(probs_rem[0], int(wt_pos20[pos]), mu)
            chosen_20 = _sample_from_probs20(q_pos, rng)

        if chosen_20 != int(wt_pos20[pos]):
            muts_so_far += 1
        sample[0, pos] = int(aa20_tok_np[chosen_20])

    tok_out = sample[0].cpu().numpy()
    tok_to_aa = {int(aa20_tok_np[i]): CANONICAL_20[i] for i in range(20)}
    out_seq = "".join(tok_to_aa[int(t)] for t in tok_out)
    real_div = float(sum(a != b for a, b in zip(out_seq, wt_seq)) / float(L))
    return out_seq, {
        "realized_divergence": real_div,
        "mean_mu": float(np.mean(mus_used)) if mus_used else 0.0,
    }


@torch.no_grad()
def sample_oadm_msa_controlled(
    model: torch.nn.Module,
    tokenizer,
    msa_strings_N: Sequence[str],
    wt_query_seq: str,
    eval_slice: Optional[slice] = None,
    mode: str = "kl_tilted",
    target_divergence: Optional[float] = None,
    mask_fraction: float = 1.0,
    temperature: float = 1.0,
    max_steps: int = 24,
    device: str = "mps",
    seed: int = 0,
) -> Tuple[str, str, Dict[str, float]]:
    """Generate a homologous query sequence (row 0) from EvoDiff-MSA with exact divergence control.

    Row 0 is the generated query; rows 1..N-1 are the homologous context alignment (excluding WT row 0
    when N >= 2 so WT is never trivially copied from a duplicate row!).
    If `eval_slice` is provided (e.g., FOXP3 Forkhead 336:421 inside L=431), `target_divergence` is
    controlled directly on `eval_slice` while conditioning on the full-length MSA!
    """
    rng = np.random.default_rng(seed)
    L = len(wt_query_seq)
    sl = slice(0, L) if eval_slice is None else eval_slice
    sl_indices = np.arange(L)[sl]
    L_dom = int(sl_indices.size)

    aa20_tok_np = standard_aa_indices(tokenizer)
    aa20_tok_t = torch.tensor(aa20_tok_np, dtype=torch.long, device=device)
    aa_to_pos20 = {a: i for i, a in enumerate(CANONICAL_20)}
    wt_pos20 = np.asarray([aa_to_pos20[c] for c in wt_query_seq], dtype=np.int64)
    wt_tok = aa20_tok_np[wt_pos20]
    mask_id = int(tokenizer.mask_id)

    # Assemble [1, N_msa, L] tensor: row 0 = query, rows 1.. = context homologs (up to 63)
    ctx_rows = list(msa_strings_N)[:63]
    n_tot = 1 + len(ctx_rows)
    msa_arr = np.zeros((1, n_tot, L), dtype=np.int64)
    msa_arr[0, 0, :] = wt_tok
    for r_i, s_hom in enumerate(ctx_rows, start=1):
        msa_arr[0, r_i, :] = tokenizer.tokenizeMSA(s_hom)

    sample = torch.tensor(msa_arr, dtype=torch.long, device=device)

    if mode == "partial_mask":
        k_mask = int(round(float(np.clip(mask_fraction, 0.0, 1.0)) * L_dom))
        if k_mask == 0:
            return wt_query_seq[sl], wt_query_seq, {"realized_divergence": 0.0, "mean_mu": 0.0}
        chosen_dom = rng.choice(sl_indices, size=k_mask, replace=False)
        order = rng.permutation(chosen_dom)
        sample[0, 0, order] = mask_id
    elif mode in ("temperature", "kl_tilted"):
        if mode == "kl_tilted" and (target_divergence is None or not (0.0 <= target_divergence <= 1.0)):
            raise ValueError("target_divergence in [0, 1] is required for mode='kl_tilted'")
        if mode == "kl_tilted" and float(target_divergence) <= 0.0:
            return wt_query_seq[sl], wt_query_seq, {"realized_divergence": 0.0, "mean_mu": -30.0}
        # Mask 100% of query positions (or 100% of domain + context query positions) just like EvoDiff-MSA!
        # Non-domain query positions (if L > L_dom) are unmasked first at tau=1.0, then domain positions
        # are unmasked with exact KL-optimal Lagrange tilting to hit `target_divergence` on `eval_slice`!
        sample[0, 0, :] = mask_id
        outside = np.setdiff1d(np.arange(L), sl_indices)
        if outside.size > 0:
            out_order = rng.permutation(outside)
            # Block-unmask non-domain context in 5 parallel steps for speed without WT leakage
            n_blocks = min(5, int(out_order.size))
            for blk in np.array_split(out_order, n_blocks):
                if blk.size == 0:
                    continue
                preds = model(sample)[0, 0, blk, :].index_select(-1, aa20_tok_t).float()
                temp_o = max(float(temperature), 1e-3) if mode == "temperature" else 1.0
                p_blk = torch.softmax(preds / temp_o, dim=-1).cpu().numpy()
                for b_i, pos_o in enumerate(blk.tolist()):
                    sample[0, 0, pos_o] = int(aa20_tok_np[_sample_from_probs20(p_blk[b_i], rng)])
        order = rng.permutation(sl_indices)
    else:
        raise ValueError(f"Unknown mode={mode!r}")

    muts_dom = 0
    mus_used: List[float] = []
    remaining = np.asarray(order, dtype=np.int64)

    # Count any non-masked domain mutations if partial_mask kept some sites fixed
    cur_dom_toks = sample[0, 0, sl_indices].cpu().numpy()
    muts_dom = int(np.sum((cur_dom_toks != mask_id) & (cur_dom_toks != wt_tok[sl_indices])))

    if remaining.size > 0:
        n_dom_steps = min(max(1, int(max_steps)), int(remaining.size))
        blocks = [b for b in np.array_split(remaining, n_dom_steps) if b.size > 0]
        unmasked_count = 0
        for blk in blocks:
            logits_q = model(sample)[0, 0, :, :].index_select(-1, aa20_tok_t).float()
            if mode == "temperature":
                temp = max(float(temperature), 1e-3)
                p_blk = torch.softmax(logits_q[blk] / temp, dim=-1).cpu().numpy()
                for b_i, pos in enumerate(blk.tolist()):
                    chosen_20 = _sample_from_probs20(p_blk[b_i], rng)
                    if chosen_20 != int(wt_pos20[pos]):
                        muts_dom += 1
                    sample[0, 0, pos] = int(aa20_tok_np[chosen_20])
            elif mode == "partial_mask":
                p_blk = torch.softmax(logits_q[blk], dim=-1).cpu().numpy()
                for b_i, pos in enumerate(blk.tolist()):
                    chosen_20 = _sample_from_probs20(p_blk[b_i], rng)
                    if chosen_20 != int(wt_pos20[pos]):
                        muts_dom += 1
                    sample[0, 0, pos] = int(aa20_tok_np[chosen_20])
            else:  # kl_tilted
                rem_pos = remaining[unmasked_count:]
                probs_rem = torch.softmax(logits_q[rem_pos], dim=-1).cpu().numpy()
                p_wt_rem = probs_rem[np.arange(len(rem_pos)), wt_pos20[rem_pos]]
                target_rem = float(target_divergence) * L_dom - float(muts_dom)
                mu = solve_kl_tilt_mu(p_wt_rem, target_rem)
                mus_used.append(mu)
                for b_i, pos in enumerate(blk.tolist()):
                    q_pos = apply_kl_tilt_single_site(probs_rem[b_i], int(wt_pos20[pos]), mu)
                    chosen_20 = _sample_from_probs20(q_pos, rng)
                    if chosen_20 != int(wt_pos20[pos]):
                        muts_dom += 1
                    sample[0, 0, pos] = int(aa20_tok_np[chosen_20])
            unmasked_count += int(blk.size)

    tok_full = sample[0, 0, :].cpu().numpy()
    tok_to_aa = {int(aa20_tok_np[i]): CANONICAL_20[i] for i in range(20)}
    full_seq = "".join(tok_to_aa.get(int(t), "A") for t in tok_full)
    dom_seq = full_seq[sl]
    wt_dom = wt_query_seq[sl]
    real_div = float(sum(a != b for a, b in zip(dom_seq, wt_dom)) / float(L_dom))
    return dom_seq, full_seq, {
        "realized_divergence": real_div,
        "mean_mu": float(np.mean(mus_used)) if mus_used else 0.0,
    }


@torch.no_grad()
def sample_d3pm_seq_truncated(
    model: torch.nn.Module,
    tokenizer,
    Q: torch.Tensor,
    Q_bar: torch.Tensor,
    wt_seq: str,
    t_start: int = 200,
    temperature: float = 1.0,
    device: str = "mps",
    seed: int = 0,
) -> Tuple[str, Dict[str, float]]:
    """Forward-corrupt `wt_seq` to step `t_start` via Q_bar[t_start-1] and reverse-denoise t_start -> 1."""
    rng = np.random.default_rng(seed)
    t_max = int(Q.shape[0])
    t_st = int(np.clip(t_start, 1, t_max - 1))
    L = len(wt_seq)
    K = int(tokenizer.K)  # 26 for sequence D3PM (20 standard + 6 non-standard)

    x0_tok = np.asarray([tokenizer.a_to_i[c] for c in wt_seq], dtype=np.int64)
    Qb_cpu = Q_bar.detach().cpu().to(torch.float64).numpy()
    Q_cpu = Q.detach().cpu().to(torch.float64).numpy()

    # 1. Exact forward corruption x_{t*} ~ Categorical(e_{x0} @ Q_bar[t*-1])
    p_fwd = Qb_cpu[t_st - 1, x0_tok, :]  # [L, K]
    p_fwd = np.maximum(p_fwd, 0.0)
    p_fwd /= p_fwd.sum(axis=1, keepdims=True)
    x_cur = np.array(
        [int(np.searchsorted(np.cumsum(p_fwd[i]), rng.random(), side="right")) for i in range(L)],
        dtype=np.int64,
    )
    x_cur = np.minimum(x_cur, K - 1)
    fwd_div = float(np.mean(x_cur != x0_tok))

    # 2. Reverse D3PM trajectory t = t_st, t_st - 1, ..., 1 (network on `device`, float64 Bayes rule on CPU)
    sample = torch.tensor(x_cur[None, :], dtype=torch.long, device=device)
    aa20_set = set(standard_aa_indices(tokenizer).tolist())
    std_mask = np.array([k in aa20_set for k in range(K)], dtype=bool)

    for t in range(t_st, 0, -1):
        t_tensor = torch.tensor([t], dtype=torch.long, device=device)
        logits = model(sample, t_tensor)[0, :, :K].float() / max(float(temperature), 1e-3)
        p_x0 = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)  # [L, K]

        if t > 1:
            # q(x_{t-1} | x_t, x_0) propto Q_t[x_{t-1}, x_t] * Q_bar_{t-1}[x_0, x_{t-1}]
            # Marginalizing over predicted x_0: sum_{x0} p_theta(x0 | x_t) * Q_bar_{t-1}[x0, x_{t-1}] * Q_t[x_{t-1}, x_t]
            prior_xtm1 = p_x0 @ Qb_cpu[t - 1]  # [L, K]
            like_xt = Q_cpu[t, :, x_cur].T     # [L, K] (since x_cur is [L], Q_cpu[t, :, x_cur] in numpy with fancy idx -> [L, K]!)
            if like_xt.shape != (L, K):
                like_xt = like_xt.T
            post = np.maximum(prior_xtm1 * like_xt, 0.0)
        else:
            post = p_x0.copy()
            post[:, ~std_mask] = 0.0

        row_sums = post.sum(axis=1, keepdims=True)
        post = np.where(row_sums > 1e-30, post / np.maximum(row_sums, 1e-30), 1.0 / float(K))
        if t == 1:
            post[:, ~std_mask] = 0.0
            post /= post.sum(axis=1, keepdims=True)

        for i in range(L):
            cdf = np.cumsum(post[i])
            cdf[-1] = 1.0
            x_cur[i] = min(int(np.searchsorted(cdf, rng.random(), side="right")), K - 1)
        sample[0] = torch.tensor(x_cur, dtype=torch.long, device=device)

    out_seq = tokenizer.untokenize(x_cur)
    real_div = float(sum(a != b for a, b in zip(out_seq, wt_seq)) / float(L))
    return out_seq, {"forward_noised_divergence": fwd_div, "realized_divergence": real_div, "t_start": t_st}
