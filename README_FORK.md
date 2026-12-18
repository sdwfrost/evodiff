# Fork of `microsoft/evodiff` with Fine-Grained Divergence Control (`v1.1.2+divctrl`)

This directory is a clean local fork of [`microsoft/evodiff`](https://github.com/microsoft/evodiff)
extended to enable **exact, continuous amino-acid divergence control** from a reference wild-type
sequence $\mathbf{x}_{\mathrm{WT}}$ (both with and without a conditioning multiple sequence alignment),
plus modern Python 3.14 / PyTorch 2.6+ / Apple Silicon (`mps`) compatibility.

## 1. Why Stock `EvoDiff` Cannot Smoothly Control Divergence from a Root Sequence

Stock `EvoDiff` initiates reverse discrete diffusion exclusively from either:
- **100% absorbing masks (`#`)** in order-agnostic autoregressive diffusion (`OA_DM_38M`, `OA_DM_640M`, `MSA_OA_DM_MAXSUB`), or
- **Stationary uniform/BLOSUM noise ($t = T = 500$)** in `D3PM` (`D3PM_BLOSUM_38M`, `D3PM_UNIFORM_38M`),

exposing only a **softmax temperature $\tau$** (`logits / tau`) during decoding:
1. **Unconditional single-sequence `EvoDiff-Seq` (`OA-DM`)**: Starting from 100% `#` erases all knowledge of $\mathbf{x}_{\mathrm{WT}}$, pinning generated sequences at **92–95% amino-acid divergence** across *every* temperature $\tau \in [0.2, 1.5]$ (`TM-score < 0.25` to the target fold), while $\tau \ll 1$ induces low-complexity homopolymer collapse.
2. **MSA-conditioned `EvoDiff-MSA` (`MSA_OA_DM_MAXSUB`)**: Conditioning on a conserved orthologous MSA (e.g., 64 placental mammals) traps $\tau \le 1.0$ inside the alignment's narrow variation (**~12% divergence on `TPK1`**, **~3% divergence on `FOXP3` Forkhead**). Even partial masking ($\alpha \in (0, 1]$) cannot exceed this alignment conservation ceiling! Conversely, raising $\tau > 1$ to force higher divergence flattens sharp log-odds peaks at buried hydrophobic core and active-site residues, injecting uniform random mutations into structural cores.

## 2. Principled Divergence Controllers Added in `evodiff/divergence_control.py`

1. **Exact Information-Projection / KL-Optimal Lagrange Tilting (`kl_tilted`)**:
   At each reverse `OA-DM` unmasking step over the remaining masked positions $U_m$, we find the unique
   per-site distributions $\{q_j\}_{j \in U_m}$ minimizing $\sum_{j \in U_m} \mathrm{KL}(q_j \,\|\, p_j)$
   subject to hitting the remaining expected mutation budget $B_m = D_{\mathrm{target}} L - d_{\mathrm{so\_far}}$:
   $$q_j^{(\mu)}(a) = \frac{p_j(a)\exp\!\big(\mu\,\mathbf{1}[a \neq a_{\mathrm{WT},j}]\big)}{p_j(a_{\mathrm{WT},j}) + e^\mu\big(1 - p_j(a_{\mathrm{WT},j})\big)},$$
   where $\mu \in [-30, +30]$ is solved to machine precision ($<10^{-5}$) in 48 bisection steps.
   - **Exact non-WT odds preservation**: For any two non-wild-type amino acids $a, b \neq a_{\mathrm{WT},j}$, $q_j^{(\mu)}(a) / q_j^{(\mu)}(b) = p_j(a) / p_j(b)$, leaving `EvoDiff`'s learned substitution preferences completely undistorted (unlike temperature $\tau > 1$).
   - **Automatic core shielding**: Sites with high wild-type certainty ($1 - p_j(a_{\mathrm{WT},j}) \approx 10^{-4}$) resist mutation until evolutionarily tolerant surface/loop sites ($1 - p_j(a_{\mathrm{WT},j}) \approx 0.4$) saturate first.
   - **Two-pass complementary 50%-context sweep for `EvoDiff-Seq`**: For single-sequence `OA-DM` at $D_{\mathrm{target}} > 0.30$, unmasking runs in two complementary 50% half-masks so every neural forward pass retains $\ge 50\%$ unmasked fold context while allowing all $L$ positions to diverge smoothly.
2. **Discrete Absorbing SDEdit / Partial Masking (`partial_mask`)**:
   Masks a fraction $\alpha \in (0, 1]$ of wild-type residues (selected either uniformly or via Gumbel-top-$k$ predictive Shannon entropy) and denoises sequentially at $\tau = 1.0$.
3. **Truncated Forward-BLOSUM62 / Reverse-D3PM Bridge (`sample_d3pm_seq_truncated`)**:
   Corrupts $\mathbf{x}_{\mathrm{WT}}$ forward to intermediate timestep $t^* \in [1, 500)$ via $\mathbf{x}_{t^*} \sim \mathrm{Categorical}(\mathbf{e}_{\mathbf{x}_{\mathrm{WT}}} \bar{Q}_{t^*})$ and executes exact Bayesian `D3PM` reverse denoising $t^* \to 1$.

## 3. Compatibility Fixes Included in Fork

- `evodiff/pretrained.py`: Replaced removed `pkg_resources` (`setuptools >= 81` / Python 3.14) with `importlib` package-root resolution (`_resource_path`), resolved relative `data/blosum62-special-MSA.mat` paths from any working directory, and disabled inference-time `use_ckpt` in `load_msa_checkpoint`.
- `evodiff/utils.py`: Updated Zenodo URLs (`/record/` $\to$ `/records/`) and added `weights_only=False` for PyTorch $\ge 2.6$ tar-checkpoint loading.
- `evodiff/__init__.py` & `setup.py`: Relaxed `numpy < 2.0` cap and made `seaborn` plotting import optional for headless evaluation.
- `tests/test_divergence_control.py`: Unit tests verifying exact KL-tilt budget root-finding, non-WT odds-ratio invariance, core-vs-surface mutational shielding, and partial-mask upper bounds.
