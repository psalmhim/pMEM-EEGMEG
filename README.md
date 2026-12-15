# pMEM-EEGMEG

Generative pairwise maximum entropy model (pMEM) for continuous neuroimaging data.

**Code authors:** Seok-Oh Jeong, Hae-Jeong Park

Reference implementation of the hierarchical generative pMEM of Jeong et al., *Imaging Neuroscience* 4 (2026), [doi:10.1162/IMAG.a.1415](https://doi.org/10.1162/IMAG.a.1415). Defaults follow the paper (direct model: 200 EM iterations, EMA 0.3; leadfield model: 600 iterations, EMA 0.5, mu = 1e-3). The beta1 > 0 labeling follows Sec. 2.5.2: after each beta1 solve, nodes with beta1 < 0 are relabeled (z -> 1 - z, with h, J, beta0 and posterior moments transformed accordingly).

## Files

| File | Description |
|------|-------------|
| `pmem_obs.py` | EM model for direct (ROI / source-space) observations, `PMEMObsSimple` |
| `pmem_leadfield.py` | EEG/MEG sensor-space model with leadfield, `pMEM_Leadfield_v2` |
| `__init__.py` | Public API |
| `example.py` | Minimal simulate-and-invert example (direct model vs. demean-and-threshold) |
| `requirements.txt` | numpy, scipy, scikit-learn |

## Usage

```bash
pip install -r requirements.txt
```

`python example.py` simulates a 6-node system and recovers its parameters (about 5 s):

```python
from pmem_obs import PMEMObsSimple
from pmem_leadfield import pMEM_Leadfield_v2

# Y: [T, N] continuous observations (e.g. alpha-band amplitude envelope)
h, J, beta0, beta1, m = PMEMObsSimple(Y, n_iter=200).fit()

# Y_sensor: [T, M] sensor observations, L: [M, N] leadfield
lf = pMEM_Leadfield_v2(Y_sensor, L)
h, J, beta0, beta1, m = lf.fit()
# lf.sigma2, lf.rho: estimated residual variance and correlation
```

`h` `[N]` fields, `J` `[N, N]` couplings, `beta0` `[N]` baselines, `beta1` `[N]` gains, `m` `[T, N]` posterior activation probabilities. Exact posterior enumeration is used for N <= 14; larger networks use the mean-field extension.

## Choosing iterations and optimizer settings

The defaults (200 / 600 EM iterations, learning rates 0.2) are the settings of the paper, not a universal optimum. The `h` and `J` updates are one gradient step per EM iteration, so how many iterations are needed, and whether the fit is stable, depends on your data:

- **Number of nodes (N):** more nodes mean more couplings to estimate and 2^N latent states per time point (cost and required iterations grow).
- **Signal characteristics:** recording length T, signal-to-noise ratio (gain `beta1` relative to the noise `sigma2`), residual spatial correlation `rho`, and whether the noise is close to the compound-symmetry assumption.
- **Region selection:** the choice of regions or channels is part of the analysis. Including regions with weak or noisy signal can affect the estimates for the whole network, not only for those nodes.
- Too few iterations leave `J` under-estimated; very long runs can overfit.

Because the best setting differs from case to case, **inspect the convergence curve and tune the settings for your data** instead of relying on the defaults:

```python
model = PMEMObsSimple(Y)          # Y: [T, N]
trace = []
for it in range(600):             # run well beyond the default budget
    h_old, J_old = model.h.copy(), model.J.copy()
    model.E_step(); model.M_step()
    change = max(abs(model.h - h_old).max(), abs(model.J - J_old).max())
    trace.append((change, np.linalg.norm(model.J), model.sigma2, model.rho))
# plot `trace` against the iteration number
```

- Choose `n_iter` where the curves have levelled off: `||J||`, `sigma2` and `rho` stop drifting. The per-iteration `change` alone is not enough, because each step is small (learning rate) and `change` can be tiny while `||J||` is still growing.
- Check that stopping later does not make the fit worse. On simulated data with known truth, compare several `n_iter` values; on real data, compare the fits across iteration counts, random seeds (`seed`) and halves of the recording.
- Other hyperparameters to adjust if the curve is too slow, oscillates, or ends at a different place for different settings: the learning rates `lr_h`, `lr_J`; for the leadfield model also `ema_alpha` (noise update smoothing) and `beta0_ridge`. Re-check the curve after each change.
- Also check the model choices that are not optimizer settings: which regions or channels are included, the number of nodes, and whether the compound-symmetry noise assumption is reasonable for your data.
- `verbose=True` in `fit()` prints an `ELBO` for monitoring only; it is not an exact bound, so use the parameter curves above for convergence decisions.

For a simulation-based check, simulate with matching N, T, SNR and region set (see `example.py`), repeat the above, and report the setting you used.

## Citation

```bibtex
@article{jeong2026mempy,
    author = {Jeong, Seok-Oh and Kim, Euisun and Kang, Jiyoung and Eo, Jinseok and Lee, Dongmyeong and Park, Hae-Jeong},
    title = {A generative framework for estimating brain energy landscapes from continuous neuroimaging observations},
    journal = {Imaging Neuroscience},
    volume = {4},
    pages = {IMAG.a.1415},
    year = {2026},
    month = {10},
    abstract = {Pairwise maximum entropy models (pMEMs) are gaining increasing attention as a principled way to study nonlinear brain-state transitions. By representing each brain region as a binary active/inactive state and estimating the least-biased probability distribution over all such network configurations, pMEMs reconstruct an energy landscape in which local minima correspond to stable or metastable brain states and transitions reflect movement across attractor basins. However, neuroimaging recordings are continuous and spatially mixed, forcing conventional pMEM analyses to demean and hard-threshold each channel. This ad hoc binarization discards amplitude information and can conflate spatially correlated noise or source mixing with genuine neural coupling. We introduce a hierarchical generative pMEM that links latent binary network states to continuous observations. Node-specific baseline and gain parameters model amplitude modulation, compound-symmetry noise captures shared residual covariance, and, for electroencephalography/magnetoencephalography (EEG/MEG), the electromagnetic leadfield is included as a generative forward model rather than a preprocessing inverse. Model parameters and latent states are jointly estimated using exact posterior enumeration for the small networks analyzed here and a mean-field extension for larger networks. Controlled simulations demonstrated two complementary advantages of the proposed framework. Residual-covariance modeling improved recovery of pMEM fields, couplings, and latent states by accounting for shared fluctuations, with the clearest gains when residual spatial correlation was sufficiently strong. The generative leadfield model further improved sensor-space inference by avoiding inverse-first source reconstruction, including settings in which covariance modeling alone offered limited gains. Resting-state EEG validation showed higher residual correlation during eyes-closed than eyes-open rest, consistent with elevated and spatially coherent alpha activity. Applied further to propofol sedation EEG (alpha-band amplitude envelopes, 8–13 Hz), the fitted 6-node default mode network (DMN) model showed pipeline-dependent condition effects in residual spatial correlation and basin entropy, not apparent under the conventional demean-based pMEM.},
    issn = {2837-6056},
    doi = {10.1162/IMAG.a.1415},
    url = {https://doi.org/10.1162/IMAG.a.1415},
    eprint = {https://direct.mit.edu/imag/article-pdf/doi/10.1162/IMAG.a.1415/2631403/imag.a.1415.pdf},
}

```
