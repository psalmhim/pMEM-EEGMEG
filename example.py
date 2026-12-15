"""
Minimal simulate-and-invert example (direct-observation model, N = 6 nodes).

1. Draw ground-truth (h, J, beta0, beta1) and simulate y(t) = beta0 + beta1*z(t) + eps(t)
   with compound-symmetry noise (sigma2 = 0.5, rho = 0.6).
2. Invert it with the hierarchical pMEM EM (PMEMObsSimple) and with the conventional
   demean-and-threshold pipeline.
3. Print how well each recovers the parameters.

Run: python example.py   (a few seconds)
"""
import numpy as np

from pmem_obs import (PMEMObsSimple, fit_pmem_pseudolikelihood, make_sym_upper,
                      rel_err, simulate_pmem_basic)

N, T, SIGMA2, RHO = 6, 1000, 0.5, 0.6
rng = np.random.default_rng(0)

# --- 1. simulate -----------------------------------------------------------
h = rng.normal(-0.2, 0.2, N)
J = make_sym_upper(rng.normal(0.0, 0.4, (N, N)))
beta0 = rng.normal(0.0, 0.5, N)
beta1 = 1.0 + 0.2 * rng.standard_normal(N)
Y, Z = simulate_pmem_basic(T, h, J, beta0, beta1, sigma2=SIGMA2, rho=RHO, seed=1)

# --- 2. invert -------------------------------------------------------------
model = PMEMObsSimple(Y, n_iter=100)
h_hat, J_hat, beta0_hat, beta1_hat, m = model.fit()

h_dm, J_dm = fit_pmem_pseudolikelihood((Y > Y.mean(axis=0)).astype(int))  # demean + threshold

# --- 3. report -------------------------------------------------------------
iu = np.triu_indices(N, 1)
print(f"noise      sigma2 true {SIGMA2:.2f} est {model.sigma2:.2f} | rho true {RHO:.2f} est {model.rho:.2f}")
print(f"beta0/beta1 relative error: {rel_err(beta0, beta0_hat):.3f} / {rel_err(beta1, beta1_hat):.3f}")
print(f"couplings J: relative error  EM {rel_err(J, J_hat):.2f}  demean {rel_err(J, J_dm):.2f}")
print(f"             correlation     EM {np.corrcoef(J[iu], J_hat[iu])[0, 1]:.2f}  "
      f"demean {np.corrcoef(J[iu], J_dm[iu])[0, 1]:.2f}")
print(f"fields h:    relative error  EM {rel_err(h, h_hat):.2f}  demean {rel_err(h, h_dm):.2f}")
print(f"latent states z(t): EM accuracy {np.mean((m > 0.5) == Z):.3f}")
