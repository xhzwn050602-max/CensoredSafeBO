"""CPU-only numerical verification of Propositions 1-3 and Theorems 1-2 for CensoredSafeBO.

Verifies:
1. Proposition 1: Sampford's inequality h(u)(h(u)+u) in (0, 1), exact truncated-normal
   variance identity, finite-difference gradient/Hessian of CensoredLaplaceGP, and
   unique global MAP convergence from distinct initializations.
2. Theorem 1: Closed-form I_Probit(f), I_Tobit(f), Delta(u), I_Surv(f), and I_Dual(f)
   against numerical quadrature (1D scipy.integrate.quad) and Monte Carlo score variance,
   plus correlated bivariate-Gaussian dual channel dominance I_Dual >= max(I_Tobit, I_Surv)
   and asymptotic safe/unsafe boundary limits across u in [-8, +8].
3. Theorem 2: Finite-sample Hoeffding-ratio concentration of M1 queueing-renewal
   timing prior u_hat_emp(s, K) across m in {10, 20, 30, 50} and chunk lengths s.
4. Proposition 2: Analytical short-abort cost-denominator ranking inversion in EIpu.
5. Proposition 3: Fixed-threshold Tobit censoring (b_i = 0) zero score/MLE bias vs
   strictly positive score bias, risk overestimation, and P_safe MSE degradation under
   discrete-time jump overshoots (b_i = R > 0), including a 128-trace GP check.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy import integrate
from scipy.linalg import cho_factor, cho_solve
from scipy.special import erfcx, log_ndtr, ndtr
from scipy.stats import multivariate_normal

# Import prototype CensoredLaplaceGP in read-only fashion to check exact implementation parity
STEP6_1_DIR = Path(__file__).resolve().parents[1] / "experiments" / "step6_1_prototype"
sys.path.insert(0, str(STEP6_1_DIR))
from censored_gp import CensoredLaplaceGP, _mills, tobit_terms  # noqa: E402


def inv_mills(u: np.ndarray | float) -> np.ndarray:
    """Numerically stable inverse Mills ratio h(u) = phi(u) / Phi(u)."""
    u_arr = np.asarray(u, dtype=np.float64)
    return _mills(u_arr)


def std_norm_pdf(u: np.ndarray | float) -> np.ndarray:
    return np.exp(-0.5 * np.asarray(u, dtype=np.float64) ** 2) / math.sqrt(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Closed-form Fisher information expressions from Theorem 1
# ---------------------------------------------------------------------------

def fisher_probit_closed(f: np.ndarray, sigma_z: float) -> np.ndarray:
    u = np.asarray(f, dtype=np.float64) / sigma_z
    # phi(u)^2 / (Phi(u) * Phi(-u)) = phi(u) * (h(u) + h(-u)) avoids 0/0 in tails
    phi_u = std_norm_pdf(u)
    return (phi_u * (inv_mills(u) + inv_mills(-u))) / (sigma_z ** 2)


def fisher_tobit_closed(f: np.ndarray, sigma_z: float) -> np.ndarray:
    u = np.asarray(f, dtype=np.float64) / sigma_z
    h_u = inv_mills(u)
    phi_u = std_norm_pdf(u)
    return (ndtr(-u) + phi_u * (h_u + u)) / (sigma_z ** 2)


def fisher_delta_closed(u: np.ndarray) -> np.ndarray:
    """Exact normalized difference Delta(u) = sigma_z^2 * (I_Tobit - I_Probit)."""
    u = np.asarray(u, dtype=np.float64)
    h_neg = inv_mills(-u)
    return ndtr(-u) * (1.0 - h_neg * (h_neg - u))


def fisher_surv_closed(f: np.ndarray, gamma: float, sigma_s: float) -> np.ndarray:
    v = -gamma * np.asarray(f, dtype=np.float64) / sigma_s
    h_v = inv_mills(v)
    phi_v = std_norm_pdf(v)
    return (gamma ** 2 / sigma_s ** 2) * (ndtr(-v) + phi_v * (h_v + v))


# ---------------------------------------------------------------------------
# 1. Proposition 1 checks
# ---------------------------------------------------------------------------

def verify_proposition_1(rng: np.random.Generator) -> None:
    print("=== [1] Verifying Proposition 1 (Sampford, Curvature, Global Newton-Laplace) ===")
    # 1a. Sampford's inequality and truncated normal variance identity on u in [-30, 30]
    u_grid = np.linspace(-30.0, 30.0, 601)
    h_u = inv_mills(u_grid)
    curv = h_u * (h_u + u_grid)
    assert np.all(curv > 0.0), f"Curvature lower bound violated: min={curv.min()}"
    assert np.all(curv < 1.0), f"Curvature upper bound violated: max={curv.max()}"

    # Check Var(X | X <= u) = 1 - h(u)(h(u)+u) via quadrature for u in [-5, 5]
    max_var_err = 0.0
    for u_val in np.linspace(-5.0, 5.0, 21):
        p_u = float(ndtr(u_val))
        ex, _ = integrate.quad(
            lambda x: x * math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi),
            -np.inf, u_val, epsabs=1e-13, epsrel=1e-13,
        )
        ex2, _ = integrate.quad(
            lambda x: (x * x) * math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi),
            -np.inf, u_val, epsabs=1e-13, epsrel=1e-13,
        )
        var_quad = (ex2 / p_u) - (ex / p_u) ** 2
        var_closed = 1.0 - float(inv_mills(u_val) * (inv_mills(u_val) + u_val))
        max_var_err = max(max_var_err, abs(var_quad - var_closed))
    assert max_var_err < 1e-11, f"Truncated normal variance mismatch: {max_var_err}"
    print(f"  Sampford inequality on [-30, 30]: min={curv.min():.3e}, max={curv.max():.12f}; "
          f"quad Var(X|X<=u) max err={max_var_err:.3e}")

    # 1b. Finite-difference gradient and Hessian check for tobit_terms
    n = 24
    f_test = rng.normal(0.0, 1.5, size=n)
    values = rng.normal(0.0, 1.0, size=n)
    censored = rng.random(n) < 0.5
    thresholds = rng.normal(0.0, 0.5, size=n)
    sigma = 0.35
    ll, grad, W = tobit_terms(f_test, values, censored, sigma=sigma, thresholds=thresholds)
    assert np.all((W > 0.0) & (W <= sigma ** -2 + 1e-12))

    eps_g = 1e-6
    eps_h = 1e-4
    grad_fd = np.zeros(n)
    hess_fd = np.zeros(n)
    hess_grad_fd = np.zeros(n)
    for i in range(n):
        f_p = f_test.copy(); f_p[i] += eps_g
        f_m = f_test.copy(); f_m[i] -= eps_g
        ll_p, g_p, _ = tobit_terms(f_p, values, censored, sigma=sigma, thresholds=thresholds)
        ll_m, g_m, _ = tobit_terms(f_m, values, censored, sigma=sigma, thresholds=thresholds)
        grad_fd[i] = (ll_p[i] - ll_m[i]) / (2.0 * eps_g)
        hess_grad_fd[i] = -(g_p[i] - g_m[i]) / (2.0 * eps_g)

        f_ph = f_test.copy(); f_ph[i] += eps_h
        f_mh = f_test.copy(); f_mh[i] -= eps_h
        ll_ph, _, _ = tobit_terms(f_ph, values, censored, sigma=sigma, thresholds=thresholds)
        ll_mh, _, _ = tobit_terms(f_mh, values, censored, sigma=sigma, thresholds=thresholds)
        hess_fd[i] = -(ll_ph[i] - 2.0 * ll[i] + ll_mh[i]) / (eps_h ** 2)
    grad_err = float(np.max(np.abs(grad - grad_fd)))
    hess_err = float(np.max(np.abs(W - hess_fd)))
    hess_grad_err = float(np.max(np.abs(W - hess_grad_fd)))
    assert grad_err < 1e-8 and hess_err < 1e-5 and hess_grad_err < 1e-7, (
        f"FD check failed: grad={grad_err}, hess={hess_err}, hess_grad={hess_grad_err}"
    )
    print(f"  tobit_terms FD check: max |grad_err|={grad_err:.3e}, "
          f"max |W_err(2nd-FD)|={hess_err:.3e}, max |W_err(grad-FD)|={hess_grad_err:.3e}")

    # 1c. Global MAP uniqueness from multiple random initializations + PSD variance
    X = rng.uniform(0.0, 1.0, size=(18, 2))
    # Include duplicate point to test repeated configuration stability
    X = np.vstack([X, X[0:2]])
    y_val = rng.normal(-0.2, 0.8, size=len(X))
    cens = y_val > 0.0
    thresh = np.where(cens, 0.0, y_val)

    gp = CensoredLaplaceGP(noise=0.25).fit(X, y_val, censored=cens, thresholds=thresh)
    f_map_ref = gp.f.copy()
    K = gp.K
    L_K = np.linalg.cholesky(K)
    max_init_diff = 0.0
    for trial in range(5):
        a = rng.normal(0.0, 3.0, size=len(X))
        for _ in range(100):
            f_cur = gp.mean + L_K @ a
            ll_cur, g_cur, W_cur = tobit_terms(f_cur, y_val, cens, sigma=gp.noise, thresholds=thresh)
            grad_a = L_K.T @ g_cur - a
            H_a = np.eye(len(X)) + L_K.T @ (W_cur[:, None] * L_K)
            step = cho_solve(cho_factor(H_a, lower=True), grad_a)
            if np.max(np.abs(step)) < 1e-11:
                break
            old_obj = ll_cur.sum() - 0.5 * (a @ a)
            scale = 1.0
            while scale >= 2 ** -20:
                cand = a + scale * step
                new_obj = tobit_terms(gp.mean + L_K @ cand, y_val, cens, sigma=gp.noise, thresholds=thresh)[0].sum() - 0.5 * (cand @ cand)
                if new_obj >= old_obj - 1e-12:
                    a = cand
                    break
                scale *= 0.5
        f_trial = gp.mean + L_K @ a
        max_init_diff = max(max_init_diff, float(np.max(np.abs(f_trial - f_map_ref))))

    X_star = rng.uniform(0.0, 1.0, size=(50, 2))
    mu_star, var_star = gp.predict(X_star)
    assert max_init_diff < 1e-9, f"Multiple initializations did not converge to same MAP: {max_init_diff}"
    assert np.all((var_star >= 0.0) & (var_star <= gp.variance + 1e-12))
    print(f"  Global MAP uniqueness (5 random starts, w/ duplicates): max diff={max_init_diff:.3e}; "
          f"var_star in [{var_star.min():.4f}, {var_star.max():.4f}]")


# ---------------------------------------------------------------------------
# 2. Theorem 1 checks (Quadrature + Monte Carlo + Correlated Joint Channel)
# ---------------------------------------------------------------------------

def _quad_tobit_fisher(f: float, sigma_z: float) -> float:
    """Compute E[(d_f ell_Tobit)^2] directly by 1D quadrature on Z <= 0 plus abort term."""
    u = f / sigma_z
    # Continuous safe part: int_{-inf}^{0} ((z - f)/sigma_z^2)^2 * N(z; f, sigma_z^2) dz
    # Change variable x = (z - f)/sigma_z in (-inf, -u]
    safe_part, _ = integrate.quad(
        lambda x: (x * x / (sigma_z ** 2)) * math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi),
        -np.inf, -u, epsabs=1e-13, epsrel=1e-13,
    )
    # Censored abort part: Phi(u) * (h(u) / sigma_z)^2
    h_u = float(inv_mills(u))
    abort_part = float(ndtr(u)) * (h_u / sigma_z) ** 2
    return safe_part + abort_part


def _quad_surv_fisher(f: float, gamma: float, sigma_s: float) -> float:
    """Compute E[(d_f ell_Surv)^2] directly by 1D quadrature on S < 0 plus safe censored term."""
    v = -gamma * f / sigma_s
    # Aborted part: S = -gamma*f + eps_s < 0 => x = eps_s/sigma_s < gamma*f/sigma_s = -v
    abort_part, _ = integrate.quad(
        lambda x: ((gamma * x / sigma_s) ** 2) * math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi),
        -np.inf, -v, epsabs=1e-13, epsrel=1e-13,
    )
    h_v = float(inv_mills(v))
    safe_part = float(ndtr(v)) * ((gamma * h_v / sigma_s) ** 2)
    return abort_part + safe_part


def _joint_dual_loglik_single(
    f: float, z: float, s: float, sigma_z: float, gamma: float, sigma_s: float, rho: float
) -> float:
    """Exact log-likelihood of correlated dual observation (Z*1{Z<=0}, 1{Z>0}, S*1{S<0}, 1{S>=0})."""
    cz = z > 0.0
    cs = s < 0.0
    mu_z = f
    mu_s = -gamma * f
    if (not cz) and cs:
        # Both Z <= 0 and S < 0 observed exactly
        cov = np.array([[sigma_z ** 2, rho * sigma_z * sigma_s],
                        [rho * sigma_z * sigma_s, sigma_s ** 2]])
        return float(multivariate_normal.logpdf([z, s], mean=[mu_z, mu_s], cov=cov))
    if (not cz) and (not cs):
        # Z = z <= 0 observed, S >= 0 right-censored
        ll_z = -0.5 * ((z - mu_z) / sigma_z) ** 2 - math.log(sigma_z * math.sqrt(2.0 * math.pi))
        cond_mean_s = mu_s + rho * (sigma_s / sigma_z) * (z - mu_z)
        cond_std_s = sigma_s * math.sqrt(1.0 - rho ** 2)
        ll_s = float(log_ndtr((cond_mean_s - 0.0) / cond_std_s))  # P(S >= 0 | Z=z)
        return ll_z + ll_s
    if cz and cs:
        # Z > 0 right-censored, S = s < 0 observed
        ll_s = -0.5 * ((s - mu_s) / sigma_s) ** 2 - math.log(sigma_s * math.sqrt(2.0 * math.pi))
        cond_mean_z = mu_z + rho * (sigma_z / sigma_s) * (s - mu_s)
        cond_std_z = sigma_z * math.sqrt(1.0 - rho ** 2)
        ll_z = float(log_ndtr((cond_mean_z - 0.0) / cond_std_z))  # P(Z > 0 | S=s)
        return ll_s + ll_z
    # Both Z > 0 and S >= 0 right-censored: P(Z > 0, S >= 0) = P(-eps_z < f, -eps_s <= -gamma*f)
    cov_neg = np.array([[sigma_z ** 2, rho * sigma_z * sigma_s],
                        [rho * sigma_z * sigma_s, sigma_s ** 2]])
    prob = float(multivariate_normal.cdf([mu_z, mu_s], mean=[0.0, 0.0], cov=cov_neg))
    return math.log(max(prob, 1e-300))


def verify_theorem_1(rng: np.random.Generator) -> None:
    print("=== [2] Verifying Theorem 1 (Fisher Info Closed Forms & Strict Dominance) ===")
    sigma_z, gamma, sigma_s = 0.4, 1.2, 0.5
    u_grid = np.linspace(-8.0, 8.0, 161)
    f_grid = u_grid * sigma_z

    i_prob = fisher_probit_closed(f_grid, sigma_z)
    i_tobit = fisher_tobit_closed(f_grid, sigma_z)
    i_surv = fisher_surv_closed(f_grid, gamma, sigma_s)
    i_dual_indep = i_tobit + i_surv
    delta_closed = fisher_delta_closed(u_grid)
    delta_direct = (sigma_z ** 2) * (i_tobit - i_prob)

    # 2a. Verify Delta(u) algebraic identity and strict positivity globally on [-8, +8]
    delta_identity_err = float(np.max(np.abs(delta_closed - delta_direct)))
    assert delta_identity_err < 1e-12, f"Delta(u) identity error: {delta_identity_err}"
    assert np.all(delta_direct > 0.0), f"Strict dominance failed: min Delta={delta_direct.min()}"
    print(f"  Delta(u) = sigma_z^2*(I_Tobit - I_Probit) on [-8, +8]: "
          f"min={delta_direct.min():.3e} > 0, identity err={delta_identity_err:.3e}")

    # 2b. Verify closed forms against high-precision 1D numerical quadrature across [-8, +8]
    max_tobit_quad_err = 0.0
    max_surv_quad_err = 0.0
    for f_val, t_closed, s_closed in zip(f_grid, i_tobit, i_surv):
        t_quad = _quad_tobit_fisher(float(f_val), sigma_z)
        s_quad = _quad_surv_fisher(float(f_val), gamma, sigma_s)
        max_tobit_quad_err = max(max_tobit_quad_err, abs(t_closed - t_quad))
        max_surv_quad_err = max(max_surv_quad_err, abs(s_closed - s_quad))
    assert max_tobit_quad_err < 1e-10, f"Tobit quad mismatch: {max_tobit_quad_err}"
    assert max_surv_quad_err < 1e-10, f"Surv quad mismatch: {max_surv_quad_err}"
    print(f"  1D Quadrature verification on [-8, +8]: "
          f"max |I_Tobit err|={max_tobit_quad_err:.3e}, max |I_Surv err|={max_surv_quad_err:.3e}")

    # 2c. Verify against Monte Carlo score variance at representative points
    n_mc = 400_000
    for u_val in [-3.0, -1.0, 0.0, 1.0, 3.0]:
        f_val = u_val * sigma_z
        eps_z = rng.normal(0.0, sigma_z, size=n_mc)
        eps_s = rng.normal(0.0, sigma_s, size=n_mc)
        z = f_val + eps_z
        s = -gamma * f_val + eps_s

        # Probit score
        c = z > 0.0
        sc_prob = np.where(c, inv_mills(u_val), -inv_mills(-u_val)) / sigma_z
        # Tobit score
        sc_tobit = np.where(c, inv_mills(u_val) / sigma_z, (z - f_val) / (sigma_z ** 2))
        # Surv score
        v_val = -gamma * f_val / sigma_s
        sc_surv = np.where(s < 0.0, -gamma * (s + gamma * f_val) / (sigma_s ** 2),
                           -gamma * inv_mills(v_val) / sigma_s)
        # Dual score (independent channels)
        sc_dual = sc_tobit + sc_surv

        mc_prob = float(np.var(sc_prob))
        mc_tobit = float(np.var(sc_tobit))
        mc_surv = float(np.var(sc_surv))
        mc_dual = float(np.var(sc_dual))

        th_prob = float(fisher_probit_closed(f_val, sigma_z))
        th_tobit = float(fisher_tobit_closed(f_val, sigma_z))
        th_surv = float(fisher_surv_closed(f_val, gamma, sigma_s))
        th_dual = th_tobit + th_surv

        assert abs(mc_prob - th_prob) < 0.04, f"MC probit mismatch at u={u_val}: {mc_prob} vs {th_prob}"
        assert abs(mc_tobit - th_tobit) < 0.04, f"MC tobit mismatch at u={u_val}: {mc_tobit} vs {th_tobit}"
        assert abs(mc_surv - th_surv) < 0.04, f"MC surv mismatch at u={u_val}: {mc_surv} vs {th_surv}"
        assert abs(mc_dual - th_dual) < 0.06, f"MC dual mismatch at u={u_val}: {mc_dual} vs {th_dual}"
    print("  Monte Carlo score variance (N=400,000) matches closed forms across u in {-3,-1,0,1,3}.")

    # 2d. Correlated dual channel verification (rho in {-0.7, 0.0, +0.7})
    n_corr = 60_000
    h_fd = 1e-4
    for rho in [-0.7, 0.0, 0.7]:
        cov = np.array([[sigma_z ** 2, rho * sigma_z * sigma_s],
                        [rho * sigma_z * sigma_s, sigma_s ** 2]])
        for u_val in [-2.0, 0.0, 2.0]:
            f_val = u_val * sigma_z
            draws = rng.multivariate_normal([f_val, -gamma * f_val], cov, size=n_corr)
            scores = np.array([
                (_joint_dual_loglik_single(f_val + h_fd, z_i, s_i, sigma_z, gamma, sigma_s, rho)
                 - _joint_dual_loglik_single(f_val - h_fd, z_i, s_i, sigma_z, gamma, sigma_s, rho)) / (2.0 * h_fd)
                for z_i, s_i in draws
            ])
            i_dual_corr = float(np.mean(scores ** 2))
            bound = max(float(fisher_tobit_closed(f_val, sigma_z)),
                        float(fisher_surv_closed(f_val, gamma, sigma_s)))
            assert i_dual_corr >= bound - 0.08, (
                f"Correlated dominance violated at rho={rho}, u={u_val}: {i_dual_corr} < {bound}"
            )
    print("  Correlated dual channel (rho in {-0.7, 0.0, +0.7}) satisfies I_Dual >= max(I_Tobit, I_Surv).")

    # 2e. Asymptotic regimes check at u = -8 and u = +8
    assert i_prob[0] < 1e-10
    assert abs(i_tobit[0] - sigma_z ** -2) < 1e-10
    assert i_prob[-1] < 1e-10 and i_tobit[-1] < 1e-10
    assert i_dual_indep[0] >= sigma_z ** -2 - 1e-10
    assert i_dual_indep[-1] >= (gamma ** 2 / sigma_s ** 2) - 1e-10
    print(f"  Asymptotics at u=-8: I_Probit={i_prob[0]:.2e}, I_Tobit={i_tobit[0]:.4f} "
          f"(limit {sigma_z**-2:.4f}), I_Dual={i_dual_indep[0]:.4f}")
    print(f"  Asymptotics at u=+8: I_Probit={i_prob[-1]:.2e}, I_Tobit={i_tobit[-1]:.2e}, "
          f"I_Dual={i_dual_indep[-1]:.4f} (limit {gamma**2/sigma_s**2:.4f})")


# ---------------------------------------------------------------------------
# 3. Theorem 2 checks (M1 Queueing-Renewal Concentration)
# ---------------------------------------------------------------------------

def verify_theorem_2(rng: np.random.Generator) -> None:
    print("=== [3] Verifying Theorem 2 (M1 Finite-Sample Concentration) ===")
    # Multimodal realistic latency distribution on [1, d_max]
    delays_support = np.array([2.0, 3.0, 5.0, 8.0, 12.0])
    probs = np.array([0.35, 0.30, 0.20, 0.10, 0.05])
    d_max = float(delays_support.max())
    delta = 0.05
    n_trials = 10_000

    for s in [4.0, 8.0, 14.0]:
        u_star = float(np.sum(probs * np.maximum(delays_support - s, 0.0)) / np.sum(probs * (delays_support + s)))
        for m in [10, 20, 30, 50]:
            draws = rng.choice(delays_support, size=(n_trials, m), p=probs)
            num = np.maximum(draws - s, 0.0).mean(axis=1)
            den = (draws + s).mean(axis=1)
            u_hat = num / den
            errs = np.abs(u_hat - u_star)
            emp_q95 = float(np.quantile(errs, 1.0 - delta))
            hoeffding_bound = ((1.0 - u_star) * max(d_max - s, 0.0) / (1.0 + s)) * math.sqrt(math.log(2.0 / delta) / (2.0 * m))
            assert emp_q95 <= hoeffding_bound + 1e-12, (
                f"Concentration bound violated at s={s}, m={m}: q95={emp_q95} > bound={hoeffding_bound}"
            )
            if m == 20:
                print(f"  s={s:4.1f}, m={m}: u*={u_star:.4f}, emp 95% err={emp_q95:.4f} <= Hoeffding bound={hoeffding_bound:.4f}")

    # Corollary 1: Double-buffered short-chunk VLA renewal concentration (H >= s, cycle=max(d, s))
    delays_db = np.array([2.0, 3.0, 4.0, 5.0, 8.0, 9.0])
    probs_db = np.array([0.05, 0.15, 0.45, 0.20, 0.10, 0.05])
    d_max_db = float(delays_db.max())
    for s in [2.0, 4.0, 6.0, 8.0]:
        u_db_star = float(
            np.sum(probs_db * np.maximum(delays_db - s, 0.0))
            / np.sum(probs_db * np.maximum(delays_db, s))
        )
        for m in [10, 20, 30, 50]:
            draws = rng.choice(delays_db, size=(n_trials, m), p=probs_db)
            u_db_hat = np.maximum(draws - s, 0.0).mean(axis=1) / np.maximum(draws, s).mean(axis=1)
            emp_q95 = float(np.quantile(np.abs(u_db_hat - u_db_star), 1.0 - delta))
            bound_db = ((1.0 - u_db_star) * max(d_max_db - s, 0.0) / s) * math.sqrt(math.log(2.0 / delta) / (2.0 * m))
            assert emp_q95 <= bound_db + 1e-12, (
                f"Corollary 1 bound violated at s={s}, m={m}: q95={emp_q95} > bound={bound_db}"
            )
            if m == 10:
                print(f"  [Cor. 1 DB] s={s:3.1f}, m={m}: u_db*={u_db_star:.4f}, emp 95% err={emp_q95:.4f} <= bound={bound_db:.4f}")


# ---------------------------------------------------------------------------
# 4. Proposition 2 check (EIpu short-abort denominator trap)
# ---------------------------------------------------------------------------

def verify_proposition_2() -> None:
    print("=== [4] Verifying Proposition 2 (EIpu Cost-Denominator Trap) ===")
    w_star, p_star, ei_star = 160.0, 0.90, 0.20
    w_bad, p_bad, ei_bad = 16.0, 0.15, 0.30
    cei_star = ei_star * p_star
    cei_bad = ei_bad * p_bad
    eipu_star = cei_star / w_star
    eipu_bad = cei_bad / w_bad
    threshold = (w_bad / w_star) * (ei_star / ei_bad) * p_star
    assert cei_star > cei_bad
    assert p_bad > threshold
    assert eipu_bad > eipu_star
    print(f"  CEI(x*)={cei_star:.4f} > CEI(x_bad)={cei_bad:.4f}; "
          f"P_safe(x_bad)={p_bad:.2f} > thr={threshold:.3f} => "
          f"EIpu(x_bad)={eipu_bad:.5f} > EIpu(x*)={eipu_star:.5f} (inverted!)")


# ---------------------------------------------------------------------------
# 5. Proposition 3 check (Fixed threshold b_i=0 vs Discrete-Time Overshoot b_i=R)
# ---------------------------------------------------------------------------

def _solve_1d_tobit_mle(z: np.ndarray, cens: np.ndarray, b: np.ndarray, sigma_z: float) -> float:
    """Unique global maximizer of strictly concave 1D Tobit log-likelihood via damped Newton."""
    f = 0.0
    unc = ~cens
    for _ in range(60):
        grad = 0.0
        hess = 0.0
        if np.any(unc):
            grad += float(np.sum((z[unc] - f) / (sigma_z ** 2)))
            hess += float(np.sum(unc)) / (sigma_z ** 2)
        if np.any(cens):
            u = (f - b[cens]) / sigma_z
            h_u = inv_mills(u)
            grad += float(np.sum(h_u / sigma_z))
            hess += float(np.sum(h_u * (h_u + u))) / (sigma_z ** 2)
        step = grad / hess
        f += step
        if abs(step) < 1e-12:
            break
    return f


def _simulate_jump_overshoots(rng: np.random.Generator, z: np.ndarray) -> np.ndarray:
    """Discrete-time 20 Hz step-jump overshoot R in (0, Z] on {Z > 0}."""
    r = np.zeros_like(z)
    pos = z > 0.0
    if np.any(pos):
        u_draw = rng.uniform(0.35, 0.95, size=int(np.sum(pos)))
        z_pos = z[pos]
        # Model rigid-body jump spike (e.g. log(246/50) = 1.593 when latent peak >= 1.593)
        jump_floor = np.where(z_pos >= 1.59, 1.59, 0.0)
        r[pos] = np.minimum(z_pos, np.maximum(jump_floor, u_draw * z_pos))
    return r


def verify_proposition_3(rng: np.random.Generator) -> None:
    print("=== [5] Verifying Proposition 3 (Fixed b_i=0 vs Discrete-Time Overshoot b_i=R) ===")
    sigma_z = 0.45

    # 5a. Score expectation identity and positivity at true f*
    n_mc = 250_000
    for f_star in [-0.4, 0.0, 0.4]:
        z = f_star + rng.normal(0.0, sigma_z, size=n_mc)
        cens = z > 0.0
        r = _simulate_jump_overshoots(rng, z)

        sc_exact = np.where(cens, inv_mills(f_star / sigma_z) / sigma_z, (z - f_star) / (sigma_z ** 2))
        sc_over = np.where(cens, inv_mills((f_star - r) / sigma_z) / sigma_z, (z - f_star) / (sigma_z ** 2))
        bias_formula = np.mean(
            np.where(cens, (inv_mills((f_star - r) / sigma_z) - inv_mills(f_star / sigma_z)) / sigma_z, 0.0)
        )
        mean_sc_exact = float(np.mean(sc_exact))
        mean_sc_over = float(np.mean(sc_over))
        diff_identity = float(np.mean(sc_over - sc_exact) - bias_formula)

        assert abs(mean_sc_exact) < 0.015, f"Exact score not zero-mean at f*={f_star}: {mean_sc_exact}"
        assert abs(diff_identity) < 1e-14, f"Score bias identity error: {diff_identity}"
        assert mean_sc_over > 0.05, f"Overshoot score bias not strictly positive: {mean_sc_over}"
        print(f"  f*={f_star:+.1f}: E[score_exact]={mean_sc_exact:+.4f}, "
              f"E[score_overshoot]={mean_sc_over:+.4f} (>0), identity err={abs(diff_identity):.2e}")

    # 5b. Asymptotic MLE bias and P_safe MSE across repeated trials
    f_star = 0.15
    p_safe_true = float(ndtr(-f_star / sigma_z))
    n_samples = 2_000
    n_trials = 40
    f_hats_exact = np.empty(n_trials)
    f_hats_over = np.empty(n_trials)
    for t in range(n_trials):
        z = f_star + rng.normal(0.0, sigma_z, size=n_samples)
        cens = z > 0.0
        r = _simulate_jump_overshoots(rng, z)
        f_hats_exact[t] = _solve_1d_tobit_mle(z, cens, np.zeros_like(z), sigma_z)
        f_hats_over[t] = _solve_1d_tobit_mle(z, cens, r, sigma_z)

    p_hats_exact = ndtr(-f_hats_exact / sigma_z)
    p_hats_over = ndtr(-f_hats_over / sigma_z)
    mse_exact = float(np.mean((p_hats_exact - p_safe_true) ** 2))
    mse_over = float(np.mean((p_hats_over - p_safe_true) ** 2))
    bias_exact = float(np.mean(f_hats_exact) - f_star)
    bias_over = float(np.mean(f_hats_over) - f_star)

    assert abs(bias_exact) < 0.015, f"Exact MLE biased: {bias_exact}"
    assert bias_over > 0.10, f"Overshoot MLE did not overestimate f*: {bias_over}"
    assert np.all(p_hats_over < p_safe_true), "Overshoot P_safe not systematically underestimated"
    assert mse_over > 50.0 * mse_exact, f"Expected large MSE gap: {mse_over} vs {mse_exact}"
    print(f"  MLE (n={n_samples}, {n_trials} trials, f*={f_star}, P_safe*={p_safe_true:.4f}): "
          f"bias_exact={bias_exact:+.4f}, bias_overshoot={bias_over:+.4f}; "
          f"MSE(b=0)={mse_exact:.6f} vs MSE(b=R)={mse_over:.6f} ({mse_over / mse_exact:.1f}x worse)")

    # 5c. 128-trace 4x4 grid CensoredLaplaceGP verification (matching LIBERO-Spatial layout)
    grid_vals = np.linspace(0.0, 1.0, 4)
    gx, gy = np.meshgrid(grid_vals, grid_vals, indexing="ij")
    X_grid = np.column_stack([gx.ravel(), gy.ravel()])
    f_true_grid = -0.30 + 0.70 * X_grid[:, 0] + 0.30 * X_grid[:, 1]
    p_true_grid = ndtr(-f_true_grid / sigma_z)

    n_gp_trials = 25
    gp_mse_exact, gp_mse_over = [], []
    gp_emp_mse_exact, gp_emp_mse_over = [], []
    gp_bias_exact, gp_bias_over = [], []
    for _ in range(n_gp_trials):
        X_rep = np.repeat(X_grid, 8, axis=0)
        f_rep = np.repeat(f_true_grid, 8)
        z_rep = f_rep + rng.normal(0.0, sigma_z, size=len(f_rep))
        c_rep = z_rep > 0.0
        r_rep = np.where(c_rep, rng.uniform(0.70, 0.98, size=len(f_rep)) * np.maximum(z_rep, 0.0), 0.0)
        v_obs = np.where(c_rep, r_rep, z_rep)
        p_emp_grid = (~c_rep.reshape(16, 8)).mean(axis=1)

        gp_exact = CensoredLaplaceGP(noise=sigma_z).fit(
            X_rep, v_obs, censored=c_rep, thresholds=np.zeros_like(v_obs)
        )
        gp_over = CensoredLaplaceGP(noise=sigma_z).fit(
            X_rep, v_obs, censored=c_rep, thresholds=np.where(c_rep, r_rep, v_obs)
        )
        mu_ex, _ = gp_exact.predict(X_grid)
        mu_ov, _ = gp_over.predict(X_grid)
        p_ex = gp_exact.predict_prob_below(X_grid, threshold=0.0)
        p_ov = gp_over.predict_prob_below(X_grid, threshold=0.0)
        gp_mse_exact.append(float(np.mean((p_ex - p_true_grid) ** 2)))
        gp_mse_over.append(float(np.mean((p_ov - p_true_grid) ** 2)))
        gp_emp_mse_exact.append(float(np.mean((p_ex - p_emp_grid) ** 2)))
        gp_emp_mse_over.append(float(np.mean((p_ov - p_emp_grid) ** 2)))
        gp_bias_exact.append(float(np.mean(mu_ex - f_true_grid)))
        gp_bias_over.append(float(np.mean(mu_ov - f_true_grid)))

    mean_gp_mse_ex = float(np.mean(gp_mse_exact))
    mean_gp_mse_ov = float(np.mean(gp_mse_over))
    mean_emp_ex = float(np.mean(gp_emp_mse_exact))
    mean_emp_ov = float(np.mean(gp_emp_mse_over))
    assert mean_gp_mse_ov > mean_gp_mse_ex
    assert mean_emp_ov > 2.0 * mean_emp_ex
    assert np.mean(gp_bias_over) > np.mean(gp_bias_exact) + 0.15
    print(f"  128-trace GP (16x8, {n_gp_trials} seeds): "
          f"mean f_hat bias exact={np.mean(gp_bias_exact):+.4f} vs overshoot={np.mean(gp_bias_over):+.4f}; "
          f"true P_safe MSE(b=0)={mean_gp_mse_ex:.5f} vs MSE(b=R)={mean_gp_mse_ov:.5f}; "
          f"emp calib MSE(b=0)={mean_emp_ex:.5f} vs MSE(b=R)={mean_emp_ov:.5f} "
          f"({mean_emp_ov / mean_emp_ex:.1f}x reduction)")


def main() -> None:
    rng = np.random.default_rng(20261208)
    verify_proposition_1(rng)
    verify_theorem_1(rng)
    verify_theorem_2(rng)
    verify_proposition_2()
    verify_proposition_3(rng)
    print("\nALL THEORETICAL VERIFICATIONS PASSED (CPU-ONLY, 0 ERRORS).")


if __name__ == "__main__":
    main()
