"""Numerical and frozen-ledger checks for the Step 6.1 prototype."""
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr

from censored_gp import (CensoredLaplaceGP, ProbitLaplaceGP, estimate_timing_feasibility,
                         probit_terms, tobit_terms)
from run_libero_step6_1_replay import ROOT, ledger, profile_samples, timing, timing_prefix


def test_derivatives():
    u = np.linspace(-30, 10, 161)
    # Fourth-order central differences control both cancellation and
    # truncation across log probabilities ranging from about -454 to 0.
    step = 0.008
    errors = []
    for sigma in (.25, .8, 1.):
        f = u * sigma
        values = np.zeros_like(f)
        c = np.ones(len(f), bool)
        ll, g, w = tobit_terms(f, values, c, sigma)
        a, b, d, e = [log_ndtr(u + i * step) for i in (-2, -1, 1, 2)]
        g_numeric = (a - 8 * b + 8 * d - e) / (12 * step * sigma)
        w_numeric = (a - 16 * b + 30 * ll - 16 * d + e) / (12 * (step * sigma)**2)
        errors.append((np.max(abs(ll - log_ndtr(u))), np.max(abs(g - g_numeric)),
                       np.max(abs(w - w_numeric))))
        assert np.all(np.isfinite(w)) and np.min(w) > 0
    maxima = np.max(errors, axis=0)
    assert np.max(maxima) < 1e-7, maxima
    print("Tobit log-likelihood, gradient and curvature max errors:", maxima)


def compare_map(gp, terms):
    prior = np.linalg.cholesky(gp.K)

    def objective(a):
        ll, g, _ = terms(gp.mean + prior @ a)
        return 0.5 * (a @ a) - ll.sum(), a - prior.T @ g

    result = minimize(objective, np.zeros(len(gp.f)), jac=True, method="L-BFGS-B",
                      options={"ftol": 1e-16, "gtol": 1e-11, "maxiter": 1000, "maxcor": 40})
    error = np.max(abs(gp.f - (gp.mean + prior @ result.x)))
    assert error < 1e-7, (error, result.message)
    assert np.min(gp.predict(gp.X)[1]) >= 0
    return error


def test_map():
    errors = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        X = rng.random((8, 2))
        X[-1] = X[0]
        c = rng.random(8) < .5
        c[:2] = [True, False]
        v = rng.normal(size=8) / 2
        b = rng.normal(size=8) / 2
        gp = CensoredLaplaceGP(noise=.45, mean=.12).fit(X, v, c, b)
        errors.append(compare_map(gp, lambda f: tobit_terms(f, v, c, .45, b)))
    x = np.array([[.4, .6]])
    before = CensoredLaplaceGP().fit(x, [-.4], [0])
    after = CensoredLaplaceGP().fit(np.vstack([x, x]), [-.4, .2], [0, 1])
    assert after.predict(x)[0][0] > before.predict(x)[0][0]
    print("Mixed Tobit MAP max error:", max(errors))


def test_probit():
    errors = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        X = rng.random((8, 2))
        X[-1] = X[0]
        y = rng.integers(0, 2, 8)
        y[:2] = [0, 1]
        gp = ProbitLaplaceGP(noise=.45, mean=.12).fit(X, y)
        errors.append(compare_map(gp, lambda f: probit_terms(f, y, .45)))
    print("Probit MAP max error:", max(errors))


def test_m1():
    rows = ledger("grid_episodes.jsonl")
    assert len(rows) == 64
    metadata = json.loads((ROOT / "latency_profiles.json").read_text(encoding="utf-8"))
    profiles, _ = profile_samples(metadata, 30)
    estimate, realized = [], []
    rng = np.random.default_rng(17)
    for s, k in sorted({(r["s"], r["K"]) for r in rows}):
        u, p = estimate_timing_feasibility(*profiles[k], s, .10, 160, rng)
        assert .001 <= p <= 1
        estimate.append(u)
        realized.append(np.mean([timing(r)[1] for r in rows if (r["s"], r["K"]) == (s, k)]))
    correlation = np.corrcoef(estimate, realized)[0, 1]
    assert correlation > .999, correlation
    print("M1 config-mean Pearson r:", correlation,
          "MAE:", np.mean(abs(np.array(estimate) - realized)))


def test_timing_replay():
    def call(delay, missed):
        return dict(delay=delay, delay_executed=delay, underrun_steps=missed,
                    infer_ms=100., chunk_expired=False)
    row = dict(s=4, steps=160, wall_seconds=16, calls=[call(8, 8), call(8, 4), call(8, 4)])
    j, step, missed, wall = timing_prefix(row)
    assert (j, step, missed) == (3, 32, 8)
    assert abs(wall - (.3 + (16 - .3) * 32 / 160 + 1.5)) < 1e-12
    row["calls"][1] = call(22, 18)
    assert timing_prefix(row)[:3] == (2, 34, 18)


if __name__ == "__main__":
    test_derivatives()
    test_map()
    test_probit()
    test_m1()
    test_timing_replay()

