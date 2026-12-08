import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad, quad_vec, solve_ivp
from scipy.linalg import expm
from scipy.stats import multivariate_normal

from edfc.hawkes import Hawkes
from edfc import linear, particle
from edfc.experiments import paired_filter_benchmark as study
from edfc.experiments.paired_filter_benchmark import syst, transition, trial


CFG = json.loads((Path(__file__).parents[1] / "configs/frozen_filter_eval.json").read_text())
BETA = np.array([[1.6, 1.9], [0.7, 0.8]])
ALPHA = np.array([[0.34, 0.22], [0.18, 0.31]])


class HawkesTests(unittest.TestCase):
    def setUp(self):
        self.h = Hawkes([.7, .9], ALPHA, BETA)

    def test_recipient_source_recursion_against_history_sum(self):
        z = np.zeros((2, 2))
        times = [0.2, 0.55, 1.03, 1.11]
        channels = [0, 1, 1, 0]
        for t, i, ch in zip(times, range(4), channels):
            z = self.h.decay(z, t-(times[i-1] if i else 0.))
            z0 = np.zeros_like(z)
            for tj, cj in zip(times[:i], channels[:i]):
                z0[:, cj] += ALPHA[:, cj] * np.exp(-BETA[:, cj]*(t-tj))
            np.testing.assert_allclose(self.h.intensity(z), self.h.mu + z0.sum(axis=1), atol=3e-16)
            z = self.h.jump(z, ch)
            z0[:, ch] += ALPHA[:, ch]
            np.testing.assert_allclose(z, z0, atol=3e-16)

    def test_branching_and_validation(self):
        np.testing.assert_allclose(self.h.branching, ALPHA / BETA)
        with self.assertRaises(ValueError):
            Hawkes([.4, .4], BETA * 1.1, BETA)
        with self.assertRaises(ValueError):
            Hawkes([.4, .4], np.ones((2, 2)), np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            self.h.decay(np.zeros((2, 2)), -1.)
        with self.assertRaises(ValueError):
            self.h.jump(np.zeros((2, 2)), 2)

    def test_compensator_and_semigroup(self):
        z = np.array([[.12, .44], [.23, .10]])
        q = quad(lambda t: self.h.intensity(self.h.decay(z, t)).sum(), 0., 3.1)[0]
        self.assertAlmostEqual(q, self.h.integrated_total(z, 3.1), places=13)
        self.assertAlmostEqual(q, self.h.integrated_total(z, 1.) +
                               self.h.integrated_total(self.h.decay(z, 1.), 2.1), places=13)

    def test_forecast_independent_ode_solution_and_limit(self):
        z = np.array([[.12, .44], [.23, .10]])
        def rhs(_, v):
            zg = v.reshape((2, 2))
            return (-BETA*zg+ALPHA*(self.h.mu + zg.sum(axis=1))[None, :]).ravel()
        expected = solve_ivp(rhs, (0., 3.), z.ravel(), rtol=2e-12, atol=2e-13).y[:, -1].reshape((2, 2))
        np.testing.assert_allclose(self.h.mean_excitations(z, 3.), expected, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(self.h.intensity(self.h.mean_excitations(z, 130.)),
                                   np.linalg.solve(np.eye(2)-ALPHA/BETA, self.h.mu), atol=1e-12)

    def test_exact_seeded_poisson_limit(self):
        h = Hawkes([.3, .7], np.zeros_like(ALPHA), BETA)
        times, channels = h.simulate(90., np.random.default_rng(71))
        reference = np.random.default_rng(71)
        t, events, types = 0., [], []
        while True:
            t += reference.exponential(1.)
            if t >= 90.:
                break
            events.append(t)
            types.append(int(reference.random() >= .3))
        np.testing.assert_array_equal(times, events)
        np.testing.assert_array_equal(channels, types)

    def test_subcritical_simulation_mean_and_cap(self):
        t, c = self.h.simulate(9000., np.random.default_rng(937))
        counts = np.bincount(c[t >= 100.], minlength=2) / 8900.
        # 6% deterministic-seed check, not a statistical confidence interval.
        np.testing.assert_allclose(counts, self.h.stationary_mean, rtol=.06)
        self.assertTrue(np.all(np.diff(t)>0))
        with self.assertRaises(RuntimeError):
            self.h.simulate(1000., np.random.default_rng(937), max_events=1)


class LinearTests(unittest.TestCase):
    def test_scalar_ou_closed_form(self):
        phi, g, q = linear.discretize([[-1.2]], [[.2]], [[.46]], .75)
        np.testing.assert_allclose(phi, [[np.exp(-.9)]], atol=1e-15)
        np.testing.assert_allclose(g, [[.2*(-np.expm1(-.9))/1.2]], atol=1e-15)
        np.testing.assert_allclose(q, [[.46**2*(-np.expm1(-1.8))/2.4]], atol=1e-15)

    def test_non_normal_integrals_and_singular_drift(self):
        A = np.array([[0.,1.,3.], [0.,-.3,-.7], [0.,0.,-1.4]])
        B = np.array([[.2], [.7], [-.4]])
        S = np.array([[1.,.25], [-.7, .8], [0.1, 0.]])
        phi, g, q = linear.discretize(A, B, S, 1.3)
        direct_g = quad_vec(lambda t: expm(A*t) @ B, 0., 1.3, epsabs=1e-12)[0]
        direct_q = quad_vec(lambda t: (expm(A*t) @ S) @ (expm(A*t) @ S).T, 0., 1.3, epsabs=1e-12)[0]
        np.testing.assert_allclose(phi, expm(A*1.3), atol=1e-13)
        np.testing.assert_allclose(g, direct_g, atol=1e-13)
        np.testing.assert_allclose(q, direct_q, atol=1e-13)

    def test_long_stable_step_and_zero_duration(self):
        f,g,q = linear.discretize([[-5.]], [[1.]], [[2.]], 300.)
        np.testing.assert_allclose([f[0,0], g[0,0], q[0,0]], [0, .2, .4], atol=1e-13)
        f,g,q = linear.discretize([[-5.]], [[1.]], [[2.]], 0.)
        np.testing.assert_array_equal([f[0,0], g[0,0], q[0,0]], [1, 0, 0])

    def test_reference_study_diagonal_specialization(self):
        p = syst(CFG)
        for dt in (0, .003, .71, 1., 18.):
            phi, drift, q = transition(p, dt)
            Phi, G, Q = linear.discretize(np.diag(p["drift"]), p["constant_input_drift"][:, None],
                                          np.diag(p["brownian_sigma"]), dt)
            np.testing.assert_allclose(np.diag(phi), Phi, rtol=1e-12, atol=1e-15)
            np.testing.assert_allclose(drift, G[:, 0], rtol=1e-12, atol=1e-15)
            np.testing.assert_allclose(np.diag(q), Q, rtol=1e-12, atol=1e-15)

    def test_update_against_information_form_and_mark_density(self):
        m = np.array([0.9, -.5])
        p = np.array([[1.1, .23], [.23, .42]])
        h = np.array([[0.7, -.45], [.2, .8]])
        r = np.array([[.25, .06], [.06, .31]])
        y = np.array([.58, -.14])
        m2, p2, ll = linear.update(m, p, h, r, y)
        ans_p = np.linalg.inv(np.linalg.inv(p) + h.T @ np.linalg.inv(r) @ h)
        ans_m = ans_p @ (np.linalg.solve(p, m) + h.T @ np.linalg.solve(r, y))
        np.testing.assert_allclose(p2, ans_p, atol=1e-15)
        np.testing.assert_allclose(m2, ans_m, atol=1e-15)
        self.assertAlmostEqual(ll, multivariate_normal.logpdf(y, h @ m, h @ p @ h.T+r), places=13)

    def test_independent_gaussian_jump_then_observe(self):
        m, p, j, r = np.array([.1]), np.array([[.4]]), np.array([.2]), np.array([[.3]])
        mj, pj = linear.jump(m, p, j, r)
        mu, cov, _ = linear.update(mj, pj, [1.], .7, .9)
        np.testing.assert_allclose([mu[0], cov[0,0]], [.6, .35])


class ParticleTests(unittest.TestCase):
    def test_normalization_log_shift_and_ess(self):
        p, e = particle.normalize([-1000, -1000, -np.inf])
        np.testing.assert_array_equal(p, [.5, .5, 0])
        self.assertEqual(e, 2.)
        with self.assertRaises(ValueError):
            particle.normalize([-np.inf, -np.inf])

    def test_systematic_resampling_support(self):
        rng = np.random.default_rng(9)
        np.testing.assert_array_equal(particle.systematic_resample([1.,1.,1.,1.], rng), [0,1,2,3])
        np.testing.assert_array_equal(particle.systematic_resample([0.,0.,1.,0.], rng), [2,2,2,2])
        class EdgeDraw:
            def random(self):
                return np.nextafter(1., 0.)
        np.testing.assert_array_equal(particle.systematic_resample([1.,1.,1.,1.], EdgeDraw()), [0,1,2,3])
        with self.assertRaises(ValueError):
            particle.systematic_resample([0.,0.], rng)

    def test_matched_single_mode_oracle_and_mismatch(self):
        good = trial(CFG, "near_critical", 1239)
        bad = trial(CFG, "fixed_excitation_mismatch", 1239)
        self.assertEqual(good["num_events"], bad["num_events"])
        self.assertEqual(good["kf_state_rmse"], bad["kf_state_rmse"])
        self.assertAlmostEqual(good["pf_state_rmse"], bad["pf_state_rmse"], places=14)
        self.assertEqual(bad["kf_state_rmse"], bad["exact_state_rmse"])
        self.assertEqual(good["kf_intensity_rmse"], 0.)
        self.assertGreater(bad["kf_intensity_rmse"], 0.)

    def test_static_mode_event_and_gap_use_pre_and_post_event_intensity(self):
        p = syst(CFG)
        _, bank = study.laws(CFG, "unknown_regime")
        ch, when, horizon, y = 1, .25, 1., .17
        zero = np.zeros((2, 2))
        phi, g, q = transition(p, when)
        H = p["measurement_rows"][ch]
        score_full, score_mark = [], []
        for k, model in enumerate(bank):
            var = H**2 @ ((p["initial_std"]*phi)**2 + q + p["jump_std"]**2)
            var += p["measurement_std"][ch]**2
            d = y - H @ (g + p["jump_means"][k, ch])
            mark = -.5 * (np.log(var) + d**2 / var)
            score_mark.append(mark)
            post = model.jump(zero, ch)
            timing = (-model.integrated_total(zero, when) + np.log(model.mu[ch])
                      -model.integrated_total(post, horizon-when))
            score_full.append(mark + timing)
        synthetic_rows = [(when, ch, y, np.zeros(2), np.zeros(2)),
                          (horizon, -1, None, np.zeros(2), np.zeros(2))]
        with patch.object(study, "trajectory", return_value=(p, bank, synthetic_rows, np.random.default_rng(7), 1, 1)):
            actual = trial(CFG, "unknown_regime", 9)
        self.assertAlmostEqual(actual["correct_mode_prob_exact"], particle.normalize(score_full)[0][1], places=14)
        self.assertAlmostEqual(actual["correct_mode_prob_mark_only"], particle.normalize(score_mark)[0][1], places=14)

    def test_static_mode_gap_likelihood_and_repeatability(self):
        config = dict(CFG, horizon_seconds=1)
        # Ensure the test actually exercises silence, independently of marks.
        trial_with_seed = [(seed, trial(config, "unknown_regime", seed)) for seed in range(10)]
        seed, d = next((seed, datum) for seed, datum in trial_with_seed if datum["num_events"] == 0)
        self.assertEqual(d, trial(config, "unknown_regime", seed))
        masses = np.exp([-sum(config["case_parameters"][key]["mu"]) for key in ("subcritical", "alternative")])
        self.assertAlmostEqual(d["correct_mode_prob_exact"], masses[d["true_mode"]] / masses.sum(), places=14)
        self.assertEqual(d["correct_mode_prob_mark_only"], .5)
        self.assertTrue(0 <= d["correct_mode_prob_pf"] <= 1.00000000001)


if __name__ == "__main__":
    unittest.main()
