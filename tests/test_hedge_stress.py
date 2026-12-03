"""Validate jump marks, causal hedge timing and exact cash attribution."""

from math import exp
from unittest import TestCase

import numpy as np
from scipy.stats import poisson

from volmm.hedge_stress import HedgeStressConfig, experiment, model_marks, path_markets, portfolio_hedge
from volmm.jump_marks import jump_price_delta
from volmm.pricing import EuropeanOption, Market, Right, bsm, greeks


class HedgeStressTests(TestCase):
    def setUp(self):
        self.config = HedgeStressConfig(77, 4, 32, 8, 12., 100)

    def test_zero_intensity_matches_black_scholes(self):
        option = EuropeanOption(strike=102., years=.05, right=Right.PUT)
        market = Market(100., 0., 0.)
        price, delta = jump_price_delta(100., .27, .05, 102., Right.PUT, 0, -.09, .12)
        self.assertAlmostEqual(price, bsm(option, market, .27), places=12)
        self.assertAlmostEqual(delta, greeks(option, market, .27).delta, places=12)

    def test_jump_price_against_conditional_mixture_and_finite_difference(self):
        expiry, intensity, mu, sigma_j, spot, sigma = .10, 2.4, -.09, .12, 100., .27
        option = EuropeanOption(strike=102., years=expiry, right=Right.CALL)
        multiplier = exp(mu + .5 * sigma_j**2)
        expected = 0.
        for n in range(24):
            changed_spot = spot * exp(-intensity * expiry * (multiplier - 1)) * multiplier**n
            changed_vol = (sigma**2 + n * sigma_j**2 / expiry)**.5
            expected += poisson.pmf(n, intensity * expiry) * bsm(option, Market(changed_spot, 0., 0.), changed_vol)
        def model(s):
            return jump_price_delta(s, sigma, expiry, 102., Right.CALL, intensity, mu, sigma_j)
        price, delta = model(spot)
        self.assertAlmostEqual(price, expected, places=11)
        self.assertAlmostEqual(delta, (model(spot + 1e-3)[0] - model(spot - 1e-3)[0]) / .002, places=8)
        put, _ = jump_price_delta(spot, sigma, expiry, 102., Right.PUT, intensity, mu, sigma_j)
        self.assertAlmostEqual(price - put, spot - 102., places=11)

    def test_liquidity_shock_does_not_alter_prices_or_pre_event_hedges(self):
        spots, vols, spread = path_markets(self.config, "jump")
        other_spots, other_vols, worse_spread = path_markets(self.config, "joint_stress")
        np.testing.assert_array_equal(spots, other_spots)
        np.testing.assert_array_equal(vols, other_vols)
        marks, delta = model_marks(spots, vols, "jump")
        ordinary = portfolio_hedge(self.config, spots[0], marks[0], delta["jump_aware"][0], spread, "cost_band", trace=True)
        stress = portfolio_hedge(self.config, spots[0], marks[0], delta["jump_aware"][0], worse_spread, "cost_band", trace=True)
        event = self.config.steps // 2
        self.assertEqual(ordinary["snapshots"][:event], stress["snapshots"][:event])
        self.assertEqual(ordinary["midpoint_prehedge_mark_change_usd"], stress["midpoint_prehedge_mark_change_usd"])
        self.assertGreater(stress["snapshots"][event]["band_usd_per_point"], ordinary["snapshots"][event]["band_usd_per_point"])

    def test_independent_cash_and_terminal_inventory(self):
        spots, vols, spread = path_markets(self.config, "joint_stress")
        marks, delta = model_marks(spots, vols, "joint_stress")
        result = portfolio_hedge(self.config, spots[0], marks[0], delta["jump_aware"][0], spread, "every_step", trace=True)
        positions = {}
        cash = 0
        for row in result["ledger"]:
            cash -= row["quantity"] * row["unit_cents"] + row["fee_cents"]
            positions[row["symbol"]] = positions.get(row["symbol"], 0) + row["quantity"]
            self.assertEqual(row["cash_cents"], cash)
        self.assertEqual(cash / 100, result["net_pnl_usd"])
        self.assertTrue(all(quantity == 0 for quantity in positions.values()))
        self.assertAlmostEqual(result["option_mark_carry_usd"] + result["linear_hedge_carry_usd"]
                               - result["option_crossing_usd"] - result["linear_crossing_usd"]
                               - result["option_fees_usd"] - result["linear_fees_usd"], cash / 100)

    def test_constant_control_equates_both_delta_models(self):
        result = experiment(self.config)
        self.assertEqual(result["classification"], "D")
        self.assertEqual(result["cells"]["constant"]["diffusion/every_step"], result["cells"]["constant"]["jump_aware/every_step"])
        self.assertEqual(result["cells"]["jump"]["jump_aware/fixed_band"], result["cells"]["jump"]["jump_aware/cost_band"])
