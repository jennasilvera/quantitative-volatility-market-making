import unittest
from dataclasses import replace
from math import exp

import numpy as np

from volmm.heston import HestonParameters, heston_price
from volmm.portfolio import Holding, exposure, mark, scenario_pnl
from volmm.pricing import (
    EuropeanOption, Market, Right, bsm, crr, forward_price, greeks, implied_vol, monte_carlo,
    quadrature,
)


class PricingTests(unittest.TestCase):
    def test_documented_bsm_reference(self):
        self.assertAlmostEqual(bsm(EuropeanOption(100, 1, Right.CALL), Market(100, .05, 0), .2),
                               10.450583572185565, places=12)

    def test_parity_and_bounds_across_seeded_extremes(self):
        rng = np.random.default_rng(123)
        for _ in range(250):
            strike, t, rate, dividend, vol = rng.uniform(
                [3, 1e-4, -.10, 0, .03], [500, 3, .25, .20, 2])
            forward = 100 * exp((rate - dividend) * t)
            discount = exp(-rate * t)
            call = forward_price(EuropeanOption(strike, t, Right.CALL), forward, discount, vol)
            put = forward_price(EuropeanOption(strike, t, Right.PUT), forward, discount, vol)
            self.assertAlmostEqual(call - put, discount * (forward - strike), places=11)
            self.assertLessEqual(call, discount * forward + 1e-11)
            self.assertLessEqual(put, discount * strike + 1e-11)
            self.assertGreaterEqual(min(call, put), 0)

    def test_expiry_and_zero_volatility(self):
        market = Market(100, .09, .02)
        self.assertEqual(bsm(EuropeanOption(105, 0, Right.PUT), market, .3), 5)
        option = EuropeanOption(105, 1, Right.CALL)
        self.assertAlmostEqual(bsm(option, market, 0), market.discount(1) * (market.forward(1) - 105))
        with self.assertRaises(ValueError):
            forward_price(EuropeanOption(105, 0, Right.PUT), 100, .99, .20)

    def test_inverse_roundtrip_at_regular_and_tail_contracts(self):
        for right in Right:
            for strike in (70, 95, 100, 110, 180):
                option = EuropeanOption(strike, .5, right)
                premium = forward_price(option, 100, .99, .32)
                self.assertAlmostEqual(implied_vol(option, 100, .99, premium), .32, places=9)

    def test_inverse_price_boundaries_and_invalid_input(self):
        option = EuropeanOption(110, .5, Right.CALL)
        self.assertEqual(implied_vol(option, 100, 1, 0), 0)
        for val in (100, 100.001, -.001, float("inf")):
            with self.subTest(value=val), self.assertRaises(ValueError):
                implied_vol(option, 100, 1, val)
        with self.assertRaises(ValueError):
            implied_vol(replace(option, years=0), 100, 1, 0)

    def test_very_short_atm_and_deep_tail(self):
        option = EuropeanOption(100, 1e-16, Right.CALL)
        self.assertAlmostEqual(forward_price(option, 100, 1, .2), 7.978845608e-8, places=16)
        option = EuropeanOption(200, 1e-3, Right.CALL)
        self.assertEqual(forward_price(option, 100, 1, .1), 0)

    def test_independent_payoff_integral_and_tree_convergence(self):
        option = EuropeanOption(85, .6, Right.PUT)
        mkt = Market(100, -.02, .04)
        benchmark = bsm(option, mkt, .35)
        self.assertAlmostEqual(quadrature(option, mkt, .35), benchmark, places=10)
        for steps in (512, 1024, 2048):
            self.assertLess(abs(crr(option, mkt, .35, steps) - benchmark), .03)
        with self.assertRaises(ValueError):
            crr(EuropeanOption(100, 1, Right.CALL), Market(100, .9, 0), .02, 1)

    def test_mc_antithetic_confidence_and_reproducibility(self):
        call = EuropeanOption(110, 1, Right.CALL)
        market = Market(100, .02, .01)
        a = monte_carlo(call, market, .35, 32000, 991)
        self.assertEqual(a, monte_carlo(call, market, .35, 32000, 991))
        self.assertEqual(a.independent_pairs, 32000)
        self.assertLess(a.lower_95, bsm(call, market, .35))
        self.assertLess(bsm(call, market, .35), a.upper_95)

    def test_all_greeks_by_centered_differences(self):
        t_step, s_step, v_step = 1e-5, .01, 1e-4
        market = Market(98, .04, .02)
        vol = .31
        for right in Right:
            option = EuropeanOption(105, .65, right)
            analytical = greeks(option, market, vol)
            up, down = replace(market, spot=market.spot + s_step), replace(market, spot=market.spot - s_step)
            center = bsm(option, market, vol)
            finite = {
                "delta": (bsm(option, up, vol) - bsm(option, down, vol)) / (2 * s_step),
                "gamma": (bsm(option, up, vol) + bsm(option, down, vol) - 2 * center) / s_step**2,
                "vega": (bsm(option, market, vol + v_step) - bsm(option, market, vol - v_step)) / (2 * v_step),
                "theta": (bsm(replace(option, years=option.years - t_step), market, vol)
                          - bsm(replace(option, years=option.years + t_step), market, vol)) / (2 * t_step),
                "rho": (bsm(option, replace(market, rate=market.rate + t_step), vol)
                        - bsm(option, replace(market, rate=market.rate - t_step), vol)) / (2 * t_step),
                "vanna": (greeks(option, up, vol).vega - greeks(option, down, vol).vega) / (2 * s_step),
                "volga": (greeks(option, market, vol + v_step).vega
                          - greeks(option, market, vol - v_step).vega) / (2 * v_step),
            }
            for name, expected in finite.items():
                with self.subTest(right=right, greek=name):
                    self.assertAlmostEqual(getattr(analytical, name), expected, delta=2e-5)

    def test_heston_cached_quantlib_reference(self):
        # QuantLib test-suite/hestonmodel.cpp, testAnalyticVsCached, Actual/Actual ISDA.
        t = 5 / 366 + 86 / 365
        mkt = Market(1.0, .0225, .02)
        parameters = HestonParameters(.1, 3.16, .09, .4, -.2)
        a = heston_price(EuropeanOption(1.05, t, Right.CALL), mkt, parameters)
        self.assertAlmostEqual(a, .0404774515, delta=1e-8)

    def test_heston_parity_and_deterministic_variance_limit(self):
        market = Market(100, .02, .01)
        option = EuropeanOption(103, .8, Right.CALL)
        p = HestonParameters(.04, 2, .04, 0, -.5)
        self.assertAlmostEqual(heston_price(option, market, p), bsm(option, market, .2))
        p = replace(p, vol_of_variance=.4)
        call = heston_price(option, market, p)
        put = heston_price(replace(option, right=Right.PUT), market, p)
        self.assertAlmostEqual(call - put, market.discount(.8) * (market.forward(.8) - 103))
        self.assertGreater(abs(call - bsm(option, market, .2)), 0.01)

    def test_position_multipliers_and_scenario_revaluation(self):
        call = EuropeanOption(100, .5, Right.CALL)
        put = EuropeanOption(95, .7, Right.PUT)
        market = Market(100, 0, 0)
        positions = [Holding(call, 2, 100, .20), Holding(put, -3, 25, .23)]
        shock = .001
        approximate = exposure(positions, market).delta * shock
        self.assertAlmostEqual(scenario_pnl(positions, market, spot_move=shock), approximate, places=5)
        expected = (200 * bsm(call, replace(market, spot=110), .22)
                    - 75 * bsm(put, replace(market, spot=110), .25) - mark(positions, market))
        self.assertAlmostEqual(scenario_pnl(positions, market, spot_move=10, vol_move=.02), expected)
