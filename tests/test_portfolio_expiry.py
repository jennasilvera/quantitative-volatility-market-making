import json
import unittest
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

from volmm.expiry import Contract, PortfolioLedger, SettlementFix
from volmm.portfolio_paths import RISK_WEIGHTS, generate_portfolio_paths, reference_contracts
from volmm.portfolio_simulation import PortfolioRules, simulate_portfolio
from volmm.portfolio_study import empirical_tail
from volmm.pricing import Right
from volmm.quote_policies import MarkoutEstimator, certainty_equivalent, reservation_prices
from volmm.simulation import ExecutionModel


class SettlementTests(unittest.TestCase):
    def setUp(self):
        self.call = Contract("call", 100, Right.CALL, 10000, 10, 12)
        self.put = Contract("put", 100, Right.PUT, 10500, 10, 12)
        self.hedge = Contract("hedge", 5)
        self.ledger = PortfolioLedger((self.call, self.put, self.hedge))

    def test_intrinsic_settlement_trade_halt_and_visible_publication(self):
        book = self.ledger
        book.trade("a", 2, "call", 2, 30, 130, 5)
        book.trade("b", 2, "put", -1, 44, 65, 5)
        before = (book.cash_cents, book.positions.copy(), list(book.postings))
        fix = SettlementFix(12, 14, 10137, "synthetic")
        with self.assertRaisesRegex(ValueError, "halted"):
            book.trade("c", 10, "call", -1, 20, 65, 5)
        with self.assertRaisesRegex(ValueError, "not yet visible"):
            book.settle("c", 13, "call", fix, 0)
        with self.assertRaisesRegex(ValueError, "does not match"):
            book.settle("c", 14, "call", replace(fix, expiry_step=11), 0)
        self.assertEqual(before, (book.cash_cents, book.positions, book.postings))
        call = book.settle("c", 14, "call", fix, 25)
        put = book.settle("d", 14, "put", fix, 25)
        self.assertEqual(call.cash_change_cents, 27350)
        self.assertEqual(put.cash_change_cents, -36325)
        self.assertEqual(book.realized_gross_cents, -16900)
        self.assertEqual(book.cash_cents, -17170)
        self.assertEqual(book.positions, dict.fromkeys(("call", "put", "hedge"), 0))
        with self.assertRaisesRegex(ValueError, "already settled"):
            book.settle("e", 14, "put", fix, 0)
        book.audit_totals()

    def test_at_the_money_or_worthless_option_closes_without_cash(self):
        book = self.ledger
        book.trade("a", 3, "call", 2, 10, 0, 5)
        fix = SettlementFix(12, 13, 10000, "synthetic")
        event = book.settle("b", 13, "call", fix, 0)
        self.assertEqual((event.quantity, event.cash_change_cents), (-2, 0))
        self.assertEqual(book.realized_gross_cents, -10000)
        book.audit_totals()

    def test_fifo_partial_close_flip_and_marked_equity(self):
        book = self.ledger
        book.trade("a", 0, "hedge", 3, 1000, 3, 20)
        book.trade("b", 1, "hedge", 2, 1020, 2, 20)
        sale = book.trade("c", 2, "hedge", -4, 1050, 4, 20)
        self.assertEqual(sale.realized_change_cents, 4500)
        flip = book.trade("d", 3, "hedge", -2, 1000, 2, 20)
        self.assertEqual(flip.realized_change_cents, -500)
        self.assertEqual(book.positions["hedge"], -1)
        self.assertAlmostEqual(book.equity_usd({"call": 0.0, "put": 0.0, "hedge": 49.0}), 44.89)
        book.audit_totals()
        with self.assertRaises(ValueError):
            book.trade("d", 4, "hedge", 1, 1000, 0, 20)
        with self.assertRaises(ValueError):
            book.trade("e", 2, "hedge", 1, 1000, 0, 20)
        self.assertEqual(book.positions["hedge"], -1)
        book.cash_cents += 1
        with self.assertRaises(ArithmeticError):
            book.audit_totals()


class PolicyTests(unittest.TestCase):
    def test_cara_translation_equivariance_and_buy_sell_skew(self):
        scenario = np.linspace(-150, 150, len(RISK_WEIGHTS))
        self.assertAlmostEqual(certainty_equivalent(scenario + 34, .004),
                               certainty_equivalent(scenario, .004) + 34)
        assert len(scenario) % 2
        full = np.column_stack((scenario, scenario))
        args = dict(marks=np.array([2.]), multipliers=np.array([100]), full_changes=full,
                    greek_covariance=np.eye(2), adverse_width=None, half_spread=.1,
                    risk_aversion=.004, inventory_skew=.1)
        flat = reservation_prices("cara", positions=np.array([0, 0]), **args)
        long = reservation_prices("cara", positions=np.array([2, 0]), **args)
        offset = reservation_prices("cara", positions=np.array([2, -2]), **args)
        self.assertLess(long[0][0], flat[0][0])
        self.assertLess(long[1][0], flat[1][0])
        self.assertLess(flat[0][0], flat[1][0])
        np.testing.assert_allclose(flat, offset)

    def test_markouts_are_side_specific_and_shrunk(self):
        stats = MarkoutEstimator.create(2, .9, 4., .4)
        stats.update([(0, 1, 2, 2.0), (0, -1, 1, 2.0)], np.array([1.5, 0.7]))
        np.testing.assert_allclose(stats.adverse_width(), [[1 / 6, 0], [0, 0]])
        stats.update([], np.array([0.4, 1.2]))
        self.assertLess(stats.adverse_width()[0, 0], 1 / 6)

    def test_fractional_expected_shortfall(self):
        pnl = -np.arange(1, 26)
        var, es = empirical_tail(pnl)
        self.assertEqual(var, 24.)
        self.assertAlmostEqual(es, (25. + .25 * 24.) / 1.25)


class PortfolioExecutionTests(unittest.TestCase):
    def setUp(self):
        config_path = Path(__file__).resolve().parents[1] / "configs" / "portfolio.json"
        values = json.loads(config_path.read_text())
        self.rules = PortfolioRules(**{f.name: values[f.name] for f in fields(PortfolioRules)})
        self.path = generate_portfolio_paths(42, 1, 48, "adverse_flow", risk_steps=9, vol_shock=.003)[0]
        self.execution = ExecutionModel(2, 3, .55)

    def test_saturated_fills_stay_within_reserved_limits_and_halt(self):
        path = replace(self.path, fill_draws=np.zeros_like(self.path.fill_draws))
        trace = []
        result = simulate_portfolio(path, self.rules, self.execution, "adverse_flow", "symmetric", trace=trace)
        stock = {c.symbol: c for c in reference_contracts(48)}
        settle = [event for event in trace if event["event"] == "posting" and event["kind"] == "settlement"]
        self.assertEqual(len(settle), 2)
        for event in trace:
            if event["event"] == "posting" and event["kind"] == "trade":
                self.assertLess(event["step"], stock[event["symbol"]].trade_halt_step)
            if event["event"] == "snapshot":
                self.assertLessEqual(event["gross_inventory"], event["reserved_inventory"])
                self.assertLessEqual(event["reserved_inventory"], self.rules.gross_limit)
        self.assertGreater(result.option_volume, 0)
        self.assertLessEqual(result.peak_abs_inventory, self.rules.gross_limit)
        self.assertEqual(result.peak_reserved_inventory, self.rules.gross_limit)
        self.assertAlmostEqual(result.net_pnl, result.gross_pnl - result.fees)

    def test_fix_information_is_invisible_until_publication(self):
        a, b = [], []
        fix = self.path.fixes[0]
        altered = replace(self.path, fixes=(replace(fix, index_hundredths=fix.index_hundredths + 100),))
        simulate_portfolio(self.path, self.rules, self.execution, "adverse_flow", "cara_markout", trace=a)
        simulate_portfolio(altered, self.rules, self.execution, "adverse_flow", "cara_markout", trace=b)
        self.assertEqual([r for r in a if r["step"] < fix.visible_step],
                         [r for r in b if r["step"] < fix.visible_step])
        self.assertNotEqual(a, b)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            simulate_portfolio(replace(self.path, fixes=()), self.rules, self.execution, "adverse_flow", "cara")

    def test_future_market_prefix_and_true_exposure_at_expiry(self):
        a, b = [], []
        new_marks = self.path.marks.copy()
        new_marks[25:] += 0.5
        changed = replace(self.path, marks=new_marks)
        simulate_portfolio(self.path, self.rules, self.execution, "adverse_flow", "cara_markout", trace=a)
        simulate_portfolio(changed, self.rules, self.execution, "adverse_flow", "cara_markout", trace=b)
        self.assertEqual([r for r in a if r["step"] < 25], [r for r in b if r["step"] < 25])
        front_expiry = self.path.fixes[0].expiry_step
        np.testing.assert_array_equal(self.path.deltas[front_expiry:, :2], 0)
        np.testing.assert_array_equal(self.path.full_changes[front_expiry:, :, :2], 0)
        self.assertTrue(np.any(self.path.full_changes[front_expiry:, :, 2] != 0))
