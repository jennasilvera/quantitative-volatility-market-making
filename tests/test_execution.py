import unittest
from dataclasses import replace

import numpy as np

from volmm.ledger import Instrument, Ledger, Trade
from volmm.simulation import ExecutionModel, Policy, generate_paths, simulate


class LedgerTests(unittest.TestCase):
    def test_cash_positions_round_trip_and_failure_is_atomic(self):
        book = Ledger()
        buy = Trade("a", 0, Instrument.OPTION, 2, 20, 130, "maker")
        book.apply(buy, position_limit=2)
        self.assertEqual(book.cash_cents, -20130)
        self.assertEqual(book.positions[Instrument.OPTION], 2)
        for invalid in (buy, replace(buy, trade_id="b", step=1)):
            with self.assertRaises(ValueError):
                book.apply(invalid, position_limit=2)
        self.assertEqual(book.cash_cents, -20130)
        book.apply(Trade("b", 4, Instrument.OPTION, -2, 24, 130, "liquidation"), position_limit=2)
        self.assertEqual(book.cash_cents, 3740)
        self.assertEqual(book.positions[Instrument.OPTION], 0)
        book.verify()

    def test_detect_unexplained_cash_and_out_of_order_trade(self):
        book = Ledger()
        original = Trade("a", 2, Instrument.HEDGE, 2, 1900, 50, "hedge")
        book.apply(original, position_limit=5)
        with self.assertRaisesRegex(ValueError, "time order"):
            book.apply(replace(original, step=1, trade_id="b"), position_limit=5)
        book.cash_cents += 1
        with self.assertRaises(ArithmeticError):
            book.verify()


class ExecutionTests(unittest.TestCase):
    policy = Policy(.12, .25, 5, 6, 65, 25)
    execution = ExecutionModel(2, 2, .55)

    def test_order_causality_and_accounting_from_trace(self):
        path = generate_paths(21, 1, 90, "liquidity_shock")[0]
        trace = []
        result = simulate(path, self.policy, self.execution, "liquidity_shock", trace=trace)
        submitted, active, cancellation = {}, {}, {}
        cash = 0
        fills = 0
        self.assertGreater(result.fill_events, 0)
        for event in trace:
            kind, step = event["event"], event["step"]
            if kind == "order_submitted":
                submitted[event["order_id"]] = event
            if kind == "cancel_requested":
                cancellation[event["order_id"]] = event["effective_step"]
            if kind == "cancel_effective":
                self.assertEqual(cancellation[event["order_id"]], step)
                active.pop(event["order_id"])
            if kind == "order_acknowledged":
                order = submitted[event["order_id"]]
                self.assertGreaterEqual(step - order["step"], self.execution.ack_delay_steps)
                active[event["order_id"]] = order["quantity"]
            if kind in ("partial_fill", "complete_fill"):
                identifier = event["order_id"]
                active[identifier] -= abs(event["quantity"])
                self.assertGreaterEqual(active[identifier], 0)
                if kind == "complete_fill":
                    self.assertEqual(active.pop(identifier), 0)
                if identifier in cancellation:
                    self.assertLess(step, cancellation[identifier])
                fills += 1
            if kind == "portfolio_update":
                multiplier = 100 if event["instrument"] == Instrument.OPTION else 5
                cash -= event["quantity"] * event["ticks"] * multiplier * 5 + event["fee_cents"]
                self.assertEqual(cash, event["cash_cents"])
                self.assertLessEqual(abs(event["option_position"]), self.policy.inventory_limit)
        self.assertEqual(fills, result.fill_events)
        self.assertEqual(result.net_pnl, cash / 100)

    def test_no_future_market_input_changes_earlier_events(self):
        path = generate_paths(23, 1, 60, "adverse_flow")[0]
        original_trace, altered_trace = [], []
        original = simulate(path, self.policy, self.execution, "adverse_flow", trace=original_trace)
        new_spot, new_option = np.copy(path.spot), np.copy(path.option_mark)
        new_spot[25:] *= 1.02
        new_option[25:] *= 1.5
        altered = simulate(replace(path, spot=new_spot, option_mark=new_option),
                           self.policy, self.execution, "adverse_flow", trace=altered_trace)
        self.assertNotEqual(original.net_pnl, altered.net_pnl)
        self.assertEqual([e for e in original_trace if e["step"] < 25],
                         [e for e in altered_trace if e["step"] < 25])

    def test_no_fill_without_exogenous_volume(self):
        path = generate_paths(22, 1, 45, "baseline")[0]
        result = simulate(replace(path, fill_draws=np.ones_like(path.fill_draws)),
                          self.policy, self.execution, "baseline")
        self.assertGreater(result.quote_submissions, 0)
        self.assertEqual(result.fill_events, 0)
        self.assertEqual(result.net_pnl, 0)
        self.assertEqual(result.hedge_turnover, 0)

    def test_cancel_pending_can_still_fill(self):
        path = generate_paths(555, 1, 90, "baseline")[0]
        trace = []
        simulate(path, self.policy, ExecutionModel(1, 3, 1.0), "baseline", trace=trace)
        self.assertTrue(any(event.get("cancel_pending") for event in trace))

    def test_determinism_and_invalid_path_input(self):
        path = generate_paths(777, 1, 45, "baseline")[0]
        a = simulate(path, self.policy, self.execution, "baseline")
        b = simulate(generate_paths(777, 1, 45, "baseline")[0], self.policy, self.execution, "baseline")
        self.assertEqual(a, b)
        with self.assertRaises(ValueError):
            simulate(replace(path, fill_draws=np.zeros((3,))), self.policy, self.execution, "baseline")
