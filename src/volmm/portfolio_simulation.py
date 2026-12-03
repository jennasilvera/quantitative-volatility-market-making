"""Multi-option execution, portfolio-level hedging and publication-timed expiry."""

from dataclasses import asdict, dataclass
from math import ceil, floor, isclose, isfinite

import numpy as np

from .expiry import PortfolioLedger, Posting, TICKS_PER_POINT
from .portfolio_paths import PortfolioPath, RISK_WEIGHTS, reference_contracts
from .quote_policies import MarkoutEstimator, POLICIES, reservation_prices
from .simulation import ExecutionModel, Order, REGIMES, fill_probability


@dataclass(frozen=True, slots=True)
class PortfolioRules:
    half_spread_points: float
    inventory_skew_points: float
    position_limit: int
    gross_limit: int
    quote_size: int
    max_quote_age_steps: int
    hedge_frequency: int
    hedge_threshold_usd_per_point: float
    option_fee_cents: int
    hedge_fee_cents: int
    settlement_fee_cents: int
    risk_aversion_per_usd: float
    markout_decay: float
    markout_prior_count: float
    markout_cap_points: float

    def __post_init__(self) -> None:
        integers = (self.position_limit, self.gross_limit, self.quote_size, self.max_quote_age_steps,
                    self.hedge_frequency, self.option_fee_cents, self.hedge_fee_cents,
                    self.settlement_fee_cents)
        positive = (self.half_spread_points, self.hedge_threshold_usd_per_point, self.risk_aversion_per_usd,
                    self.markout_prior_count, self.markout_cap_points)
        if (any(type(value) is not int or value < 0 for value in integers)
                or not 1 <= self.quote_size <= self.position_limit <= self.gross_limit <= 200
                or self.hedge_frequency < 1 or self.max_quote_age_steps < 1
                or not all(isfinite(v) and v > 0 for v in positive)
                or not isfinite(self.inventory_skew_points) or self.inventory_skew_points < 0
                or not 0 <= self.markout_decay < 1):
            raise ValueError("invalid portfolio quoting, risk or fee parameters")


@dataclass(slots=True)
class PortfolioResult:
    net_pnl: float = 0.0
    gross_pnl: float = 0.0
    max_drawdown: float = 0.0
    mean_abs_inventory: float = 0.0
    peak_abs_inventory: int = 0
    peak_reserved_inventory: int = 0
    quote_submissions: int = 0
    active_quote_sides: int = 0
    fill_events: int = 0
    option_volume: int = 0
    hedge_turnover: int = 0
    settlement_contracts: int = 0
    settlement_cash_usd: float = 0.0
    expiry_revaluation: float = 0.0
    markout_dollars: float = 0.0
    spread_capture: float = 0.0
    spot_carry: float = 0.0
    gamma_carry: float = 0.0
    vol_carry: float = 0.0
    theta_carry: float = 0.0
    residual_carry: float = 0.0
    hedge_carry: float = 0.0
    hedge_slippage: float = 0.0
    liquidation_slippage: float = 0.0
    fees: float = 0.0


def _reserved(position: int, bids: Order | None, asks: Order | None) -> int:
    return max(abs(position + (bids.remaining if bids else 0)),
               abs(position - (asks.remaining if asks else 0)))


def _validate_path(path: PortfolioPath, steps: int, count: int) -> None:
    option_series = path.marks, path.deltas, path.gammas, path.vegas, path.thetas
    for values in option_series:
        if values.shape != (steps + 1, count) or not np.isfinite(values).all():
            raise ValueError("invalid option price or risk path")
    for draw in path.fill_draws, path.size_draws:
        if draw.shape != (steps, count, 2) or not np.all((draw >= 0) & (draw <= 1)):
            raise ValueError("invalid order draws")
    if (steps < 20 or path.spot.shape != (steps + 1,) or path.vol.shape != (steps + 1,)
            or not np.all(np.isfinite(path.spot) & (path.spot > 0))
            or not np.all(np.isfinite(path.vol) & (path.vol > 0))
            or not np.all(path.marks >= 0)
            or path.flow_sign.shape != (steps,) or not np.isin(path.flow_sign, (-1, 0, 1)).all()
            or path.full_changes.shape != (steps + 1, len(RISK_WEIGHTS), count + 1)
            or path.greek_covariance.shape != (steps + 1, count + 1, count + 1)
            or not np.isfinite(path.full_changes).all() or not np.isfinite(path.greek_covariance).all()):
        raise ValueError("invalid synthetic portfolio path")


def simulate_portfolio(
    path: PortfolioPath, rules: PortfolioRules, execution: ExecutionModel,
    regime: str, policy: str, hedge: str = "periodic", *, trace: list[dict] | None = None,
) -> PortfolioResult:
    if regime not in REGIMES or policy not in POLICIES or hedge not in {"none", "periodic", "threshold"}:
        raise ValueError("unknown regime, policy or hedge strategy")
    steps = len(path.spot) - 1
    contracts = reference_contracts(steps)
    options, hedge_contract = contracts[:-1], contracts[-1]
    count = len(options)
    _validate_path(path, steps, count)
    fixes = {fix.expiry_step: fix for fix in path.fixes}
    expected_expiries = {option.expiry_step for option in options if option.expiry_step <= steps}
    if (len(path.fixes) != len(fixes) or fixes.keys() != expected_expiries
            or any(fix.visible_step > steps for fix in path.fixes)):
        raise ValueError("exactly one timely synthetic fix per session expiry is required")
    by_visibility = {fix.visible_step: fix for fix in path.fixes}
    settled: dict[str, float] = {}
    book = PortfolioLedger(contracts)
    result = PortfolioResult()
    live: dict[tuple[int, int], Order] = {}
    multipliers = np.asarray([contract.multiplier for contract in options])
    markouts = MarkoutEstimator.create(count, rules.markout_decay, rules.markout_prior_count,
                                     rules.markout_cap_points)
    last_fills: list[tuple[int, int, int, float]] = []
    order_sequence = 0
    peak_equity = 0.0
    cumulative_inventory = 0
    dt = 1 / (252 * steps)
    previous_marks = tuple(float(mark) for mark in path.marks[0])
    hedge_limit = rules.gross_limit * 20

    def emit(step: int, event: str, **details: object) -> None:
        if trace is not None:
            trace.append({"step": step, "event": event, **details})

    def record(posting: Posting, *, price_ticks: int | None = None) -> None:
        if trace is not None:
            data = asdict(posting)
            del data["step"]
            emit(posting.step, "posting", **data, price_ticks=price_ticks)

    def trade(step: int, idx: int, quantity: int, ticks: int, kind: str, mid: float) -> float:
        contract = contracts[idx]
        fee, limit = (rules.hedge_fee_cents, hedge_limit) if idx == count else (
            rules.option_fee_cents, rules.position_limit
        )
        posting = book.trade(f"p{len(book.postings) + 1}", step, contract.symbol, quantity, ticks,
                             abs(quantity) * fee, limit, kind=kind)
        record(posting, price_ticks=ticks)
        return quantity * (contract.multiplier * mid - posting.unit_cents / 100)

    for step in range(steps + 1):
        spot = float(path.spot[step])
        marks = [float(mark) for mark in path.marks[step]]
        fixing = by_visibility.get(step)
        if fixing is not None:
            emit(step, "fixing_published", expiry_step=fixing.expiry_step, visible_step=fixing.visible_step,
                 index_hundredths=fixing.index_hundredths, source=fixing.source)
            for option in options:
                if option.expiry_step == fixing.expiry_step:
                    settled[option.symbol] = option.intrinsic_hundredths(fixing.index_hundredths) / 100
        for i, option in enumerate(options):
            if option.symbol in settled:
                marks[i] = settled[option.symbol]
            elif step >= option.expiry_step:
                marks[i] = previous_marks[i]
        emit(step, "market", spot=spot, marks=dict(zip((c.symbol for c in options), marks, strict=True)))

        if step:
            move = spot - float(path.spot[step - 1])
            vol_move = float(path.vol[step] - path.vol[step - 1])
            result.hedge_carry += book.positions[hedge_contract.symbol] * hedge_contract.multiplier * move
            for i, side, size, fill_mark in last_fills:
                result.markout_dollars += side * size * options[i].multiplier * (marks[i] - fill_mark)
            if policy in ("markout", "cara_markout"):
                markouts.update(last_fills, np.asarray(marks))
            last_fills.clear()
            for i, option in enumerate(options):
                units = book.positions[option.symbol] * option.multiplier
                if not units:
                    continue
                carry = units * (marks[i] - previous_marks[i])
                if fixing is not None and option.expiry_step == fixing.expiry_step:
                    result.expiry_revaluation += carry
                else:
                    directional = units * float(path.deltas[step - 1, i]) * move
                    convexity = .5 * units * float(path.gammas[step - 1, i]) * move**2
                    volatility = units * float(path.vegas[step - 1, i]) * vol_move
                    time = units * float(path.thetas[step - 1, i]) * dt
                    result.spot_carry += directional
                    result.gamma_carry += convexity
                    result.vol_carry += volatility
                    result.theta_carry += time
                    result.residual_carry += carry - directional - convexity - volatility - time
        previous_marks = tuple(marks)

        for key, order in list(live.items()):
            idx, _ = key
            if step == steps or step >= options[idx].trade_halt_step:
                emit(step, "order_expired", order_id=order.identifier, symbol=options[idx].symbol)
                del live[key]
            elif order.cancel_at == step:
                emit(step, "cancel_effective", order_id=order.identifier, symbol=options[idx].symbol)
                del live[key]

        if fixing is not None:
            for option in options:
                if option.expiry_step != fixing.expiry_step:
                    continue
                posting = book.settle(f"p{len(book.postings) + 1}", step, option.symbol, fixing,
                                      rules.settlement_fee_cents)
                record(posting)
                result.settlement_contracts += abs(posting.quantity)
                result.settlement_cash_usd += posting.cash_change_cents / 100

        stressed = regime == "liquidity_shock" and step >= steps // 2
        hedge_cost = .075 if stressed else .025
        if step == steps:
            for idx, (contract, mid) in enumerate(zip(contracts, (*marks, spot), strict=True)):
                size = book.positions[contract.symbol]
                if size:
                    half_cost = hedge_cost if idx == count else .45 if stressed else .20
                    ticks = (max(0, floor(TICKS_PER_POINT * (mid - half_cost))) if size > 0
                             else ceil(TICKS_PER_POINT * (mid + half_cost)))
                    result.liquidation_slippage -= trade(step, idx, -size, ticks, "liquidation", mid)
                    if idx == count:
                        result.hedge_turnover += abs(size)
            result.net_pnl = book.cash_cents / 100
            result.max_drawdown = max(result.max_drawdown, peak_equity - result.net_pnl)
            emit(step, "snapshot", cash_cents=book.cash_cents, equity_usd=result.net_pnl,
                 realized_gross_cents=book.realized_gross_cents, unrealized_gross_usd=0.0,
                 fee_cents=book.fees_cents, gross_inventory=0, reserved_inventory=0)
            break

        for (idx, side), order in list(live.items()):
            if order.activate_at != step:
                continue
            opposite = live.get((idx, -side))
            symbol = options[idx].symbol
            if opposite and opposite.active and side * (order.ticks - opposite.ticks) >= 0:
                emit(step, "order_rejected", order_id=order.identifier, symbol=symbol, reason="self_cross")
                del live[idx, side]
            else:
                order.active = True
                emit(step, "order_acknowledged", order_id=order.identifier, symbol=symbol)
        for (idx, side), order in list(live.items()):
            if not order.active:
                continue
            result.active_quote_sides += 1
            slot = 0 if side == 1 else 1
            mid = marks[idx]
            distance = side * (mid - order.ticks / TICKS_PER_POINT)
            flow = 1.0
            if regime != "baseline":
                option_sign = 1 if options[idx].right.value == "call" else -1
                flow = 1.55 if side * option_sign * path.flow_sign[step] < 0 else 0.45
            probability = fill_probability(distance, execution, flow, 0.30 if stressed else 1.0)
            if path.fill_draws[step, idx, slot] >= probability:
                continue
            size = min(order.remaining, 1 if path.size_draws[step, idx, slot] < .75 else 2)
            order.remaining -= size
            result.fill_events += 1
            result.option_volume += size
            last_fills.append((idx, side, size, mid))
            emit(step, "partial_fill" if order.remaining else "complete_fill", order_id=order.identifier,
                 symbol=options[idx].symbol, quantity=side * size, ticks=order.ticks,
                 cancel_pending=order.cancel_at is not None)
            result.spread_capture += trade(step, idx, side * size, order.ticks, "trade", mid)
            if not order.remaining:
                del live[idx, side]

        positions = [book.positions[contract.symbol] for contract in contracts]
        gross = sum(map(abs, positions[:count]))
        if gross > rules.gross_limit:
            raise ArithmeticError("filled portfolio inventory exceeds gross limit")
        result.peak_abs_inventory = max(result.peak_abs_inventory, gross)
        cumulative_inventory += gross
        if hedge != "none" and step:
            option_delta = sum(positions[i] * options[i].multiplier * float(path.deltas[step, i])
                               for i in range(count))
            should_hedge = (step % rules.hedge_frequency == 0 if hedge == "periodic" else
                            abs(option_delta + hedge_contract.multiplier * positions[-1])
                            >= rules.hedge_threshold_usd_per_point)
            if should_hedge:
                change = int(round(-option_delta / hedge_contract.multiplier)) - positions[-1]
                if change:
                    ticks = (ceil(TICKS_PER_POINT * (spot + hedge_cost)) if change > 0
                             else max(0, floor(TICKS_PER_POINT * (spot - hedge_cost))))
                    result.hedge_slippage -= trade(step, count, change, ticks, "hedge", spot)
                    result.hedge_turnover += abs(change)
                    positions[-1] += change

        bid, ask = reservation_prices(
            policy, np.asarray(marks), np.asarray(positions), multipliers, path.full_changes[step],
            path.greek_covariance[step], markouts.adverse_width() if policy in ("markout", "cara_markout") else None,
            risk_aversion=rules.risk_aversion_per_usd, inventory_skew=rules.inventory_skew_points,
            half_spread=rules.half_spread_points,
        )
        reserved = [_reserved(positions[i], live.get((i, 1)), live.get((i, -1))) for i in range(count)]
        total_reserved = sum(reserved)
        for i, option in enumerate(options):
            if step + execution.ack_delay_steps >= min(option.trade_halt_step, steps):
                continue
            for side, ticks in ((1, floor(TICKS_PER_POINT * bid[i])), (-1, ceil(TICKS_PER_POINT * ask[i]))):
                order = live.get((i, side))
                if order is not None:
                    stale = step - order.activate_at >= rules.max_quote_age_steps
                    if order.active and order.cancel_at is None and (stale or order.ticks != ticks):
                        order.cancel_at = step + execution.cancel_delay_steps
                        emit(step, "cancel_requested", order_id=order.identifier, symbol=option.symbol,
                             effective_step=order.cancel_at, reason="stale" if stale else "reprice")
                    continue
                available = min(rules.position_limit, rules.gross_limit - total_reserved + reserved[i])
                size = min(rules.quote_size, available - side * positions[i])
                if size <= 0 or ticks <= 0:
                    continue
                order_sequence += 1
                order = Order(order_sequence, side, size, ticks, step + execution.ack_delay_steps)
                live[i, side] = order
                total_reserved -= reserved[i]
                reserved[i] = _reserved(positions[i], live.get((i, 1)), live.get((i, -1)))
                total_reserved += reserved[i]
                result.quote_submissions += 1
                emit(step, "order_submitted", order_id=order.identifier, symbol=option.symbol, side=side,
                     ticks=ticks, quantity=size, activation_step=order.activate_at)
        if total_reserved > rules.gross_limit:
            raise ArithmeticError("pending and active orders exceed gross inventory reservation")
        result.peak_reserved_inventory = max(result.peak_reserved_inventory, total_reserved)
        equity = book.cash_cents / 100 + sum(
            size * mid * contract.multiplier
            for size, mid, contract in zip(positions, (*marks, spot), contracts, strict=True)
        )
        emit(step, "snapshot", cash_cents=book.cash_cents, equity_usd=equity,
             realized_gross_cents=book.realized_gross_cents,
             unrealized_gross_usd=equity - (book.realized_gross_cents - book.fees_cents) / 100,
             fee_cents=book.fees_cents, gross_inventory=gross, reserved_inventory=total_reserved)
        peak_equity = max(peak_equity, equity)
        result.max_drawdown = max(result.max_drawdown, peak_equity - equity)

    result.mean_abs_inventory = cumulative_inventory / steps
    result.fees = book.fees_cents / 100
    result.gross_pnl = book.realized_gross_cents / 100
    attribution = (result.spread_capture + result.spot_carry + result.gamma_carry + result.vol_carry
                   + result.theta_carry + result.residual_carry + result.hedge_carry
                   + result.expiry_revaluation - result.hedge_slippage - result.liquidation_slippage - result.fees)
    book.audit_totals()
    if (any(book.positions.values()) or book.realized_gross_cents - book.fees_cents != book.cash_cents
            or not isclose(attribution, result.net_pnl, rel_tol=0, abs_tol=2e-8)):
        raise ArithmeticError("closed portfolio cash and attribution do not reconcile")
    return result
