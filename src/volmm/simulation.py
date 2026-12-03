"""Controlled single-option execution with explicit order states and timestamps."""

from dataclasses import asdict, dataclass, fields
from math import ceil, exp, floor, isclose, isfinite, sqrt

import numpy as np
from scipy.special import ndtr

from .ledger import Instrument, Ledger, Trade

REGIMES = ("baseline", "adverse_flow", "liquidity_shock")


@dataclass(frozen=True, slots=True)
class ExecutionModel:
    ack_delay_steps: int
    cancel_delay_steps: int
    fill_scale: float

    def __post_init__(self) -> None:
        if any(type(step) is not int or step < 1 for step in (
            self.ack_delay_steps, self.cancel_delay_steps
        )) or not 0 < self.fill_scale <= 1:
            raise ValueError("execution delays must be positive integers and fill scale in (0, 1]")


def fill_probability(distance: float, execution: ExecutionModel, flow: float, access: float) -> float:
    """Synthetic fill probability conditional on distance, liquidity and flow."""
    return min(0.85, 0.34 * execution.fill_scale * access * flow * exp(-2.8 * max(distance, -0.25)))


@dataclass(frozen=True, slots=True)
class Policy:
    skew: float
    half_spread: float
    inventory_limit: int
    hedge_frequency: int
    option_fee: int
    hedge_fee: int

    def __post_init__(self) -> None:
        if not all(isfinite(value) for value in (self.skew, self.half_spread)) or (
            self.skew < 0 or self.half_spread <= 0
        ):
            raise ValueError("invalid policy skew or spread")
        limits = self.inventory_limit, self.hedge_frequency, self.option_fee, self.hedge_fee
        if any(type(value) is not int or value < 0 for value in limits) or not 1 <= self.inventory_limit <= 50:
            raise ValueError("invalid inventory limit, hedge frequency or fee")


@dataclass(slots=True)
class Order:
    identifier: int
    side: int
    remaining: int
    ticks: int
    activate_at: int
    active: bool = False
    cancel_at: int | None = None


@dataclass(frozen=True, slots=True)
class Path:
    spot: np.ndarray
    vol: np.ndarray
    option_mark: np.ndarray
    delta: np.ndarray
    gamma: np.ndarray
    vega: np.ndarray
    theta: np.ndarray
    fill_draws: np.ndarray
    size_draws: np.ndarray
    flow_sign: np.ndarray


def generate_paths(seed: int, count: int, steps: int, regime: str) -> list[Path]:
    if regime not in REGIMES or type(count) is not int or count < 1 or type(steps) is not int or steps < 20:
        raise ValueError("path generator requires a supported regime, positive count and >=20 intervals")
    rng = np.random.default_rng(seed)
    increments, vol_shocks = rng.normal(size=(2, count, steps))
    fills, sizes = rng.uniform(size=(2, count, steps, 2))
    flow_sign = np.sign(increments + 0.25 * vol_shocks)
    dt = 1 / (252 * steps)
    spot = np.full((count, steps + 1), 100.0)
    vol = np.full((count, steps + 1), 0.22)
    for step in range(steps):
        current = vol[:, step]
        log_return = current * sqrt(dt) * increments[:, step] - 0.5 * current**2 * dt
        vol[:, step + 1] = np.clip(current + (0.22 - current) * 0.035
                                   + 0.003 * vol_shocks[:, step], 0.06, 0.80)
        if regime == "liquidity_shock" and step == steps // 2:
            log_return = log_return - 0.025
            vol[:, step + 1] = np.clip(vol[:, step + 1] + 0.12, 0.06, 0.80)
        spot[:, step + 1] = spot[:, step] * np.exp(log_return)
    maturity = 30 / 365 - np.arange(steps + 1) * dt
    root_time = np.sqrt(maturity)
    width = vol * root_time
    d1 = np.log(spot / 100) / width + width / 2
    d2 = d1 - width
    delta = ndtr(d1)
    density = np.exp(-d1**2 / 2) / sqrt(2 * np.pi)
    marks = spot * delta - 100 * ndtr(d2)
    gamma = density / (spot * width)
    vega = spot * density * root_time
    theta = -spot * density * vol / (2 * root_time)
    return [
        Path(spot[i], vol[i], marks[i], delta[i], gamma[i], vega[i], theta[i],
             fills[i], sizes[i], flow_sign[i])
        for i in range(count)
    ]


@dataclass(slots=True)
class PathResult:
    net_pnl: float = 0.0
    gross_pnl: float = 0.0
    mean_abs_inventory: float = 0.0
    peak_abs_inventory: int = 0
    max_drawdown: float = 0.0
    quote_submissions: int = 0
    active_quote_sides: int = 0
    fill_events: int = 0
    option_volume: int = 0
    hedge_turnover: int = 0
    markout_dollars: float = 0.0
    option_spread: float = 0.0
    spot_carry: float = 0.0
    gamma_carry: float = 0.0
    vol_carry: float = 0.0
    theta_carry: float = 0.0
    residual_carry: float = 0.0
    hedge_carry: float = 0.0
    hedge_slippage: float = 0.0
    liquidation_slippage: float = 0.0
    fees: float = 0.0


def simulate(
    path: Path, policy: Policy, execution: ExecutionModel, regime: str,
    *, trace: list[dict] | None = None,
) -> PathResult:
    if regime not in REGIMES:
        raise ValueError("unknown simulation regime")
    steps = len(path.spot) - 1
    series = (path.spot, path.option_mark, path.vol, path.delta, path.gamma, path.vega, path.theta)
    if any(values.shape != (steps + 1,) or not np.all(np.isfinite(values)) for values in series):
        raise ValueError("inconsistent or nonfinite market series")
    draws = (path.fill_draws, path.size_draws)
    if any(values.shape != (steps, 2) or not np.all((values >= 0) & (values <= 1))
           for values in draws):
        raise ValueError("invalid execution draws")
    if path.flow_sign.shape != (steps,) or not np.all(np.isin(path.flow_sign, (-1, 0, 1))):
        raise ValueError("invalid order-flow signal")
    if steps <= 0 or np.any(path.spot <= 0) or np.any(path.option_mark < 0):
        raise ValueError("invalid path levels or length")
    ledger = Ledger()
    result = PathResult()
    orders: dict[int, Order] = {}
    order_sequence = 0
    equity_peak = 0.0
    hedge_limit = policy.inventory_limit * 20
    inventory_sum = 0.0
    dt = 1 / (252 * steps)
    signed_fill_quantity = 0

    def emit(step: int, kind: str, **details: object) -> None:
        if trace is not None:
            trace.append({"step": step, "event": kind, **details})

    def trade(step: int, instrument: Instrument, quantity: int, ticks: int, reason: str) -> float:
        fee = policy.option_fee if instrument is Instrument.OPTION else policy.hedge_fee
        execution_record = Trade(str(len(ledger.trades) + 1), step, instrument, quantity,
                                 ticks, fee * abs(quantity), reason)
        limit = policy.inventory_limit if instrument is Instrument.OPTION else hedge_limit
        ledger.apply(execution_record, position_limit=limit)
        result.fees += execution_record.fee_cents / 100
        spot = path.option_mark[step] if instrument is Instrument.OPTION else path.spot[step]
        emit(step, "portfolio_update", **{key: value for key, value in asdict(execution_record).items()
                                         if key != "step"}, cash_cents=ledger.cash_cents,
             option_position=ledger.positions[Instrument.OPTION],
             hedge_position=ledger.positions[Instrument.HEDGE])
        return float(quantity * instrument.multiplier * (spot - execution_record.premium_points))

    for step in range(steps + 1):
        spot, mark = path.spot[step], path.option_mark[step]
        stressed = regime == "liquidity_shock" and step >= steps // 2
        hedge_cost = 0.075 if stressed else 0.025
        emit(step, "market", spot=float(spot), option_mark=float(mark))
        if step:
            result.markout_dollars += (signed_fill_quantity * Instrument.OPTION.multiplier
                                       * (mark - path.option_mark[step - 1]))
            signed_fill_quantity = 0
            option_units = Instrument.OPTION.multiplier * ledger.positions[Instrument.OPTION]
            move = spot - path.spot[step - 1]
            delta_pnl = option_units * path.delta[step - 1] * move
            gamma_pnl = 0.5 * option_units * path.gamma[step - 1] * move**2
            vega_pnl = option_units * path.vega[step - 1] * (path.vol[step] - path.vol[step - 1])
            theta_pnl = option_units * path.theta[step - 1] * dt
            result.spot_carry += delta_pnl
            result.gamma_carry += gamma_pnl
            result.vol_carry += vega_pnl
            result.theta_carry += theta_pnl
            result.residual_carry += (option_units * (mark - path.option_mark[step - 1])
                                      - delta_pnl - gamma_pnl - vega_pnl - theta_pnl)
            result.hedge_carry += Instrument.HEDGE.multiplier * ledger.positions[Instrument.HEDGE] * move

        if step == steps:
            for order in orders.values():
                emit(step, "session_expiration", order_id=order.identifier)
            for instrument, reference, half_cost in (
                (Instrument.OPTION, mark, 0.50 if stressed else 0.25),
                (Instrument.HEDGE, spot, hedge_cost),
            ):
                position = ledger.positions[instrument]
                if position:
                    ticks = (max(0, floor(20 * (reference - half_cost))) if position > 0
                             else ceil(20 * (reference + half_cost)))
                    result.liquidation_slippage -= trade(step, instrument, -position, ticks, "liquidation")
                    if instrument is Instrument.HEDGE:
                        result.hedge_turnover += abs(position)
            result.net_pnl = ledger.cash_cents / 100
            result.max_drawdown = max(result.max_drawdown, equity_peak - result.net_pnl)
            break

        for side, order in list(orders.items()):
            if order.cancel_at == step:
                emit(step, "cancel_effective", order_id=order.identifier)
                del orders[side]
        for side, order in list(orders.items()):
            if order.activate_at != step:
                continue
            opposite = orders.get(-side)
            if opposite is not None and opposite.active and side * (order.ticks - opposite.ticks) >= 0:
                emit(step, "order_rejected", order_id=order.identifier, reason="self-cross")
                del orders[side]
            else:
                order.active = True
                emit(step, "order_acknowledged", order_id=order.identifier)
        for slot, side in enumerate((1, -1)):
            order = orders.get(side)
            if order is None or not order.active:
                continue
            result.active_quote_sides += 1
            distance = side * (mark - order.ticks / 20)
            flow = 1.0
            if regime != "baseline":
                flow = 1.55 if side * path.flow_sign[step] < 0 else 0.45
            access = 0.30 if stressed else 1.0
            probability = fill_probability(distance, execution, flow, access)
            if path.fill_draws[step, slot] >= probability:
                continue
            size = min(order.remaining, 1 if path.size_draws[step, slot] < 0.75 else 2)
            order.remaining -= size
            result.fill_events += 1
            result.option_volume += size
            signed_fill_quantity += side * size
            emit(step, "partial_fill" if order.remaining else "complete_fill",
                 order_id=order.identifier, quantity=side * size, ticks=order.ticks,
                 cancel_pending=order.cancel_at is not None)
            result.option_spread += trade(step, Instrument.OPTION, side * size, order.ticks, "maker")
            if not order.remaining:
                del orders[side]

        option_position = ledger.positions[Instrument.OPTION]
        if policy.hedge_frequency and step and step % policy.hedge_frequency == 0:
            target = round(-option_position * path.delta[step] * 20)
            change = target - ledger.positions[Instrument.HEDGE]
            if change:
                ticks = ceil(20 * (spot + hedge_cost)) if change > 0 else floor(20 * (spot - hedge_cost))
                emit(step, "hedge_execution", quantity=change, ticks=ticks)
                result.hedge_slippage -= trade(step, Instrument.HEDGE, change, ticks, "hedge")
                result.hedge_turnover += abs(change)

        center = mark - policy.skew * option_position
        targets = {
            1: floor(20 * (center - policy.half_spread)),
            -1: ceil(20 * (center + policy.half_spread)),
        }
        for side in (1, -1):
            order = orders.get(side)
            if order is not None:
                if order.active and order.cancel_at is None and order.ticks != targets[side]:
                    order.cancel_at = step + execution.cancel_delay_steps
                    emit(step, "cancel_requested", order_id=order.identifier,
                         effective_step=order.cancel_at)
                continue
            room = policy.inventory_limit - side * option_position
            if room > 0 and targets[side] > 0 and step + execution.ack_delay_steps < steps:
                order_sequence += 1
                orders[side] = Order(order_sequence, side, min(room, 2), targets[side],
                                     step + execution.ack_delay_steps)
                result.quote_submissions += 1
                emit(step, "order_submitted", order_id=order_sequence, side=side,
                     quantity=orders[side].remaining, ticks=targets[side],
                     activation_step=orders[side].activate_at)

        equity = ledger.equity(mark, spot)
        equity_peak = max(equity_peak, equity)
        result.max_drawdown = max(result.max_drawdown, equity_peak - equity)
        inventory_sum += abs(option_position)
        result.peak_abs_inventory = max(result.peak_abs_inventory, abs(option_position))

    result.mean_abs_inventory = inventory_sum / steps
    result.gross_pnl = result.net_pnl + result.fees
    attribution = (result.option_spread + result.spot_carry + result.gamma_carry + result.vol_carry
                   + result.theta_carry + result.residual_carry + result.hedge_carry
                   - result.hedge_slippage - result.liquidation_slippage - result.fees)
    ledger.verify()
    if any(ledger.positions.values()) or not isclose(attribution, result.net_pnl, abs_tol=2e-8):
        raise ArithmeticError("terminal holdings or P&L attribution fail reconciliation")
    for field in fields(PathResult):
        value = getattr(result, field.name)
        if isinstance(value, np.generic):
            setattr(result, field.name, value.item())
    return result
