"""Mathematical implementations of the four independent microstructure fidelity models.

Each model corresponds to a toggleable component in the event-driven simulator:
  - A (Adverse Selection): Glosten-Milgrom / Kyle toxic order-flow correlation
  - F (Fill Probability): Cont-Kukanov-Stoikov queue-position & asymmetric fill prob
  - L (Latency Injection): Log-normal execution delay + stale-quote drift slippage
  - M (Market Impact): Almgren-Chriss / Barra square-root temporary + permanent impact
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import SIM_CFG, SimulatorConfig


@dataclass(frozen=True)
class FidelityFlags:
    """Boolean configuration of the 4 independent simulation fidelity toggles."""

    adverse_selection: bool = False  # A
    fill_probability: bool = False  # F
    latency_injection: bool = False  # L
    market_impact: bool = False  # M

    @property
    def label(self) -> str:
        """Compact canonical string label, e.g. 'None', 'L', 'F+L', 'A+F+L+M'."""
        parts = []
        if self.adverse_selection:
            parts.append("A")
        if self.fill_probability:
            parts.append("F")
        if self.latency_injection:
            parts.append("L")
        if self.market_impact:
            parts.append("M")
        return "+".join(parts) if parts else "None"

    @property
    def bitmask(self) -> int:
        """Integer bitmask in [0, 15] encoding (A, F, L, M)."""
        return (
            (int(self.adverse_selection) << 3)
            | (int(self.fill_probability) << 2)
            | (int(self.latency_injection) << 1)
            | int(self.market_impact)
        )

    @property
    def n_enabled(self) -> int:
        """Number of active fidelity modules (0 to 4)."""
        return (
            int(self.adverse_selection)
            + int(self.fill_probability)
            + int(self.latency_injection)
            + int(self.market_impact)
        )


def compute_latency_delay(
    n: int,
    rng: np.random.Generator,
    cfg: SimulatorConfig = SIM_CFG,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample deterministic log-normal tick/bar latency delays.

    Returns
    -------
    bar_delay : np.ndarray of int64
        Discrete bar execution lag in {0, 1, ..., latency_max_bars}.
    frac_delay : np.ndarray of float64
        Continuous normalized latency magnitude for intra-bar stale-quote drift.
    """
    raw_tau = rng.lognormal(mean=cfg.latency_lognorm_mu, sigma=cfg.latency_lognorm_sigma, size=n)
    # Map continuous latency into discrete bar lag (majority 1 bar, heavy tail 2 bars)
    bar_delay = np.where(raw_tau > 2.2, min(2, cfg.latency_max_bars), np.where(raw_tau > 0.75, 1, 0))
    frac_delay = np.clip(raw_tau, 0.05, 3.0)
    return bar_delay.astype(np.int64), frac_delay.astype(np.float64)


def compute_latency_slippage_frac(
    frac_delay: float,
    spread_frac: float,
    sigma: float,
    is_limit: bool,
) -> float:
    """Compute stale-quote / arrival slippage fraction induced by latency L."""
    if is_limit:
        # Stale resting passive quotes get sniped during fast intra-bar moves
        return float(0.40 * spread_frac * min(frac_delay, 2.0) + 0.22 * sigma * np.sqrt(min(frac_delay, 2.0)))
    return float(0.15 * spread_frac * min(frac_delay, 2.0) + 0.07 * sigma * np.sqrt(min(frac_delay, 2.0)))


def compute_fill_probability(
    dq: float,
    is_limit: bool,
    order_shares: float,
    top_depth: float,
    bar_volume: float,
    next_ret: float,
    cfg: SimulatorConfig = SIM_CFG,
) -> tuple[float, float]:
    """Compute fill probability and book-walk cost fraction under toggle F.

    For passive limit orders: captures queue-position competition and classic
    adverse fill asymmetry (low fill probability when price moves favorably away
    from the quote; high fill probability when informed sellers/buyers sweep
    through the quote).

    For market orders: models L1 spread crossing and walking deeper book levels
    when order size exceeds top-of-book depth.

    Returns
    -------
    fill_prob : float
        Probability in [0, 1] of execution on this bar.
    book_walk_cost_frac : float
        Extra execution cost fraction (relative to mid) beyond base spread.
    """
    abs_dq = abs(dq)
    if abs_dq < 1e-10:
        return 0.0, 0.0

    q_ratio = order_shares / max(top_depth, 1.0)
    v_ratio = order_shares / max(bar_volume, 1.0)

    if is_limit:
        # Favorable if price moves in the direction of the intended trade
        favorable = (dq * next_ret) > 0.0
        vol_factor = min(1.0, 1.0 / (1.0 + 4.0 * v_ratio))
        if favorable:
            p_fill = cfg.favorable_fill_prob_base * np.exp(-cfg.queue_position_alpha * q_ratio) * vol_factor
        else:
            p_fill = cfg.adverse_fill_prob_base * np.exp(-0.12 * q_ratio)
        return float(np.clip(p_fill, 0.04, 0.98)), 0.0

    # Market order: always fills (or near-100%), but walks book beyond top depth
    excess_depth_ratio = max(0.0, q_ratio - 1.0)
    book_walk_frac = 0.00025 * np.sqrt(excess_depth_ratio)
    return 1.0, float(book_walk_frac)


def compute_adverse_selection_cost_frac(
    dq: float,
    is_limit: bool,
    informed_flow: float,
    toxicity_mult: float,
    spread_frac: float,
    sigma: float,
    cfg: SimulatorConfig = SIM_CFG,
) -> float:
    """Compute Glosten-Milgrom / Kyle adverse selection cost fraction under toggle A.

    Passive limit orders are disproportionately picked off when informed flow
    moves against the resting side (`-sign(dq) * informed_flow > 0`).
    Aggressive orders trading into toxic regimes pay widened effective spread
    plus adverse momentum drift.
    """
    if abs(dq) < 1e-10:
        return 0.0
    sign_dq = 1.0 if dq > 0.0 else -1.0

    if is_limit:
        # Passive fill against opposing informed flow suffers severe pick-off loss
        toxic_against = max(0.0, -sign_dq * informed_flow)
        base_toxic = (cfg.passive_toxic_penalty_bps / 10_000.0) * toxicity_mult
        pickoff = cfg.adverse_selection_kappa * toxic_against * (0.58 * sigma + 0.55 * spread_frac)
        return float(base_toxic + pickoff)

    # Aggressive market order: toxic liquidity withdrawal & widened spread
    toxic_intensity = abs(informed_flow)
    effective_half_spread = 0.28 * spread_frac * toxicity_mult
    adverse_drift = 0.07 * cfg.adverse_selection_kappa * toxic_intensity * sigma
    return float(effective_half_spread + adverse_drift)


def compute_market_impact_frac(
    dq: float,
    order_dollar_notional: float,
    bar_dollar_volume: float,
    sigma: float,
    cfg: SimulatorConfig = SIM_CFG,
) -> tuple[float, float]:
    """Compute Almgren-Chriss square-root temporary and permanent market impact.

    Parameters
    ----------
    dq : float
        Signed change in portfolio weight.
    order_dollar_notional : float
        Dollar trade size |dq| * reference_aum.
    bar_dollar_volume : float
        Market dollar volume in the bar.
    sigma : float
        Local per-bar return volatility.

    Returns
    -------
    temp_impact_frac : float
        Non-negative temporary price impact cost fraction paid on this trade.
    perm_impact_signed : float
        Signed permanent price displacement induced by the trade.
    """
    if abs(dq) < 1e-10:
        return 0.0, 0.0
    sign_dq = 1.0 if dq > 0.0 else -1.0
    participation = np.clip(
        (order_dollar_notional * cfg.participation_scale) / max(bar_dollar_volume, 1.0),
        0.0,
        2.0,
    )
    sqrt_pi = float(np.sqrt(participation))
    temp_impact = cfg.temp_impact_eta * sigma * sqrt_pi
    perm_impact_mag = cfg.perm_impact_gamma * sigma * sqrt_pi
    return float(temp_impact), float(sign_dq * perm_impact_mag)
