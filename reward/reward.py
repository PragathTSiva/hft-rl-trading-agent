from typing import Dict, Optional
import numpy as np

class RewardFunction:
    """
    Reward function for trading RL environment.

    Calculates a composite reward that balances:
    - Profit and loss (PnL)
    - Spread capture (for limit orders)
    - Inventory discipline
    - Drawdown control
    - Latency and market impact
    - Action cost

    This comprehensive reward system encourages nuanced behavior beyond raw profitability.
    """

    def __init__(
        self,
        pnl_weight: float = 2.0,
        spread_capture_weight: float = 0.2,
        inventory_risk_weight: float = 0.1,
        drawdown_weight: float = 0.05,
        action_cost: float = 0.001,
        max_inventory_penalty: float = 0.5,
        normalize_rewards: bool = True,
        clip_min: float = -3.0,
        clip_max: float = 3.0,
        max_drawdown_penalty: float = 0.5,
        drawdown_lookback: int = 50,
        latency_weight: float = 0.1,
        impact_weight: float = 0.05,
        **kwargs
    ):
        self.pnl_weight = pnl_weight
        self.spread_capture_weight = spread_capture_weight
        self.inventory_risk_weight = inventory_risk_weight
        self.drawdown_weight = drawdown_weight
        self.action_cost = action_cost
        self.max_inventory_penalty = max_inventory_penalty
        self.normalize_rewards = normalize_rewards
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.max_drawdown_penalty = max_drawdown_penalty
        self.drawdown_lookback = drawdown_lookback
        self.latency_weight = latency_weight
        self.impact_weight = impact_weight

        self.reset()

    def reset(self):
        """Clears reward buffers at the beginning of each episode."""
        self.position_history = []
        self.pnl_history = []
        self.reward_components = {}

    def calculate_reward(
        self,
        action: int,
        position: float,
        pnl_realized: float,
        pnl_unrealized: float,
        spread: float,
        executed_price: Optional[float] = None,
        mid_price: Optional[float] = None,
        order_type: str = "market",
        ms_since_order: Optional[float] = None,
        depth_consumed: Optional[float] = None,
        depth_total: Optional[float] = None,
        **kwargs
    ) -> float:
        """
        Core reward calculation logic. Combines economic signals (PnL, spread capture)
        with risk, latency, and behavior penalties.
        """
        self.position_history.append(position)
        total_pnl = pnl_realized + pnl_unrealized
        self.pnl_history.append(total_pnl)

        reward_components = {}

        # 1. PnL reward
        pnl_reward = pnl_realized + 0.5 * pnl_unrealized
        reward_components["pnl"] = pnl_reward

        # 2. Spread capture (only for limit orders)
        spread_reward = 0.0
        if order_type == "limit" and executed_price is not None and mid_price is not None:
            half_spread = spread / 2
            if half_spread > 0:
                spread_reward = min(1.0, abs(executed_price - mid_price) / half_spread) * spread
        reward_components["spread_capture"] = spread_reward

        # 3. Inventory penalty (quadratic with cap)
        inventory_penalty = min(self.max_inventory_penalty, (position ** 2) * 0.01)
        reward_components["inventory_risk"] = -inventory_penalty

        # 4. Drawdown penalty (relative to recent max PnL)
        if len(self.pnl_history) >= 2:
            recent = self.pnl_history[-min(len(self.pnl_history), self.drawdown_lookback):]
            peak = max(recent)
            if peak > 0:
                drawdown = max(0.0, (peak - recent[-1]) / peak)
                drawdown_penalty = min(self.max_drawdown_penalty, drawdown ** 2 * self.max_drawdown_penalty)
            else:
                drawdown_penalty = 0.0
        else:
            drawdown_penalty = 0.0
        reward_components["drawdown"] = -drawdown_penalty

        # 5. Latency penalty
        latency_penalty = self.latency_weight * ms_since_order if ms_since_order else 0.0
        reward_components["latency"] = -latency_penalty

        # 6. Market impact penalty
        impact_penalty = 0.0
        if depth_consumed and depth_total:
            impact_penalty = self.impact_weight * (depth_consumed / max(1.0, depth_total))
        reward_components["impact"] = -impact_penalty

        # 7. Action cost (penalize non-hold actions)
        action_penalty = self.action_cost if action != 0 else 0.0
        reward_components["action_cost"] = -action_penalty

        # Final weighted reward
        reward = (
            self.pnl_weight * pnl_reward +
            self.spread_capture_weight * spread_reward -
            self.inventory_risk_weight * inventory_penalty -
            self.drawdown_weight * drawdown_penalty -
            latency_penalty -
            impact_penalty -
            action_penalty
        )

        if self.normalize_rewards:
            reward = np.clip(reward, self.clip_min, self.clip_max)

        self.reward_components = reward_components
        return reward

    def get_reward_components(self) -> Dict[str, float]:
        """Expose component breakdown for diagnostics/logging."""
        return self.reward_components
