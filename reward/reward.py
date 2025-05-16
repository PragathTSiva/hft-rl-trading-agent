from typing import Dict, Optional
import numpy as np

class RewardFunction:
    """
    Reward function for trading RL environment.

    Balances:
      - Realized PnL only (unrealized_weight=0)
      - Spread capture (limit orders)
      - Inventory discipline (quadratic penalty)
      - Drawdown control
      - Latency & market impact
      - Action cost
      - Holding cost (linear in |position|)
      - Flattening bonus (reward for reducing |position|)
      - Terminal inventory penalty (heavy cost for ending non-flat)

    By only rewarding closed-trade profits, giving a per-step bonus for
    moving toward zero inventory, and penalizing any terminal position,
    the agent learns to execute round-trips and flatten out, rather than
    hoard a position through spikes or drift.
    """

    def __init__(
        self,
        pnl_weight: float = 2.0,                # weight on realized PnL
        unrealized_weight: float = 0.0,         # no reward for unrealized
        spread_capture_weight: float = 0.2,
        inventory_risk_weight: float = 1.5,     # quadratic penalty multiplier
        drawdown_weight: float = 0.05,
        action_cost: float = 0.01,
        holding_cost_weight: float = 0.02,
        flatten_weight: float = 0.1,            # reward per share moved toward zero
        terminal_inventory_cost: float = 5.0,   # per-share cost at done if not flat
        normalize_rewards: bool = True,
        clip_min: float = -3.0,
        clip_max: float = 3.0,
        max_drawdown_penalty: float = 0.5,
        drawdown_lookback: int = 50,
        latency_weight: float = 0.1,
        impact_weight: float = 0.05,
        **kwargs
    ):
        # PnL weights
        print("test")
        self.pnl_weight = pnl_weight
        self.unrealized_weight = unrealized_weight

        # Other reward components
        self.spread_capture_weight = spread_capture_weight
        self.inventory_risk_weight = inventory_risk_weight
        self.drawdown_weight = drawdown_weight
        self.action_cost = action_cost
        self.holding_cost_weight = holding_cost_weight

        # New flattening bonus
        self.flatten_weight = flatten_weight
        # Terminal penalty
        self.terminal_inventory_cost = terminal_inventory_cost

        # Normalization / clipping
        self.normalize_rewards = normalize_rewards
        self.clip_min = clip_min
        self.clip_max = clip_max

        # Drawdown parameters
        self.max_drawdown_penalty = max_drawdown_penalty
        self.drawdown_lookback = drawdown_lookback

        # Latency / impact
        self.latency_weight = latency_weight
        self.impact_weight = impact_weight

        self.reset()

    def reset(self):
        """Clears reward history at the start of each episode."""
        self.position_history = []
        self.pnl_history = []
        self.reward_components: Dict[str, float] = {}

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
        done: bool = False,
        **kwargs
    ) -> float:
        """
        Compute one-step composite reward.

        Args:
          action           – int action index
          position         – current net position
          pnl_realized     – profit/loss realized this step
          pnl_unrealized   – unrealized PnL (ignored here)
          spread           – current bid-ask spread
          executed_price   – price at which a limit order filled
          mid_price        – current mid-price
          order_type       – "market" or "limit"
          ms_since_order   – latency metric
          depth_consumed   – market impact metric numerator
          depth_total      – market impact metric denominator
          done             – whether this step ends the episode

        Returns:
          clipped float reward
        """
        # track histories
        self.position_history.append(position)
        total_pnl = pnl_realized + pnl_unrealized
        self.pnl_history.append(total_pnl)

        rc: Dict[str, float] = {}

        # 1) Realized PnL reward only
        pnl_reward = pnl_realized + self.unrealized_weight * pnl_unrealized
        rc["pnl"] = pnl_reward

        # 2) Spread capture (only for limit fills)
        spread_reward = 0.0
        if order_type == "limit" and executed_price is not None and mid_price is not None:
            half_s = spread / 2
            if half_s > 0:
                spread_reward = min(1.0,
                    abs(executed_price - mid_price) / half_s
                ) * spread
        rc["spread_capture"] = spread_reward

        # 3) Inventory penalty (quadratic, no cap)
        inv_pen = (position ** 2) * 0.01
        rc["inventory_risk"] = -inv_pen

        # 4) Drawdown penalty
        if len(self.pnl_history) >= 2:
            recent = self.pnl_history[-min(len(self.pnl_history), self.drawdown_lookback):]
            peak = max(recent)
            if peak > 0:
                dd = max(0.0, (peak - recent[-1]) / peak)
                dd_pen = min(self.max_drawdown_penalty,
                             dd * dd * self.max_drawdown_penalty)
            else:
                dd_pen = 0.0
        else:
            dd_pen = 0.0
        rc["drawdown"] = -dd_pen

        # 5) Latency penalty
        lat_pen = self.latency_weight * ms_since_order if ms_since_order else 0.0
        rc["latency"] = -lat_pen

        # 6) Market impact penalty
        imp_pen = 0.0
        if depth_consumed and depth_total:
            imp_pen = self.impact_weight * (depth_consumed / max(1.0, depth_total))
        rc["impact"] = -imp_pen

        # 7) Action cost
        act_pen = self.action_cost if action != 0 else 0.0
        rc["action_cost"] = -act_pen

        # 8) Holding cost (linear in |position|)
        hold_pen = self.holding_cost_weight * abs(position)
        rc["holding_cost"] = -hold_pen

        # 9) Flattening bonus (reward for reducing |position|)
        if len(self.position_history) > 1:
            prev_pos = self.position_history[-2]
            flatten_bonus = self.flatten_weight * max(0.0, abs(prev_pos) - abs(position))
        else:
            flatten_bonus = 0.0
        rc["flatten"] = flatten_bonus

        # assemble base reward
        reward = (
            self.pnl_weight * pnl_reward
          + self.spread_capture_weight * spread_reward
          - self.inventory_risk_weight * inv_pen
          - self.drawdown_weight * dd_pen
          - lat_pen
          - imp_pen
          - act_pen
          - hold_pen
          + flatten_bonus
        )

        # 10) Terminal inventory penalty
        if done:
            term_pen = abs(position) * self.terminal_inventory_cost
            rc["terminal_inv_penalty"] = -term_pen
            reward -= term_pen

        # clip if desired
        if self.normalize_rewards:
            reward = np.clip(reward, self.clip_min, self.clip_max)

        self.reward_components = rc
        return reward

    def get_reward_components(self) -> Dict[str, float]:
        """Return per-component breakdown for logging/diagnostics."""
        return self.reward_components