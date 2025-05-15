from typing import Dict, Any, List, Optional
import numpy as np

class RewardFunction:
    """
    Reward function for trading RL environment.
    
    Calculates composite rewards based on various trading performance metrics.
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
        **kwargs
    ):
        """
        Initialize reward function with configurable weights.
        
        Args:
            pnl_weight: Weight for profit and loss component
            spread_capture_weight: Weight for spread capture component
            inventory_risk_weight: Weight for inventory risk penalty
            drawdown_weight: Weight for drawdown penalty
            action_cost: Small penalty for taking actions (trading cost)
            max_inventory_penalty: Maximum penalty for excessive inventory
            normalize_rewards: Whether to normalize rewards
            max_drawdown_penalty: Maximum penalty for drawdowns
            drawdown_lookback: Number of steps to look back for drawdown calculation
            latency_weight: Weight for latency penalty
            impact_weight: Weight for market impact penalty
        """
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
        
        # Store historical data for tracking drawdowns, etc.
        self.reset()
    
    def reset(self):
        """Reset internal state between episodes."""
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
        market_volatility: float = 0.0,
        ms_since_order: Optional[float] = None,
        depth_consumed: Optional[float] = None,
        depth_total: Optional[float] = None,
        **kwargs
    ) -> float:
        """
        Calculate composite reward based on action and market state.
        
        Args:
            action: The action taken (buy/sell/hold/quote)
            position: Current position size
            pnl_realized: Realized PnL in this step
            pnl_unrealized: Unrealized PnL in this step
            spread: Current bid-ask spread
            executed_price: Price at which order was executed (if any)
            mid_price: Current mid price
            order_type: Type of order (market/limit)
            market_volatility: Current market volatility
            ms_since_order: Time since the order was placed (in milliseconds)
            depth_consumed: Depth consumed by the order
            depth_total: Total depth available
            
        Returns:
            float: Composite reward value
        """
        # Store current state
        self.position_history.append(position)
        total_pnl = pnl_realized + pnl_unrealized
        self.pnl_history.append(total_pnl)
        
        # Calculate individual reward components
        reward_components = {}
        
        # 1. PnL component
        pnl_reward = self._calculate_pnl_reward(pnl_realized, pnl_unrealized)
        reward_components["pnl"] = pnl_reward
        
        # 2. Spread capture (for limit orders)
        spread_reward = 0.0
        if order_type == "limit" and executed_price is not None and mid_price is not None:
            spread_reward = self._calculate_spread_capture(executed_price, mid_price, spread)
        reward_components["spread_capture"] = spread_reward
        
        # 3. Inventory risk penalty
        inventory_penalty = self._calculate_inventory_penalty(position)
        reward_components["inventory_risk"] = -inventory_penalty  # Negative as it's a penalty
        
        # 4. Drawdown penalty
        drawdown_penalty = self._calculate_drawdown_penalty()
        reward_components["drawdown"] = -drawdown_penalty  # Negative as it's a penalty
        
        # 5. Action cost (small penalty for any non-hold action)
        action_cost = 0.0
        if action != 2:  # Assuming 2 is "hold"
            action_cost = self.action_cost
        reward_components["action_cost"] = -action_cost  # Negative as it's a cost
        
        # 6. Latency penalty
        latency_penalty = 0.0
        if ms_since_order is not None:
            latency_penalty = self.latency_weight * ms_since_order
        reward_components["latency"] = -latency_penalty  # Negative as it's a penalty
        
        # 7. Market impact penalty
        impact_penalty = 0.0
        if depth_consumed is not None and depth_total is not None:
            impact_pct = depth_consumed / max(1.0, depth_total)
            impact_penalty = self.impact_weight * impact_pct
        reward_components["impact"] = -impact_penalty  # Negative as it's a penalty
        
        # Combine all components with their weights
        total_reward = (
            self.pnl_weight * pnl_reward +
            self.spread_capture_weight * spread_reward -
            self.inventory_risk_weight * inventory_penalty -
            self.drawdown_weight * drawdown_penalty -
            action_cost -
            latency_penalty -
            impact_penalty
        )
        
        # Store components for diagnostics
        self.reward_components = reward_components
        
        # Normalize if needed
        if self.normalize_rewards:
            total_reward = self._normalize_reward(total_reward)

        # Clip reward
        if (self.clip_min is not None) or (self.clip_max is not None):
            low_clip = self.clip_min if self.clip_min is not None else total_reward
            high_clip = self.clip_max if self.clip_max is not None else total_reward
            total_reward = np.clip(total_reward, low_clip, high_clip)
            
        return total_reward
    
    def _calculate_pnl_reward(self, pnl_realized: float, pnl_unrealized: float) -> float:
        """Calculate reward component based on profit and loss."""
        # Simple implementation - can be enhanced
        return pnl_realized + 0.5 * pnl_unrealized  # Weight unrealized PnL less
    
    def _calculate_spread_capture(self, executed_price: float, mid_price: float, spread: float) -> float:
        """
        Calculate reward for capturing spread via limit orders.
        
        Rewards are higher when:
        1. The execution price is better than the mid price (bought below or sold above)
        2. The captured spread is a larger percentage of the total spread
        
        Args:
            executed_price: The price at which the order was executed
            mid_price: The current mid price of the bid-ask spread
            spread: The current bid-ask spread
            
        Returns:
            float: Reward for spread capture
        """
        # Calculate distance from mid price
        distance_from_mid = abs(executed_price - mid_price)
        
        # Calculate what fraction of the half-spread was captured
        # A perfect execution would capture the full half-spread
        half_spread = spread / 2
        
        if half_spread == 0:  # Avoid division by zero
            return 0.0
            
        # Calculate what percentage of the half spread was captured
        spread_capture_pct = distance_from_mid / half_spread
        
        # Limit to a maximum of 100% capture
        spread_capture_pct = min(1.0, spread_capture_pct)
        
        # Calculate reward based on percentage captured and absolute spread size
        # This rewards capturing wider spreads more
        spread_reward = spread_capture_pct * spread
        
        return spread_reward
    
    def _calculate_inventory_penalty(self, position: float) -> float:
        """Calculate penalty for holding large inventory positions."""
        # Simple quadratic penalty based on position size
        # This encourages the agent to keep a balanced book
        return min(self.max_inventory_penalty, (position ** 2) * 0.05)
    
    def _calculate_drawdown_penalty(self) -> float:
        """
        Calculate penalty for experiencing drawdowns.
        
        A drawdown is defined as a decline from the peak PnL in the recent history.
        Larger drawdowns receive higher penalties to discourage risky strategies.
        
        Returns:
            float: Drawdown penalty value
        """
        # Need at least 2 data points to calculate drawdown
        if len(self.pnl_history) < 2:
            return 0.0
            
        # Use only recent history based on lookback window
        lookback = min(self.drawdown_lookback, len(self.pnl_history))
        recent_pnl = self.pnl_history[-lookback:]
        
        # Calculate peak PnL in the lookback window
        peak_pnl = max(recent_pnl)
        
        # Current PnL
        current_pnl = recent_pnl[-1]
        
        # Calculate drawdown as a percentage of peak value
        if peak_pnl <= 0:  # If peak is not positive, no drawdown
            return 0.0
            
        drawdown = max(0, (peak_pnl - current_pnl) / abs(peak_pnl))
        
        # Apply a quadratic penalty that increases more rapidly for larger drawdowns
        # Cap at the maximum drawdown penalty
        penalty = min(self.max_drawdown_penalty, drawdown ** 2 * self.max_drawdown_penalty)
        
        return penalty
    
    def _normalize_reward(self, reward: float) -> float:
        """Normalize reward to a reasonable scale."""
        # Simple clipping for now, can be enhanced with more sophisticated normalization
        return np.clip(reward, -5.0, 5.0)
    
    def get_reward_components(self) -> Dict[str, float]:
        """Return the individual reward components for debugging."""
        return self.reward_components
