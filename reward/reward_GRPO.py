from typing import Dict, Optional, List, Tuple, Any
import numpy as np
from collections import deque

class RewardGRPO:
    """
    Generalized Return-Potential-Opportunity (GRPO) Reward Function
    
    This reward function enhances the standard trading reward by considering not just
    immediate returns, but also potential future opportunities based on market state.
    
    Key Reward Components:
      - Realized and unrealized PnL (configurable weighting)
      - Enhanced spread capture for limit orders
      - Adaptive inventory discipline with dynamic risk management
      - Market opportunity recognition and exploitation
      - Sophisticated drawdown control mechanisms
      - Advanced latency and market impact modeling
      - Intelligent action cost framework
      - Dynamic holding cost with time decay
      - Strategic position management incentives
      - Configurable terminal state handling
    
    The GRPO approach allows for more nuanced agent behavior by balancing
    immediate profits against future potential returns and recognizing
    market opportunity structures.
    """

    def __init__(
        self,
        # PnL components
        pnl_weight: float = 2.0,                # weight on realized PnL
        unrealized_weight: float = 0.2,         # weight on unrealized PnL (0.0 = no unrealized reward)
        
        # Spread capture for limit orders
        spread_capture_weight: float = 0.3,     # reward for capturing spread via limit orders
        
        # Inventory management
        inventory_risk_weight: float = 1.8,     # quadratic penalty for inventory
        max_inventory_penalty: float = 5.0,     # cap on inventory penalty
        inventory_target: float = 0.0,          # target inventory level
        
        # Drawdown components
        drawdown_weight: float = 0.08,          # penalty for drawdowns
        max_drawdown_penalty: float = 0.6,      # cap on drawdown penalty
        drawdown_lookback: int = 50,            # window for drawdown calculation
        
        # Execution quality
        latency_weight: float = 0.12,           # penalty per ms of latency
        impact_weight: float = 0.08,            # penalty for market impact
        
        # Cost structure
        action_cost: float = 0.015,             # fixed cost per action
        holding_cost_weight: float = 0.025,     # per-step cost of holding inventory
        holding_cost_decay: float = 0.98,       # decay factor for holding cost over time
        
        # Position management incentives
        flatten_weight: float = 0.15,           # reward for reducing absolute position
        signal_alignment_weight: float = 0.2,   # reward for aligning with market signals
        
        # Terminal handling
        terminal_inventory_cost: float = 6.0,   # penalty per unit for terminal inventory
        
        # Opportunity components (GRPO specific)
        opportunity_weight: float = 0.3,        # weight for opportunity recognition
        opportunity_horizon: int = 20,          # lookahead horizon for opportunities
        opportunity_threshold: float = 0.05,    # threshold for opportunity detection
        risk_adjusted_scaling: float = 1.2,     # scale opportunities by risk factors
        
        # Normalization and clipping
        normalize_rewards: bool = True,
        clip_min: float = -4.0,
        clip_max: float = 4.0,
        
        # Utility parameters
        reward_smoothing: float = 0.0,          # EMA factor for reward smoothing (0.0 = no smoothing)
        component_history_length: int = 100,    # length of component history to keep
        
        **kwargs
    ):
        # PnL weights
        self.pnl_weight = pnl_weight
        self.unrealized_weight = unrealized_weight

        # Spread capture
        self.spread_capture_weight = spread_capture_weight
        
        # Inventory management
        self.inventory_risk_weight = inventory_risk_weight
        self.max_inventory_penalty = max_inventory_penalty
        self.inventory_target = inventory_target
        
        # Drawdown parameters
        self.drawdown_weight = drawdown_weight
        self.max_drawdown_penalty = max_drawdown_penalty
        self.drawdown_lookback = drawdown_lookback
        
        # Execution quality
        self.latency_weight = latency_weight
        self.impact_weight = impact_weight
        
        # Cost structure
        self.action_cost = action_cost
        self.holding_cost_weight = holding_cost_weight
        self.holding_cost_decay = holding_cost_decay
        self.holding_time = {}  # Dict to track holding time for each position increment
        
        # Position management
        self.flatten_weight = flatten_weight
        self.signal_alignment_weight = signal_alignment_weight
        
        # Terminal handling
        self.terminal_inventory_cost = terminal_inventory_cost
        
        # Opportunity components (GRPO specific)
        self.opportunity_weight = opportunity_weight
        self.opportunity_horizon = opportunity_horizon
        self.opportunity_threshold = opportunity_threshold
        self.risk_adjusted_scaling = risk_adjusted_scaling
        
        # Normalization / clipping
        self.normalize_rewards = normalize_rewards
        self.clip_min = clip_min
        self.clip_max = clip_max
        
        # Utility parameters
        self.reward_smoothing = reward_smoothing
        self.last_reward = 0.0
        self.component_history_length = component_history_length
        self.component_history = {}
        
        self.reset()

    def reset(self):
        """Clears reward history and state at the start of each episode."""
        self.position_history = []
        self.pnl_history = []
        self.price_history = []
        self.spread_history = []
        self.vol_estimate = None
        self.holding_time = {}
        self.last_reward = 0.0
        self.component_history = {}
        self.reward_components: Dict[str, float] = {}
        self.opportunity_estimates = deque(maxlen=self.opportunity_horizon)
        self.market_signals = deque(maxlen=self.opportunity_horizon)
        self.step_count = 0

    def _update_histories(self, position: float, pnl_realized: float, 
                         pnl_unrealized: float, mid_price: Optional[float] = None,
                         spread: Optional[float] = None):
        """Update internal state histories."""
        self.position_history.append(position)
        total_pnl = pnl_realized + pnl_unrealized
        self.pnl_history.append(total_pnl)
        
        if mid_price is not None:
            self.price_history.append(mid_price)
            
        if spread is not None:
            self.spread_history.append(spread)
            
        self.step_count += 1

    def _estimate_volatility(self) -> float:
        """Estimate market volatility based on recent price history."""
        if len(self.price_history) < 5:
            return 0.01  # Default low volatility if not enough history
            
        # Calculate rolling returns
        returns = np.diff(self.price_history[-min(20, len(self.price_history)):]) / \
                 self.price_history[-min(20, len(self.price_history)):-1]
        
        vol = max(0.001, float(np.std(returns)))
        return vol

    def _calculate_pnl_reward(self, pnl_realized: float, pnl_unrealized: float) -> float:
        """Calculate the PnL component of the reward."""
        return pnl_realized + self.unrealized_weight * pnl_unrealized

    def _calculate_inventory_penalty(self, position: float) -> float:
        """Calculate inventory risk penalty (quadratic deviation from target)."""
        deviation = position - self.inventory_target
        penalty = (deviation ** 2) * 0.01
        return min(self.max_inventory_penalty, penalty)

    def _calculate_spread_capture(self, executed_price: Optional[float], 
                                 mid_price: Optional[float], 
                                 spread: float,
                                 order_type: str) -> float:
        """Calculate spread capture reward for limit orders."""
        if order_type != "limit" or executed_price is None or mid_price is None:
            return 0.0
            
        if spread <= 0:
            return 0.0
            
        half_s = spread / 2
        spread_capture = min(1.0, abs(executed_price - mid_price) / half_s) * spread
        return spread_capture

    def _calculate_drawdown_penalty(self) -> float:
        """Calculate drawdown penalty based on recent PnL history."""
        if len(self.pnl_history) < 2:
            return 0.0
            
        recent = self.pnl_history[-min(len(self.pnl_history), self.drawdown_lookback):]
        peak = max(recent)
        
        if peak <= 0:
            return 0.0
            
        current = recent[-1]
        dd = max(0.0, (peak - current) / peak)
        # Use dd^2 * penalty cap to get a quadratic penalty
        dd_pen = dd * dd * self.max_drawdown_penalty
        
        return dd_pen

    def _calculate_holding_cost(self, position: float) -> float:
        """
        Calculate holding cost with time decay.
        Positions held longer have reduced per-step costs.
        """
        cost = self.holding_cost_weight * abs(position)
        
        # Apply time decay based on position age
        if abs(position) > 0 and self.step_count > 1:
            # Get average age of the position
            avg_age = 1  # Default age
            if str(position) in self.holding_time:
                avg_age = max(1, self.step_count - self.holding_time[str(position)])
            
            # Apply decay factor based on age
            decay_factor = self.holding_cost_decay ** min(20, avg_age)
            cost *= decay_factor
            
        return cost

    def _calculate_flatten_reward(self, position: float) -> float:
        """Reward for moving toward zero inventory."""
        if len(self.position_history) <= 1:
            return 0.0
            
        prev_pos = self.position_history[-2]
        flatten_bonus = max(0.0, abs(prev_pos) - abs(position))
        return flatten_bonus

    def _evaluate_opportunity(self, position: float, pnl_realized: float, 
                             mid_price: Optional[float] = None,
                             spread: Optional[float] = None,
                             market_signals: Optional[Dict[str, float]] = None) -> float:
        """
        Evaluate market opportunities based on price patterns, volatility, 
        spread dynamics, and optional external signals.
        
        This is the core of the GRPO approach - it assesses potential future returns
        beyond immediate PnL.
        """
        opportunity_score = 0.0
        
        # Basic opportunity from volatility
        if len(self.price_history) >= 5 and mid_price is not None:
            # Update volatility estimate
            self.vol_estimate = self._estimate_volatility()
            
            # Higher volatility = more opportunity
            vol_opportunity = min(1.0, self.vol_estimate * 100)
            opportunity_score += vol_opportunity * 0.3
        
        # Spread opportunity (tighter spreads = better opportunity)
        if spread is not None and len(self.spread_history) >= 5:
            avg_spread = np.mean(self.spread_history[-5:])
            if avg_spread > 0:
                spread_ratio = min(2.0, max(0.2, spread / avg_spread))
                if spread_ratio < 1.0:  # Tighter than average = opportunity
                    opportunity_score += (1.0 - spread_ratio) * 0.2
        
        # Trend/reversal pattern opportunity
        if len(self.price_history) >= 10:
            recent_prices = self.price_history[-10:]
            # Simple trend detection
            short_trend = (recent_prices[-1] - recent_prices[-3]) / max(0.001, recent_prices[-3])
            long_trend = (recent_prices[-1] - recent_prices[-10]) / max(0.001, recent_prices[-10])
            
            # Potential reversal or continuation patterns
            if (short_trend * long_trend < 0) and abs(short_trend) > self.opportunity_threshold:
                # Possible reversal pattern
                opportunity_score += min(0.5, abs(short_trend) * 5) * 0.3
            elif (short_trend * long_trend > 0) and abs(short_trend) > self.opportunity_threshold:
                # Strong trend continuation
                opportunity_score += min(0.5, abs(short_trend) * 5) * 0.2
                
        # External market signals if provided
        if market_signals is not None:
            self.market_signals.append(market_signals)
            signal_score = market_signals.get('opportunity_score', 0.0)
            opportunity_score += signal_score * 0.3
            
        # Scale opportunity by risk adjustment factor
        if abs(position) > 0:
            # Reduce opportunity score as position size increases (risk management)
            risk_factor = max(0.2, min(1.0, 1.0 / (abs(position) * 0.1 + 0.5)))
            opportunity_score *= risk_factor * self.risk_adjusted_scaling
            
        # Store this estimate
        self.opportunity_estimates.append(opportunity_score)
        
        return opportunity_score

    def _calculate_signal_alignment(self, action: int, market_signals: Optional[Dict[str, Any]] = None) -> float:
        """
        Calculate reward for aligning actions with market signals.
        Rewards actions that align with detected market opportunities.
        """
        if market_signals is None or 'direction' not in market_signals:
            return 0.0
            
        # Extract the market signal direction (-1 to 1 range)
        signal_direction = max(-1.0, min(1.0, market_signals['direction']))
        
        # Convert action to direction: -1 (sell), 0 (hold), 1 (buy)
        action_direction = 0.0
        if action > 0:  # buy
            action_direction = 1.0
        elif action < 0:  # sell
            action_direction = -1.0
            
        # Reward alignment between signal and action
        alignment = max(0.0, signal_direction * action_direction)
        return alignment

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
        market_signals: Optional[Dict[str, Any]] = None,
        done: bool = False,
        **kwargs
    ) -> float:
        """
        Compute one-step GRPO reward, combining immediate returns with opportunity potential.

        Args:
          action           – int action index
          position         – current net position
          pnl_realized     – profit/loss realized this step
          pnl_unrealized   – unrealized PnL
          spread           – current bid-ask spread
          executed_price   – price at which an order filled
          mid_price        – current mid-price
          order_type       – "market" or "limit"
          ms_since_order   – latency metric
          depth_consumed   – market impact metric numerator
          depth_total      – market impact metric denominator
          market_signals   – optional dict of external market signals/indicators
          done             – whether this step ends the episode

        Returns:
          clipped float reward
        """
        # Update state histories
        self._update_histories(position, pnl_realized, pnl_unrealized, mid_price, spread)
        
        # Track position holding time
        if abs(position) > 0:
            pos_key = str(position)
            if pos_key not in self.holding_time:
                self.holding_time[pos_key] = self.step_count
        
        # Initialize reward components dict
        rc: Dict[str, float] = {}

        # 1) PnL Reward (realized + weighted unrealized)
        pnl_reward = self._calculate_pnl_reward(pnl_realized, pnl_unrealized)
        rc["pnl"] = pnl_reward

        # 2) Spread capture (only for limit fills)
        spread_reward = self._calculate_spread_capture(
            executed_price, mid_price, spread, order_type
        )
        rc["spread_capture"] = spread_reward

        # 3) Inventory penalty (quadratic with cap)
        inv_pen = self._calculate_inventory_penalty(position)
        rc["inventory_risk"] = -inv_pen

        # 4) Drawdown penalty
        dd_pen = self._calculate_drawdown_penalty()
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

        # 8) Holding cost (with time decay)
        hold_pen = self._calculate_holding_cost(position)
        rc["holding_cost"] = -hold_pen

        # 9) Flattening bonus (reward for reducing |position|)
        flatten_bonus = self._calculate_flatten_reward(position) 
        rc["flatten"] = flatten_bonus

        # 10) Opportunity recognition (GRPO specific)
        opportunity_score = self._evaluate_opportunity(
            position, pnl_realized, mid_price, spread, market_signals
        )
        rc["opportunity"] = opportunity_score
        
        # 11) Signal alignment (GRPO specific)
        alignment_reward = self._calculate_signal_alignment(action, market_signals)
        rc["signal_alignment"] = alignment_reward

        # Assemble base reward
        reward = (
            self.pnl_weight * pnl_reward
          + self.spread_capture_weight * spread_reward
          - self.inventory_risk_weight * inv_pen
          - self.drawdown_weight * dd_pen
          - lat_pen
          - imp_pen
          - act_pen
          - hold_pen
          + self.flatten_weight * flatten_bonus
          + self.opportunity_weight * opportunity_score
          + self.signal_alignment_weight * alignment_reward
        )

        # Terminal inventory penalty
        if done:
            term_pen = abs(position) * self.terminal_inventory_cost
            rc["terminal_inv_penalty"] = -term_pen
            reward -= term_pen

        # Apply reward smoothing if enabled
        if self.reward_smoothing > 0 and self.step_count > 1:
            # Use simple linear smoothing: (1-α)*current + α*previous
            reward = (1 - self.reward_smoothing) * reward + self.reward_smoothing * self.last_reward
            
        self.last_reward = reward

        # Apply normalization/clipping if desired
        if self.normalize_rewards:
            reward = np.clip(reward, self.clip_min, self.clip_max)

        # Store components for logging
        self.reward_components = rc
        
        # Update component history
        for component, value in rc.items():
            if component not in self.component_history:
                self.component_history[component] = deque(maxlen=self.component_history_length)
            self.component_history[component].append(value)
            
        return reward

    def get_reward_components(self) -> Dict[str, float]:
        """Return per-component breakdown for logging/diagnostics."""
        return self.reward_components
        
    def get_component_stats(self) -> Dict[str, Dict[str, float]]:
        """
        Get statistics on reward components over time.
        Returns min, max, mean, std for each component.
        """
        stats = {}
        for component, history in self.component_history.items():
            if len(history) > 0:
                values = np.array(history)
                stats[component] = {
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values))
                }
        return stats

    def get_opportunity_estimate(self) -> float:
        """Get the current opportunity estimate."""
        if not self.opportunity_estimates:
            return 0.0
        return self.opportunity_estimates[-1]
        
    def get_market_state(self) -> Dict[str, Any]:
        """Get market state information used by the reward function."""
        return {
            'position': self.position_history[-1] if self.position_history else 0.0,
            'volatility': self.vol_estimate if self.vol_estimate else 0.0,
            'opportunity_score': self.get_opportunity_estimate(),
            'step_count': self.step_count
        } 