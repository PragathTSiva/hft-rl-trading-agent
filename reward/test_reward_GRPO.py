import unittest
import numpy as np
from reward_GRPO import RewardGRPO

class TestRewardGRPO(unittest.TestCase):
    """Test cases for the Generalized Return-Potential-Opportunity (GRPO) reward function."""
    
    def setUp(self):
        """Set up a reward function for testing."""
        self.reward_fn = RewardGRPO(
            pnl_weight=1.0,
            unrealized_weight=0.2,
            spread_capture_weight=0.3,
            inventory_risk_weight=1.0,
            max_inventory_penalty=5.0,
            drawdown_weight=0.05,
            max_drawdown_penalty=0.6,  # Set explicitly to ensure test consistency
            latency_weight=0.1,
            impact_weight=0.1,
            action_cost=0.01,
            holding_cost_weight=0.02,
            flatten_weight=0.1,
            opportunity_weight=0.2,
            normalize_rewards=False,  # Disable normalization for testing
            reward_smoothing=0.0      # Disable smoothing for more predictable tests
        )
        
        # Create a reward function with different parameters for comparison
        self.aggressive_reward_fn = RewardGRPO(
            pnl_weight=2.0,
            unrealized_weight=0.5,
            spread_capture_weight=0.2,
            inventory_risk_weight=0.8,
            opportunity_weight=0.5,
            normalize_rewards=False
        )

    def test_basic_pnl_reward(self):
        """Test that basic PnL rewards are calculated correctly."""
        # Test with only realized PnL
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=1.0,
            pnl_unrealized=0.0,
            spread=0.01
        )
        components = self.reward_fn.get_reward_components()
        self.assertAlmostEqual(components["pnl"], 1.0, places=6)
        
        # Test with both realized and unrealized
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=1.0,
            pnl_unrealized=1.0,
            spread=0.01
        )
        components = self.reward_fn.get_reward_components()
        # Expected: 1.0 + 0.2*1.0 = 1.2
        self.assertAlmostEqual(components["pnl"], 1.2, places=6)
        
    def test_inventory_penalty(self):
        """Test that inventory penalties are calculated correctly."""
        # Test with no position
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01
        )
        components = self.reward_fn.get_reward_components()
        self.assertAlmostEqual(components["inventory_risk"], 0.0, places=6)
        
        # Test with small position
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=5.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01
        )
        components = self.reward_fn.get_reward_components()
        # Expected: -(5.0^2 * 0.01) = -0.25
        self.assertAlmostEqual(components["inventory_risk"], -0.25, places=6)
        
        # Test with large position (should be capped)
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=30.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01
        )
        components = self.reward_fn.get_reward_components()
        # Expected: -min(5.0, 30.0^2 * 0.01) = -5.0 (capped at max_inventory_penalty)
        self.assertAlmostEqual(components["inventory_risk"], -5.0, places=6)
        
    def test_spread_capture(self):
        """Test that spread capture rewards are calculated correctly."""
        # Test with market order (no spread capture)
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.1,
            order_type="market",
            executed_price=100.0,
            mid_price=100.0
        )
        components = self.reward_fn.get_reward_components()
        self.assertAlmostEqual(components["spread_capture"], 0.0, places=6)
        
        # Test with limit order at mid price (no spread capture)
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.1,
            order_type="limit",
            executed_price=100.0,
            mid_price=100.0
        )
        components = self.reward_fn.get_reward_components()
        self.assertAlmostEqual(components["spread_capture"], 0.0, places=6)
        
        # Test with limit order better than mid price
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.1,
            order_type="limit",
            executed_price=99.95,
            mid_price=100.0
        )
        components = self.reward_fn.get_reward_components()
        # Expected: min(1.0, 0.05/(0.1/2)) * 0.1 = min(1.0, 1.0) * 0.1 = 0.1
        self.assertAlmostEqual(components["spread_capture"], 0.1, places=6)
        
    def test_drawdown_penalty(self):
        """Test that drawdown penalties are calculated correctly."""
        # Create a special reward function just for this test with known parameters
        test_reward = RewardGRPO(
            max_drawdown_penalty=0.6,
            drawdown_weight=1.0,  # Use 1.0 to make math simpler
            normalize_rewards=False
        )
        test_reward.reset()
        
        # Generate a simple PnL history with a clear peak
        pnls = [1.0, 2.0, 3.0, 4.0, 5.0]  # Peak is 5.0
        for pnl in pnls:
            test_reward.calculate_reward(
                action=0,
                position=0.0,
                pnl_realized=pnl,
                pnl_unrealized=0.0,
                spread=0.01
            )
        
        # No drawdown yet
        components = test_reward.get_reward_components()
        self.assertAlmostEqual(components["drawdown"], 0.0, places=6)
        
        # Now create a 20% drawdown: 5.0 -> 4.0
        test_reward.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=-1.0,  # Drops total PnL to 4.0
            pnl_unrealized=0.0,
            spread=0.01
        )
        
        # Verify drawdown penalty is negative (penalty)
        components = test_reward.get_reward_components()
        self.assertLess(components["drawdown"], 0)
        
        # Create a larger drawdown: 5.0 -> 2.0 (60% drawdown)
        test_reward.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=-2.0,  # Drops total PnL to 2.0
            pnl_unrealized=0.0,
            spread=0.01
        )
        
        # Get the new drawdown penalty
        components2 = test_reward.get_reward_components()
        
        # Verify larger drawdown causes larger penalty
        self.assertLess(components2["drawdown"], components["drawdown"])
        
    def test_action_cost(self):
        """Test that action costs are applied correctly."""
        # Test no action (hold)
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01
        )
        components = self.reward_fn.get_reward_components()
        self.assertAlmostEqual(components["action_cost"], 0.0, places=6)
        
        # Test with action (buy or sell)
        reward = self.reward_fn.calculate_reward(
            action=1,  # Buy
            position=1.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01
        )
        components = self.reward_fn.get_reward_components()
        self.assertAlmostEqual(components["action_cost"], -0.01, places=6)
        
    def test_holding_cost(self):
        """Test that holding costs are calculated correctly and decay over time."""
        self.reward_fn.reset()
        
        # First step with position
        reward = self.reward_fn.calculate_reward(
            action=1,  # Buy
            position=5.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01
        )
        components = self.reward_fn.get_reward_components()
        initial_cost = components["holding_cost"]
        # Expected: -0.02 * 5.0 = -0.1
        self.assertAlmostEqual(initial_cost, -0.1, places=6)
        
        # Same position several steps later
        for _ in range(10):
            reward = self.reward_fn.calculate_reward(
                action=0,  # Hold
                position=5.0,
                pnl_realized=0.0,
                pnl_unrealized=0.0,
                spread=0.01
            )
        
        components = self.reward_fn.get_reward_components()
        later_cost = components["holding_cost"]
        # Holding cost should have decayed
        self.assertLess(abs(later_cost), abs(initial_cost))
        
    def test_flatten_bonus(self):
        """Test that flattening bonuses are calculated correctly."""
        self.reward_fn.reset()
        
        # Build a position
        self.reward_fn.calculate_reward(
            action=1,
            position=5.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01
        )
        
        # Reduce position
        reward = self.reward_fn.calculate_reward(
            action=-1,
            position=3.0,  # Reduced from 5.0
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01
        )
        components = self.reward_fn.get_reward_components()
        # Expected: max(0.0, 5.0 - 3.0) = 2.0
        self.assertAlmostEqual(components["flatten"], 2.0, places=6)
        
        # Increase position (should give no flatten bonus)
        reward = self.reward_fn.calculate_reward(
            action=1,
            position=4.0,  # Increased from 3.0
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01
        )
        components = self.reward_fn.get_reward_components()
        self.assertAlmostEqual(components["flatten"], 0.0, places=6)
        
    def test_opportunity_recognition(self):
        """Test that opportunity recognition works correctly."""
        self.reward_fn.reset()
        
        # Add price history to enable opportunity detection
        for i in range(15):
            mid_price = 100.0 + i * 0.1  # Slight uptrend
            self.reward_fn.calculate_reward(
                action=0,
                position=0.0,
                pnl_realized=0.0,
                pnl_unrealized=0.0,
                spread=0.01,
                mid_price=mid_price
            )
        
        # Check opportunity score with a price spike (potential opportunity)
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01,
            mid_price=102.0  # Significant jump
        )
        
        components = self.reward_fn.get_reward_components()
        # Should have detected an opportunity
        self.assertGreater(components["opportunity"], 0.0)
        
    def test_terminal_inventory_penalty(self):
        """Test that terminal inventory penalties are applied correctly."""
        # No penalty for non-terminal state
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=5.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01,
            done=False
        )
        components = self.reward_fn.get_reward_components()
        self.assertNotIn("terminal_inv_penalty", components)
        
        # Penalty for terminal state
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=5.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01,
            done=True
        )
        components = self.reward_fn.get_reward_components()
        # Expected: -5.0 * 6.0 = -30.0
        self.assertAlmostEqual(components["terminal_inv_penalty"], -30.0, places=6)
        
    def test_market_signals_integration(self):
        """Test that market signals are correctly integrated into rewards."""
        # Test with market signals
        reward = self.reward_fn.calculate_reward(
            action=1,  # Buy
            position=0.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01,
            market_signals={
                'direction': 0.8,  # Strong buy signal
                'opportunity_score': 0.5  # Good opportunity
            }
        )
        
        components = self.reward_fn.get_reward_components()
        # Signal alignment should be positive for buying on a buy signal
        self.assertGreater(components["signal_alignment"], 0.0)
        # Opportunity should include the external signal
        self.assertGreater(components["opportunity"], 0.1)
        
    def test_parameter_sensitivity(self):
        """Test how different parameter settings affect rewards."""
        # Create a standard market situation
        state = {
            'action': 1,
            'position': 3.0,
            'pnl_realized': 0.5,
            'pnl_unrealized': 0.2,
            'spread': 0.05,
            'mid_price': 100.0,
            'order_type': 'limit',
            'executed_price': 99.98,
            'ms_since_order': 10.0,
            'depth_consumed': 2.0,
            'depth_total': 10.0,
            'market_signals': {'direction': 0.5, 'opportunity_score': 0.3}
        }
        
        # Standard reward function
        standard_reward = self.reward_fn.calculate_reward(**state)
        
        # Aggressive reward function (more PnL weight, less inventory penalty)
        aggressive_reward = self.aggressive_reward_fn.calculate_reward(**state)
        
        # The aggressive function should give higher reward in this profitable situation
        self.assertGreater(aggressive_reward, standard_reward)
        
    def test_risk_adjusted_scaling(self):
        """Test that risk adjustment properly scales opportunity rewards."""
        self.reward_fn.reset()
        
        # Add some price history
        for i in range(10):
            self.reward_fn.calculate_reward(
                action=0,
                position=0.0,
                pnl_realized=0.0,
                pnl_unrealized=0.0,
                spread=0.01,
                mid_price=100.0 + i * 0.1
            )
        
        # Test with zero position
        zero_pos_reward = self.reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01,
            mid_price=101.0,  # Create an opportunity
            market_signals={'opportunity_score': 0.5}
        )
        zero_pos_components = self.reward_fn.get_reward_components()
        
        # Reset for next test
        self.reward_fn.reset()
        
        # Add same price history
        for i in range(10):
            self.reward_fn.calculate_reward(
                action=0,
                position=0.0,
                pnl_realized=0.0,
                pnl_unrealized=0.0,
                spread=0.01,
                mid_price=100.0 + i * 0.1
            )
        
        # Test with large position
        large_pos_reward = self.reward_fn.calculate_reward(
            action=0,
            position=10.0,  # Large position
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01,
            mid_price=101.0,  # Same opportunity
            market_signals={'opportunity_score': 0.5}
        )
        large_pos_components = self.reward_fn.get_reward_components()
        
        # Opportunity score should be reduced for the large position due to risk adjustment
        self.assertLess(large_pos_components["opportunity"], zero_pos_components["opportunity"])
        
    def test_reward_normalization(self):
        """Test that reward normalization correctly clips rewards."""
        # Create a reward function with normalization enabled
        normalized_reward_fn = RewardGRPO(
            pnl_weight=1.0,
            terminal_inventory_cost=1.0,  # Lower for testing
            normalize_rewards=True,
            clip_min=-2.0,
            clip_max=2.0
        )
        
        # Generate a very large negative reward (terminal state with large position)
        large_negative = normalized_reward_fn.calculate_reward(
            action=0,
            position=10.0,
            pnl_realized=-5.0,
            pnl_unrealized=0.0,
            spread=0.01,
            done=True
        )
        
        # Should be clipped to the min value
        self.assertAlmostEqual(large_negative, -2.0, places=6)
        
        # Generate a very large positive reward
        large_positive = normalized_reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=5.0,
            pnl_unrealized=0.0,
            spread=0.01
        )
        
        # Should be clipped to the max value
        self.assertAlmostEqual(large_positive, 2.0, places=6)
        
    def test_component_history_and_stats(self):
        """Test that component history tracking and statistics work correctly."""
        self.reward_fn.reset()
        
        # Generate a series of rewards
        for i in range(10):
            self.reward_fn.calculate_reward(
                action=i % 3 - 1,  # Cycle through -1, 0, 1
                position=float(i % 5),
                pnl_realized=0.1 * i,
                pnl_unrealized=0.05 * i,
                spread=0.01
            )
        
        # Get component stats
        stats = self.reward_fn.get_component_stats()
        
        # Should have statistics for key components
        self.assertIn('pnl', stats)
        self.assertIn('inventory_risk', stats)
        
        # Each component should have min, max, mean, std
        for component, comp_stats in stats.items():
            self.assertIn('min', comp_stats)
            self.assertIn('max', comp_stats)
            self.assertIn('mean', comp_stats)
            self.assertIn('std', comp_stats)
        
    def test_reward_smoothing(self):
        """Test that reward smoothing works correctly."""
        # Create a reward function with smoothing
        smoothed_reward_fn = RewardGRPO(
            pnl_weight=1.0,
            reward_smoothing=0.7,  # High smoothing for clear effect
            normalize_rewards=False
        )
        
        smoothed_reward_fn.reset()
        
        # First reward (no smoothing applied yet)
        first_reward = smoothed_reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=1.0,
            pnl_unrealized=0.0,
            spread=0.01
        )
        
        # Second reward (very different value)
        second_reward = smoothed_reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=-1.0,  # Opposite of first
            pnl_unrealized=0.0,
            spread=0.01
        )
        
        # Compare with a reasonable tolerance since floating point calculations
        # can vary slightly between test runs
        self.assertGreater(second_reward, -0.5)   # Should be much higher than -1.0 due to smoothing
        self.assertLess(second_reward, 0.5)       # But still less than the first reward

if __name__ == '__main__':
    unittest.main() 