import unittest
import numpy as np
from reward import RewardFunction

class TestRewardFunction(unittest.TestCase):
    """Test cases for the trading reward function."""
    
    def setUp(self):
        """Set up a reward function for testing."""
        self.reward_fn = RewardFunction(
            pnl_weight=1.0,
            spread_capture_weight=0.5,
            inventory_risk_weight=0.3,
            drawdown_weight=0.3,
            action_cost=0.01,
            max_inventory_penalty=1.0,
            normalize_rewards=False,  # Disable normalization for testing
            max_drawdown_penalty=1.0,
            drawdown_lookback=5,
            latency_weight=0.1,
            impact_weight=0.2
        )
    
    def test_pnl_reward(self):
        """Test that PnL rewards are calculated correctly."""
        # Test with only realized PnL
        reward = self.reward_fn._calculate_pnl_reward(1.0, 0.0)
        self.assertEqual(reward, 1.0)
        
        # Test with only unrealized PnL
        reward = self.reward_fn._calculate_pnl_reward(0.0, 1.0)
        self.assertEqual(reward, 0.5)  # Unrealized is weighted at 0.5
        
        # Test with both realized and unrealized
        reward = self.reward_fn._calculate_pnl_reward(1.0, 1.0)
        self.assertEqual(reward, 1.5)
    
    def test_inventory_penalty(self):
        """Test that inventory penalties are calculated correctly."""
        # Test with no position
        penalty = self.reward_fn._calculate_inventory_penalty(0.0)
        self.assertEqual(penalty, 0.0)
        
        # Test with small position
        penalty = self.reward_fn._calculate_inventory_penalty(5.0)
        self.assertEqual(penalty, 1.0)  # 5^2 * 0.05 = 1.25, but capped at 1.0
        
        # Test with large position (should be capped)
        penalty = self.reward_fn._calculate_inventory_penalty(15.0)
        self.assertEqual(penalty, 1.0)  # max_inventory_penalty is 1.0
    
    def test_spread_capture(self):
        """Test that spread capture rewards are calculated correctly."""
        # Test buying below mid price (good execution)
        # Mid price: 100.0, spread: 0.1, executed at 99.95 (0.05 below mid, half of spread)
        reward = self.reward_fn._calculate_spread_capture(99.95, 100.0, 0.1)
        # Expected: 1.0 (100% of half-spread) * 0.1 (spread) = 0.1
        self.assertAlmostEqual(reward, 0.1)
        
        # Test selling above mid price (good execution)
        # Mid price: 100.0, spread: 0.2, executed at 100.08 (0.08 above mid, 80% of half-spread)
        reward = self.reward_fn._calculate_spread_capture(100.08, 100.0, 0.2)
        # Expected: 0.8 (80% of half-spread) * 0.2 (spread) = 0.16
        self.assertAlmostEqual(reward, 0.16)
        
        # Test bad execution (outside the spread)
        # Mid price: 100.0, spread: 0.1, executed at 100.1 (0.1 above mid, full half-spread + more)
        reward = self.reward_fn._calculate_spread_capture(100.1, 100.0, 0.1)
        # Expected: 1.0 (capped at 100% of half-spread) * 0.1 (spread) = 0.1
        self.assertAlmostEqual(reward, 0.1)
        
        # Test zero spread
        reward = self.reward_fn._calculate_spread_capture(100.0, 100.0, 0.0)
        self.assertEqual(reward, 0.0)
    
    def test_drawdown_penalty(self):
        """Test that drawdown penalties are calculated correctly."""
        # No history - should return 0
        penalty = self.reward_fn._calculate_drawdown_penalty()
        self.assertEqual(penalty, 0.0)
        
        # Single point - should return 0
        self.reward_fn.pnl_history = [1.0]
        penalty = self.reward_fn._calculate_drawdown_penalty()
        self.assertEqual(penalty, 0.0)
        
        # Increasing PnL - no drawdown
        self.reward_fn.pnl_history = [1.0, 1.2, 1.5, 1.8, 2.0]
        penalty = self.reward_fn._calculate_drawdown_penalty()
        self.assertEqual(penalty, 0.0)
        
        # Small drawdown from peak
        # Peak: 2.0, Current: 1.8, Drawdown: 10%
        self.reward_fn.pnl_history = [1.0, 1.5, 2.0, 1.9, 1.8]
        penalty = self.reward_fn._calculate_drawdown_penalty()
        # Expected: (0.1)^2 * 1.0 = 0.01
        self.assertAlmostEqual(penalty, 0.01)
        
        # Larger drawdown from peak
        # Peak: 2.0, Current: 1.0, Drawdown: 50%
        self.reward_fn.pnl_history = [0.5, 1.0, 2.0, 1.5, 1.0]
        penalty = self.reward_fn._calculate_drawdown_penalty()
        # Expected: (0.5)^2 * 1.0 = 0.25
        self.assertEqual(penalty, 0.25)
        
        # Very large drawdown (tests capping)
        # Peak: 10.0, Current: 1.0, Drawdown: 90%
        self.reward_fn.pnl_history = [5.0, 8.0, 10.0, 5.0, 1.0]
        penalty = self.reward_fn._calculate_drawdown_penalty()
        # Expected: (0.9)^2 * 1.0 = 0.81
        self.assertAlmostEqual(penalty, 0.81)
        
        # Negative peak (should return 0)
        self.reward_fn.pnl_history = [-2.0, -1.5, -1.0, -1.2, -1.5]
        penalty = self.reward_fn._calculate_drawdown_penalty()
        self.assertEqual(penalty, 0.0)
        
        # Test lookback window
        # Only the last 5 values should be considered, peak within window is 5.0
        self.reward_fn.pnl_history = [10.0, 8.0, 2.0, 3.0, 5.0, 4.0, 3.0]
        penalty = self.reward_fn._calculate_drawdown_penalty()
        # Expected: (5.0 - 3.0) / 5.0 = 0.4, then (0.4)^2 * 1.0 = 0.16
        self.assertAlmostEqual(penalty, 0.16)
    
    def test_latency_penalty(self):
        """Test that latency penalties are calculated correctly."""
        # Test with no latency information
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01
        )
        components = self.reward_fn.get_reward_components()
        self.assertEqual(components["latency"], 0.0)
        
        # Test with low latency
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01,
            ms_since_order=10.0
        )
        components = self.reward_fn.get_reward_components()
        # Expected: -0.1 * 10.0 = -1.0
        self.assertEqual(components["latency"], -1.0)
        
        # Test with high latency
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01,
            ms_since_order=50.0
        )
        components = self.reward_fn.get_reward_components()
        # Expected: -0.1 * 50.0 = -5.0
        self.assertEqual(components["latency"], -5.0)
    
    def test_market_impact_penalty(self):
        """Test that market impact penalties are calculated correctly."""
        # Test with no impact information
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01
        )
        components = self.reward_fn.get_reward_components()
        self.assertEqual(components["impact"], 0.0)
        
        # Test with low impact (25% of depth)
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01,
            depth_consumed=5.0,
            depth_total=20.0
        )
        components = self.reward_fn.get_reward_components()
        # Expected: -0.2 * (5.0/20.0) = -0.05
        self.assertEqual(components["impact"], -0.05)
        
        # Test with high impact (80% of depth)
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01,
            depth_consumed=80.0,
            depth_total=100.0
        )
        components = self.reward_fn.get_reward_components()
        # Expected: -0.2 * (80.0/100.0) = -0.16
        self.assertAlmostEqual(components["impact"], -0.16)
        
        # Test with zero depth_total (should use max(1.0, depth_total))
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=0.0,
            pnl_unrealized=0.0,
            spread=0.01,
            depth_consumed=5.0,
            depth_total=0.0
        )
        components = self.reward_fn.get_reward_components()
        # Expected: -0.2 * (5.0/1.0) = -1.0
        self.assertEqual(components["impact"], -1.0)
    
    def test_full_reward_calculation_profitable_trade(self):
        """Test a complete reward calculation for a profitable trade."""
        # Simulate a profitable market buy with latency and impact
        reward = self.reward_fn.calculate_reward(
            action=0,  # 0 = buy
            position=3.0,  # Holding 3 units
            pnl_realized=1.5,  # Realized profit
            pnl_unrealized=0.5,  # Unrealized profit
            spread=0.02,  # Current spread
            order_type="market",
            ms_since_order=15.0,  # 15ms latency
            depth_consumed=4.0,
            depth_total=10.0  # 40% impact
        )
        
        # Check the reward components
        components = self.reward_fn.get_reward_components()
        
        # Expected:
        # PnL: 1.5 + 0.5 * 0.5 = 1.75
        # Inventory penalty: 3^2 * 0.05 = 0.45 (capped at 1.0)
        # Action cost: 0.01
        # Latency penalty: 15.0 * 0.1 = 1.5
        # Impact penalty: (4.0/10.0) * 0.2 = 0.08
        # Total: 1.75 - 0.3*0.45 - 0.01 - 1.5 - 0.08 = -0.005
        
        self.assertAlmostEqual(components["pnl"], 1.75)
        self.assertAlmostEqual(components["inventory_risk"], -0.45)
        self.assertAlmostEqual(components["action_cost"], -0.01)
        self.assertAlmostEqual(components["latency"], -1.5)
        self.assertAlmostEqual(components["impact"], -0.08)
        self.assertAlmostEqual(reward, 1.75 - 0.3*0.45 - 0.01 - 1.5 - 0.08, places=5)
    
    def test_full_reward_calculation_unprofitable_trade(self):
        """Test a complete reward calculation for an unprofitable trade."""
        # Simulate a losing market sell with latency and impact
        reward = self.reward_fn.calculate_reward(
            action=1,  # 1 = sell
            position=-5.0,  # Short 5 units
            pnl_realized=-1.0,  # Realized loss
            pnl_unrealized=-0.2,  # Unrealized loss
            spread=0.03,  # Current spread
            order_type="market",
            ms_since_order=5.0,  # 5ms latency
            depth_consumed=2.0,
            depth_total=20.0  # 10% impact
        )
        
        # Check the reward components
        components = self.reward_fn.get_reward_components()
        
        # Expected:
        # PnL: -1.0 + 0.5 * -0.2 = -1.1
        # Inventory penalty: 5^2 * 0.05 = 1.25 (capped at 1.0)
        # Action cost: 0.01
        # Latency penalty: 5.0 * 0.1 = 0.5
        # Impact penalty: (2.0/20.0) * 0.2 = 0.02
        # Total: -1.1 - 0.3*1.0 - 0.01 - 0.5 - 0.02 = -1.93
        
        self.assertAlmostEqual(components["pnl"], -1.1)
        self.assertAlmostEqual(components["inventory_risk"], -1.0)
        self.assertAlmostEqual(components["action_cost"], -0.01)
        self.assertAlmostEqual(components["latency"], -0.5)
        self.assertAlmostEqual(components["impact"], -0.02)
        self.assertAlmostEqual(reward, -1.1 - 0.3*1.0 - 0.01 - 0.5 - 0.02, places=5)
    
    def test_hold_action_no_penalty(self):
        """Test that hold actions don't incur action cost penalties."""
        # Simulate a hold action
        reward = self.reward_fn.calculate_reward(
            action=2,  # 2 = hold
            position=1.0,
            pnl_realized=0.0,
            pnl_unrealized=0.1,
            spread=0.01,
            order_type="market"
        )
        
        # Check the reward components
        components = self.reward_fn.get_reward_components()
        
        # No action cost should be applied
        self.assertEqual(components["action_cost"], 0.0)
    
    def test_limit_order_with_spread_capture(self):
        """Test reward calculation with limit orders and spread capture."""
        # Simulate a successful limit order execution
        reward = self.reward_fn.calculate_reward(
            action=3,  # 3 = quote
            position=0.0,
            pnl_realized=0.5,
            pnl_unrealized=0.0,
            spread=0.05,
            executed_price=100.0,
            mid_price=100.025,  # Middle of the spread
            order_type="limit"
        )
        
        # Check the reward components
        components = self.reward_fn.get_reward_components()
        
        # Expected spread capture reward: 0.025/0.025 * 0.05 = 0.05
        self.assertAlmostEqual(components["spread_capture"], 0.05)
        
        # Total reward should include spread capture with weight
        expected_reward = 0.5 + 0.5 * 0.05 - 0.01  # PnL + weighted spread - action cost
        self.assertAlmostEqual(reward, expected_reward)
    
    def test_normalization(self):
        """Test that reward normalization functions correctly."""
        # Create a reward function with normalization enabled
        reward_fn_normalized = RewardFunction(
            pnl_weight=1.0,
            normalize_rewards=True
        )
        
        # Test clipping of large positive values
        large_reward = reward_fn_normalized._normalize_reward(10.0)
        self.assertEqual(large_reward, 5.0)  # Clipped to 5.0
        
        # Test clipping of large negative values
        large_negative = reward_fn_normalized._normalize_reward(-20.0)
        self.assertEqual(large_negative, -5.0)  # Clipped to -5.0
        
        # Test values within range remain unchanged
        normal_reward = reward_fn_normalized._normalize_reward(3.0)
        self.assertEqual(normal_reward, 3.0)
    
    def test_reset_functionality(self):
        """Test that the reset method clears historical data."""
        # Add some history
        self.reward_fn.position_history = [1.0, 2.0, 3.0]
        self.reward_fn.pnl_history = [0.1, 0.2, 0.3]
        self.reward_fn.reward_components = {"pnl": 0.5}
        
        # Reset the reward function
        self.reward_fn.reset()
        
        # Check that everything is cleared
        self.assertEqual(len(self.reward_fn.position_history), 0)
        self.assertEqual(len(self.reward_fn.pnl_history), 0)
        self.assertEqual(len(self.reward_fn.reward_components), 0)

    def test_combined_latency_and_impact(self):
        """Test the combined effect of latency and market impact penalties."""
        # Test with various combinations of latency and market impact
        
        # Case 1: High latency, low impact
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=1.0,
            pnl_unrealized=0.0,
            spread=0.01,
            ms_since_order=30.0,  # High latency
            depth_consumed=1.0,
            depth_total=20.0  # Low impact (5%)
        )
        components = self.reward_fn.get_reward_components()
        # Expected latency penalty: -0.1 * 30.0 = -3.0
        # Expected impact penalty: -0.2 * (1.0/20.0) = -0.01
        self.assertAlmostEqual(components["latency"], -3.0)
        self.assertAlmostEqual(components["impact"], -0.01)
        
        # Case 2: Low latency, high impact
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=1.0,
            pnl_unrealized=0.0,
            spread=0.01,
            ms_since_order=5.0,  # Low latency
            depth_consumed=15.0,
            depth_total=20.0  # High impact (75%)
        )
        components = self.reward_fn.get_reward_components()
        # Expected latency penalty: -0.1 * 5.0 = -0.5
        # Expected impact penalty: -0.2 * (15.0/20.0) = -0.15
        self.assertAlmostEqual(components["latency"], -0.5)
        self.assertAlmostEqual(components["impact"], -0.15)
        
        # Case 3: Both high
        reward = self.reward_fn.calculate_reward(
            action=0,
            position=0.0,
            pnl_realized=1.0,
            pnl_unrealized=0.0,
            spread=0.01,
            ms_since_order=30.0,  # High latency
            depth_consumed=15.0,
            depth_total=20.0  # High impact (75%)
        )
        components = self.reward_fn.get_reward_components()
        # Expected latency penalty: -0.1 * 30.0 = -3.0
        # Expected impact penalty: -0.2 * (15.0/20.0) = -0.15
        self.assertAlmostEqual(components["latency"], -3.0)
        self.assertAlmostEqual(components["impact"], -0.15)
        
        # Verify these penalties are properly reflected in the final reward
        expected_reward = 1.0 - 3.0 - 0.15 - 0.01  # PnL - latency - impact - action_cost
        self.assertAlmostEqual(reward, expected_reward)


if __name__ == "__main__":
    unittest.main() 