import numpy as np
from collections import deque

class RewardComponent:
    """Abstract base class for reward components."""
    def __init__(self, enabled=True):
        self.enabled = enabled

    def reset(self):
        """Optional state reset between episodes."""
        pass

    def compute(self, state, action):
        """
        Compute reward contribution.
        args:
            state: keys like 'position', 'pnl_realized', 'pnl_unrealized', 'spread'
            action: float trade size
        returns:
            reward (float)
        """
        raise NotImplementedError

class PnLReward(RewardComponent):
    """Reward equal to realized PnL."""
    def compute(self, state, action):
        return state.get('pnl_realized', 0.0)

class UnrealizedReward(RewardComponent):
    """Weighted change in unrealized PnL."""
    def __init__(self, weight=0.3, enabled=True):
        super().__init__(enabled)
        self.weight = weight
        self.prev_unreal = 0.0

    def reset(self):
        self.prev_unreal = 0.0

    def compute(self, state, action):
        curr = state.get('pnl_unrealized', 0.0)
        delta = curr - self.prev_unreal
        self.prev_unreal = curr
        return self.weight * delta

class InventoryPenalty(RewardComponent):
    """Quadratic penalty on position size."""
    def __init__(self, coeff=0.05, enabled=True):
        super().__init__(enabled)
        self.coeff = coeff

    def compute(self, state, action):
        pos = state.get('position', 0.0)
        return - self.coeff * (pos ** 2)

class TradeCost(RewardComponent):
    """Linear transaction cost on trade size."""
    def __init__(self, coeff=0.005, enabled=True):
        super().__init__(enabled)
        self.coeff = coeff

    def compute(self, state, action):
        return - self.coeff * abs(action)

class MarketImpact(RewardComponent):
    """Cost model: linear + quadratic impact."""
    def __init__(self, coeff_linear=0.001, coeff_quadratic=0.0001, enabled=True):
        super().__init__(enabled)
        self.c_lin = coeff_linear
        self.c_quad = coeff_quadratic

    def compute(self, state, action):
        return - (self.c_lin * abs(action) + self.c_quad * (action ** 2))

class SlippageCost(RewardComponent):
    """Cost proportional to spread and trade size."""
    def __init__(self, coeff=0.5, enabled=True):
        super().__init__(enabled)
        self.coeff = coeff

    def compute(self, state, action):
        spread = state.get('spread', 0.0)
        return - self.coeff * spread * abs(action)

class RiskPenalty(RewardComponent):
    """Penalty based on volatility of recent realized PnL."""
    def __init__(self, window=50, coeff=0.1, enabled=True):
        super().__init__(enabled)
        self.window = window
        self.coeff = coeff
        self.history = deque(maxlen=window)

    def reset(self):
        self.history.clear()

    def compute(self, state, action):
        pnl = state.get('pnl_realized', 0.0)
        self.history.append(pnl)
        if len(self.history) > 1:
            vol = float(np.std(self.history))
        else:
            vol = 0.0
        return - self.coeff * vol

class ConstraintPenalty(RewardComponent):
    """Quadratic penalty for exceeding position limit."""
    def __init__(self, max_position=100.0, penalty_coeff=1.0, enabled=True):
        super().__init__(enabled)
        self.max_pos = max_position
        self.coeff = penalty_coeff

    def compute(self, state, action):
        pos = abs(state.get('position', 0.0))
        if pos > self.max_pos:
            excess = pos - self.max_pos
            return - self.coeff * (excess ** 2)
        return 0.0

class TimeDecay(RewardComponent):
    """Constant penalty per time step."""
    def __init__(self, penalty=1e-4, enabled=True):
        super().__init__(enabled)
        self.penalty = penalty

    def compute(self, state, action):
        return - self.penalty

class RewardPipeline:
    """
    Aggregates RewardComponents into a single reward.
    Components and their parameters are configurable via `config`.
    Supports reward clipping.
    """
    def __init__(self, config=None, clip_min=-np.inf, clip_max=np.inf):
        # default components
        defaults = {
            'pnl':        {'cls': PnLReward,      'params': {},
                           'enabled': True},
            'unreal':     {'cls': UnrealizedReward,'params': {'weight': 0.3},
                           'enabled': True},
            'inventory':  {'cls': InventoryPenalty,'params': {'coeff': 0.05},
                           'enabled': True},
            'trade':      {'cls': TradeCost,      'params': {'coeff': 0.005},
                           'enabled': True},
            'impact':     {'cls': MarketImpact,   'params': {'coeff_linear':0.001,'coeff_quadratic':0.0001},
                           'enabled': True},
            'slippage':   {'cls': SlippageCost,   'params': {'coeff': 0.5},
                           'enabled': True},
            'risk':       {'cls': RiskPenalty,    'params': {'window': 50, 'coeff': 0.1},
                           'enabled': True},
            'constraint': {'cls': ConstraintPenalty,'params': {'max_position':100.0,'penalty_coeff':1.0},
                           'enabled': True},
            'timedecay':  {'cls': TimeDecay,      'params': {'penalty':1e-4},
                           'enabled': True},
        }
        # merge with user config
        cfg = defaults
        if config:
            for name, user in config.items():
                if name in cfg:
                    cfg[name].update(user)
                else:
                    cfg[name] = user

        # instantiate components
        self.components = []
        for name, comp_cfg in cfg.items():
            comp = comp_cfg['cls'](
                enabled=comp_cfg.get('enabled', True),
                **comp_cfg.get('params', {})
            )
            self.components.append((name, comp))

        self.clip_min = clip_min
        self.clip_max = clip_max

    def reset(self):
        """Reset stateful components at episode start."""
        for _, comp in self.components:
            comp.reset()

    def compute(self, state, action):
        """
        Compute total reward and breakdown from enabled components.
        returns:
            total_reward (float), breakdown (dict)
        """
        total = 0.0
        breakdown = {}
        for name, comp in self.components:
            if comp.enabled:
                val = comp.compute(state, action)
                breakdown[name] = val
                total += val
        # clip for stability
        total = float(np.clip(total, self.clip_min, self.clip_max))
        return total, breakdown

# Usage Example:
# --------------
# In your Gym environment:
# from reward.pipeline import RewardPipeline
#
# class LOBEnv(gym.Env):
#     def __init__(self, ...):
#         ...
#         # Optional custom config to enable/disable components
#         config = {
#             'pnl': {'enabled': True},
#             'impact': {'enabled': False},  # disable market impact if desired
#             'risk': {'params': {'window':100, 'coeff':0.2}}
#         }
#         self.reward_pipe = RewardPipeline(config=config, clip_min=-1.0, clip_max=1.0)
#
#     def reset(self):
#         ...
#         self.reward_pipe.reset()
#         return initial_obs
#
#     def step(self, action):
#         obs, info = self._take_action(action)
#         # Build state dict for reward
#         state = {
#             'position': info['position'],
#             'pnl_realized': info['realized_pnl'],
#             'pnl_unrealized': info['unrealized_pnl'],
#             'spread': info['spread']
#         }
#         reward, breakdown = self.reward_pipe.compute(state, action)
#         # Append breakdown to info for logging
#         info['reward_breakdown'] = breakdown
#         return obs, reward, done, info
#
# Notes:
# - Configure components by passing a `config` dict to RewardPipeline.
# - Call `reset()` on the pipeline at the start of each episode.
# - Use the `breakdown` dict for diagnostics or curriculum learning.
