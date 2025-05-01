import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from scipy.stats import ttest_1samp

def cluster_strategy_rediscovery(df, pca_components=2, dbscan_eps=0.3, dbscan_min_samples=5):
    """
    PCA + DBSCAN clustering for strategy rediscovery

    PCA to reduce feature dimensionality
    DBSCAN to cluster the data - known strategies tend to form dense clusters based on timing, imbalance, inventory, and agent hidden state embeddings

    features used: step_idx, inventory, spread, volume_imbalance, hidden_states
    1. step_idx: allows clusters to distinguish between fast and slow strategies
    2. inventory: can distinguish between strategies such as market making vs. momentum trading
    3. spread and volume_imbalance: can distinguish between spread-capture and directional strategies
    4. hidden_states: provides LSTM agent's internal representation of the market state

    returns array of cluster labels
    """

    feat_cols = [c for c in df.columns if c.startswith("hidden_state_")]
    feat_cols += ["step_idx", "inventory", "spread", "volume_imbalance"]
    X = df[feat_cols].fillna(0).values

    pca = PCA(n_components=pca_components, random_state=0)
    Xr = pca.fit_transform(X)

    db = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples)
    labels = db.fit_predict(Xr)

    return labels

def cluster_novel_strategy(df, tsne_components=2, dbscan_eps=0.3, dbscan_min_samples=3):
    """
    t-SNE + DBSCAN clustering for novel strategy discovery

    t-SNE good at preserving local neighborhoods of high-dimensional data 
    (exaggerates small, tight clusters that might correspond to a novel strategy)
    DBSCAN to cluster these novel strategy clusters

    features used: reward, spread, volume_imbalance, hidden_states
    1. reward: emphasizes trades that have unusually high profitability and risk-adjusted returns
    2. spread and volume_imbalance: helps explain how the reward was achieved
    3. hidden_states: provides LSTM agent's internal representation of the market state

    returns array of cluster labels
    """

    feat_cols = [c for c in df.columns if c.startswith("hidden_state_")]
    feat_cols += ["reward", "spread", "volume_imbalance"]
    X = df[feat_cols].fillna(0).values

    tsne = TSNE(n_components=tsne_components, init="random", random_state=0)
    Xr = tsne.fit_transform(X)

    db = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples)
    labels = db.fit_predict(Xr)

    return labels

def evaluate_risk_awareness(df, drawdown_q=0.95, inv_std_q=0.95, lag_q=0.95, iforest_contam=0.05):
    """
    uses set thresholds and isolation forest to identify risk-aware strategies

    features used: max_drawdown, inventory_std, reactivity_lag
    1. max_drawdown: size of worst loss in signficant when measuring risk
    2. inventory_std: high std indicates rapid position changes -> high risk
    3. reactivity_lag: high lag indicates slow reaction to market changes and vice versa

    risk categories are "safe", "risky"

    returns DataFrame with index = episode_id and columns = [max_drawdown, inventory_std, reactivity_lag, risk_category]
    """

    groups = df.groupby("episode_id")
    data = []

    for ep, g in groups:
        pnl = g['pnl'].values

        dd = np.maximum.accumulate(pnl) - pnl
        max_dd = np.max(dd) # max drawdown - how bad was the worst loss
        
        inv = g['inventory'].values
        inv_std = np.std(inv) # inv std tells how much agent changes position - higher std = higher risk

        lags = []

        for i in range(1, len(pnl)):
            if pnl[i] < pnl[i-1]:
                # we measure lag when drawdown occurs
                base = abs(inv[i-1]) # check position size at time of drawdown

                for j in range(i+1, len(inv)):
                    if inv[j] < base:
                        lag = g["step_idx"].iloc[j] - g["step_idx"].iloc[i] # reactivity lag
                        lags.append(lag)
                        break
            
        react_lag = np.mean(lags) if len(lags) > 0 else 0 # avg reactivity lag for episode
        data.append((ep, max_dd, inv_std, react_lag))
    
    risk_df = pd.DataFrame(data, columns=["episode_id", "max_dd", "inv_std", "react_lag"]).set_index("episode_id")

    thresh_dd = risk_df["max_dd"].quantile(drawdown_q)
    thresh_std = risk_df["inv_std"].quantile(inv_std_q)
    thresh_lag = risk_df["react_lag"].quantile(lag_q)

    def categorize(row):
        if row["max_dd"] < thresh_dd and row["inv_std"] < thresh_std and row["react_lag"] < thresh_lag:
            return "safe"
        else:
            return "risky"
    
    risk_df["risk_category"] = risk_df.apply(categorize, axis=1)

    iso_forest = IsolationForest(contamination=iforest_contam, random_state=0)
    scores = iso_forest.fit_predict(risk_df[["max_dd", "inv_std", "react_lag"]])

    risk_df["anomaly"] = (scores == -1)
    
    return risk_df

def evaluate_profitability(df):
    """
    assigns episodes to profit categories (low/mid/high) based on profit quantiles
    performs one-sample t-test to check if profit is significantly different from zero

    features used: end_pnl, avg_reward, trade_freq
    1. end_pnl: total profit/loss at end of episode, direct measure of agent performance
    2. avg_reward: average reward per step, normalized measure of performance
    3. trade_freq: number of non-hold trades per episode, distinguishes between few big trades and many small trades

    returns DataFrame with index = episode_id and columns = end_pnl, avg_reward, trade_freq, profit_quantile
    returns t-statistic and p-value from one-sample t-test
    """

    group = df.groupby("episode_id")
    end_pnl = group["pnl"].last().rename("end_pnl")
    avg_reward = group["reward"].mean().rename("avg_reward")
    trade_freq = group["action"].apply(lambda x: np.sum(x != 0)).rename("trade_freq")

    profit_df = pd.concat([end_pnl, avg_reward, trade_freq], axis=1)

    profit_df["profit_quantile"] = pd.qcut(profit_df["end_pnl"], q=2, labels=['low', 'high'])

    t_stat, p_val = ttest_1samp(profit_df["end_pnl"], popmean=0.0)

    return profit_df, t_stat, p_val