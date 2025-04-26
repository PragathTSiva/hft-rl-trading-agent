import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import DBSCAN, SpectralClustering, KMeans, AgglomerativeClustering

def cluster_strategy_rediscovery(df: pd.DataFrame, pca_components: int = 2, dbscan_eps: float = 0.5, dbscan_min_samples: int = 5) -> np.ndarray:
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

def cluster_novel_strategy(df: pd.DataFrame, tsne_components: int = 2, dbscan_eps: float = 0.3, dbscan_min_samples: int = 3) -> np.ndarray:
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
