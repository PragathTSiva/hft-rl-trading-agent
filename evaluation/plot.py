import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from cluster import cluster_strategy_rediscovery, cluster_novel_strategy

def plot_reward_per_episode(log_df):
    """
    plot the reward per episode
    """
    totals = log_df.groupby('episode_id')['reward'].sum()
    plt.figure()
    plt.plot(totals.index, totals.values)
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title('Reward per Episode')
    plt.grid()
    plt.show()

def plot_pnl_over_time(log_df):
    """
    plot the pnl over time
    """
    plt.figure()
    groups = log_df.groupby('episode_id')
    for ep, g in groups:
        plt.plot(g['step_idx'], g['pnl'], label=f'Episode {ep}')
    plt.xlabel('Step Index')
    plt.ylabel('PnL')
    plt.title('PnL Over Time')
    plt.grid()
    plt.legend(loc='lower left')
    plt.show()

def plot_action_frequency(log_df):
    """
    plot the action frequency

    0 - hold
    1 - buy
    2 - sell
    3 - quote
    4 - cancel
    """
    action_map = {
        0: 'hold',
        1: 'buy',
        2: 'sell',
        3: 'quote',
        4: 'cancel'
    }
    action_freq = log_df['action'].value_counts().sort_index()
    plt.figure()
    # plt.bar(action_freq.index.astype(str), action_freq.values)
    plt.bar(action_freq.index.astype(str), action_freq.values, tick_label=[action_map[i] for i in action_freq.index])
    plt.xlabel('Action')
    plt.ylabel('Count')
    plt.title('Action Frequency Distribution')
    plt.show()

def plot_cluster_scatter(emb_df, emb_cols=('emb1', 'emb2'), label_col='cluster'):
    """
    plot the cluster scatter plot
    """
    plt.figure()
    for cluster in emb_df[label_col].unique():
        cluster_data = emb_df[emb_df[label_col] == cluster]
        plt.scatter(cluster_data[emb_cols[0]], cluster_data[emb_cols[1]], label=f'Cluster {cluster}', alpha=0.5)
    plt.xlabel(emb_cols[0])
    plt.ylabel(emb_cols[1])
    plt.title('Cluster Scatter Plot')
    plt.colorbar(label='Cluster Label')
    plt.show()

def plot_inventory(log_df):
    plt.figure()
    for ep, g in log_df.groupby('episode_id'):
        plt.plot(g['step_idx'], g['inventory'], label=f'Episode {ep}')
    plt.xlabel('Step Index')
    plt.ylabel('Inventory')
    plt.title('Inventory Over Time')
    plt.grid()
    plt.legend(loc='lower left')
    plt.show()

if __name__ == "__main__":
    # Load the log file
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    log_file = os.path.join(BASE_DIR, 'mock_training_log.csv')
    log_df = pd.read_csv(log_file)
    # plot_reward_per_episode(log_df)
    # plot_pnl_over_time(log_df)
    # plot_action_frequency(log_df)

    labels = cluster_strategy_rediscovery(log_df)

    feat_cols = [c for c in log_df.columns if c.startswith("hidden_state_")]
    feat_cols += ["step_idx", "inventory", "spread", "volume_imbalance"]
    X = log_df[feat_cols].fillna(0).values
    X = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=0)
    Xr = pca.fit_transform(X)

    emb_df = pd.DataFrame(Xr, columns=["emb1", "emb2"])
    emb_df["cluster"] = labels

    # plot_cluster_scatter(emb_df)

    plot_inventory(log_df)