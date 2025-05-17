import torch
import torch.nn as nn
import pydotplus
import networkx as nx
import numpy as np
import random
import imageio
from torchviz import make_dot
import plotly.graph_objects as go
from collections import namedtuple, defaultdict

from environment.lob_env import LOBEnv
from agent.policy import TradingLSTMPolicy

env = LOBEnv(features_csv="./data/splits/AAPL_20250407_train.csv")
policy = TradingLSTMPolicy(
    observation_space = env.observation_space,
    action_space = env.action_space,
    lr_schedule = lambda _: 1e-3,
    lstm_hidden_size = 64,
    feature_extractor_dim = 128,
).cpu()

# forward pass
obs_dim = env.observation_space.shape[0]
dummy = torch.zeros((1,1,obs_dim))
lstm_mod = next(m for m in policy.modules() if isinstance(m, nn.LSTM))
n_layers, h_size = lstm_mod.num_layers, lstm_mod.hidden_size
h0 = torch.zeros(n_layers,1,h_size); c0 = torch.zeros(n_layers,1,h_size)
LSTMStates = namedtuple("LSTMStates", ["pi","vf"])
states = LSTMStates(pi=(h0,c0), vf=(h0.clone(),c0.clone()))
episode_starts = torch.zeros(1, dtype=torch.bool)

_, values, log_prob, _ = policy.forward(dummy, states, episode_starts)
combined = (values + log_prob).sum()

dot    = make_dot(combined, params=dict(policy.named_parameters()))
p_dot  = pydotplus.graph_from_dot_data(dot.source)
G      = nx.nx_pydot.from_pydot(p_dot)

pos = nx.spring_layout(G, dim=3, seed=42)

edge_x, edge_y, edge_z = [], [], []
for u,v in G.edges():
    x0,y0,z0 = pos[u]; x1,y1,z1 = pos[v]
    edge_x += [x0,x1,None]
    edge_y += [y0,y1,None]
    edge_z += [z0,z1,None]

raw_labels = nx.get_node_attributes(G,'label')
labels = {nid: raw_labels[nid].strip('"') for nid in raw_labels}

# using RecurrentActorCriticPolicy
# lstm_actor - nn.LSTM module that processes sequence of feature vecs to produce hidden state embedding for the actor
# lstm_critic - nn.LSTM module that processes sequence of feature vecs to produce hidden state embedding for the critic
# need two LSTM modules because SB3's recurrent policy uses two separate LSTMs for actor and critic, resulting in two parallel LSTM modules with their own hidden states
# policy_net - nn.Sequential MLP module that takes the actor's hidden state and produces action probabilities (probability distribution over actions)
# value_net - nn.Sequential MLP module that takes the critic's hidden state and produces a single scalar that is the agent's estimate of the value of the cumulative reward for the current state

def get_group(lbl):
    if lbl.startswith("lstm_actor"): return "lstm_actor"
    if lbl.startswith("lstm_critic"): return "lstm_critic"
    if lbl.startswith("mlp_extractor.policy_net"): return "policy_net"
    if lbl.startswith("mlp_extractor.value_net"): return "value_net"
    if lbl.startswith("mlp_extractor"): return "mlp_extractor"
    if lbl.startswith("features_extractor"): return "features_extractor"
    if lbl == "<policy>": return "root_policy"
    return "internal_op"

color_map = {
    "lstm_actor":"red",
    "lstm_critic":"green",
    "policy_net":"cyan",
    "value_net":"orange",
    "mlp_extractor":"gold",
    "features_extractor":"magenta",
    "root_policy":"white",
    "internal_op":"gray",
}

buckets = {}
for nid in G.nodes():
    grp = get_group(labels.get(nid,""))
    buckets.setdefault(grp, []).append(nid)

# random gray nodes for labeling, no two nodes with same label
gray_nodes = buckets.get("internal_op", [])

label_to_nodes = defaultdict(list)
for node in gray_nodes:
    lbl = labels[node]
    label_to_nodes[lbl].append(node)

unique_labels = list(label_to_nodes.keys())
selected_labels = random.sample(unique_labels, min(7, len(unique_labels)))
annotate = [ random.choice(label_to_nodes[lbl]) for lbl in selected_labels ]

edge_trace = go.Scatter3d(
    x=edge_x, y=edge_y, z=edge_z,
    mode='lines',
    line=dict(color='lightgray', width=1),
    hoverinfo='none',
    showlegend=False,
    name=''
)

node_traces = []
for grp, nids in buckets.items():
    xs = [pos[n][0] for n in nids]
    ys = [pos[n][1] for n in nids]
    zs = [pos[n][2] for n in nids]
    txt = [labels[n] if n in annotate else "" for n in nids]

    node_traces.append(go.Scatter3d(
        x=xs, y=ys, z=zs, mode='markers',
        marker=dict(size=7, color=color_map[grp], opacity=0.3),
        hoverinfo='none', showlegend=False
    ))

    node_traces.append(go.Scatter3d(
        x=xs, y=ys, z=zs, mode='markers',
        marker=dict(size=8, color=color_map[grp], opacity=0.1),
        hoverinfo='none', showlegend=False
    ))

    node_traces.append(go.Scatter3d(
        x=xs, y=ys, z=zs,
        mode='markers+text',
        # marker=dict(size=6, color=color_map[grp], line=dict(width=1, color='black')),
        marker=dict(size=5, color=color_map[grp]),
        text=txt,
        textposition='top center',
        textfont=dict(color='white'),
        hoverinfo='text',
        name=grp
    ))

# render rotating gif
images = []
for angle in np.linspace(0, 360, 180):
    camera = dict(eye=dict(
        x=2.4*np.cos(np.radians(angle)),
        y=2.4*np.sin(np.radians(angle)),
        z=0.9
    ))
    fig = go.Figure(data=[edge_trace] + node_traces)
    fig.update_layout(
        scene_camera=camera,
        scene=dict(
            domain=dict(x=[0, 1], y=[0, 1]),
            bgcolor='black',
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False)
        ),
        paper_bgcolor='black',
        showlegend=True,
        legend=dict(
            bgcolor='rgba(0,0,0,0)',
            bordercolor='rgba(0,0,0,0)',
            font=dict(color='white')
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        width=600, height=600
    )

    img = fig.to_image(format="png")
    images.append(imageio.imread(img))

out_gif = "trading_lstm_architecture.gif"
imageio.mimsave(out_gif, images, fps=24, loop=0)
print(f"→ GIF saved to {out_gif}")