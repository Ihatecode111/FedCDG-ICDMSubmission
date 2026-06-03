"""
train_federated.py

Implementation of the federated training pipeline for the FedCDG framework.
This script demonstrates the global resilience aggregation and local client training
under severe Non-IID settings (Dirichlet alpha=0.5).

Reference: Section 4.1 (Experimental Setup) and Section 3.2 (System Overview).
"""

import os
import argparse
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch_geometric.nn import SAGEConv
from typing import List, Dict

# Import core modules from our framework
from fedcdg_core import FederatedCommunicationProtocol, DualTierGraphSketch

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


# ==============================================================================
# 1. Base Model Definition (Section 4.1)
# 3-layer GraphSAGE with hidden dimension 128
# ==============================================================================
class LocalGraphSAGE(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        super(LocalGraphSAGE, self).__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.conv3 = SAGEConv(hidden_channels, out_channels)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.conv3(x, edge_index)
        return F.log_softmax(x, dim=1)


# ==============================================================================
# 2. Dirichlet Non-IID Data Partitioning (Section 4.1)
# ==============================================================================
def partition_data_dirichlet(labels: torch.Tensor, num_clients: int, alpha: float) -> List[List[int]]:
    """
    Partitions graph nodes into 'num_clients' clients using a Dirichlet distribution
    to simulate a strictly Non-IID environment.
    """
    num_classes = labels.max().item() + 1
    client_indices = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        class_indices = torch.where(labels == c)[0].numpy()
        np.random.shuffle(class_indices)
        # Dirichlet distribution for class c
        proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
        proportions = np.cumsum(proportions) * len(class_indices)

        splits = np.split(class_indices, proportions.astype(int)[:-1])
        for i in range(num_clients):
            client_indices[i].extend(splits[i].tolist())

    return client_indices


# ==============================================================================
# 3. Federated Training Loop
# ==============================================================================
def train_fedcdg(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Starting FedCDG Training on device: {device}")

    # Initialize Server-side Protocol (Module 3)
    server_protocol = FederatedCommunicationProtocol(eta=args.eta, tau_sec=args.tau_sec)

    # Initialize Global Model
    # Note: In practice, feature dimensions depend on datasets (Elliptic, DGraph-Fin)
    global_model = LocalGraphSAGE(in_channels=args.num_features,
                                  hidden_channels=128,
                                  out_channels=args.num_classes).to(device)

    # Simulate Clients
    clients_models = [LocalGraphSAGE(args.num_features, 128, args.num_classes).to(device)
                      for _ in range(args.num_clients)]

    for round_idx in range(args.global_rounds):
        logging.info(f"--- Global Communication Round {round_idx + 1}/{args.global_rounds} ---")

        client_updates = []

        for client_id in range(args.num_clients):
            # 1. Download global weights
            clients_models[client_id].load_state_dict(global_model.state_dict())

            # 2. Local Training (Optimized via AdamW, lr=1e-3)
            optimizer = AdamW(clients_models[client_id].parameters(), lr=args.lr)
            clients_models[client_id].train()

            # Simulated local training steps...
            # loss.backward() -> optimizer.step()

            # 3. Causal-Spectral Compression for structural updates (Eq. 8)
            # In a real run, delta_E_i represents newly mined structural relations
            simulated_local_updates = [(1, 2), (2, 3)]

            # Client compression
            compressed_updates = server_protocol.client_spectral_compression(
                local_updates=simulated_local_updates,
                G_B={},  # Local causal backbone placeholder
                num_nodes=args.num_nodes
            )

            # 4. Upload to Server
            client_updates.append((client_id, clients_models[client_id].state_dict(), compressed_updates))

        # Server Aggregation & Byzantine Defense
        aggregated_weights = {}
        valid_clients = 0

        for client_id, model_dict, struct_updates in client_updates:
            # Global Sketch Validation (Eq. 9)
            is_benign = server_protocol.server_byzantine_validation(client_id, struct_updates)

            if is_benign:
                valid_clients += 1
                for key in model_dict.keys():
                    if key not in aggregated_weights:
                        aggregated_weights[key] = model_dict[key].clone()
                    else:
                        aggregated_weights[key] += model_dict[key]

        # Average weights for valid clients
        if valid_clients > 0:
            for key in aggregated_weights.keys():
                aggregated_weights[key] = aggregated_weights[key] / valid_clients
            global_model.load_state_dict(aggregated_weights)

    logging.info("Federated Training Completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FedCDG Training Script")
    parser.add_argument('--dataset', type=str, default='elliptic', help="Dataset name")
    parser.add_argument('--num_clients', type=int, default=10, help="Number of clients")
    parser.add_argument('--alpha', type=float, default=0.5, help="Dirichlet concentration")
    parser.add_argument('--global_rounds', type=int, default=100, help="Federated rounds")
    parser.add_argument('--lr', type=float, default=1e-3, help="Learning rate for AdamW")
    parser.add_argument('--eta', type=float, default=0.01, help="Compression sensitivity")
    parser.add_argument('--tau_sec', type=float, default=0.85, help="Security boundary")

    # Placeholders for simulation
    parser.add_argument('--num_features', type=int, default=166)
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--num_nodes', type=int, default=203769)

    args = parser.parse_args()
    train_fedcdg(args)