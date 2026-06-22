# FedCM

This repository contains the implementation of the FedCM algorithm as described in "FedCM: Client Clustering and Migration in Federated Learning via Gradient Path Similarity and Update Direction Deviation".

## Overview

FedCM is an adaptive clustered federated learning framework designed to handle statistical heterogeneity and data distribution drift. The framework is built on three main components:
1. A gradient-path-based similarity metric to accurately capture inherent correlations among clients.
2. A graph-based adaptive cluster discovery algorithm to automatically group clients without requiring hyperparameter tuning for the number of clusters.
3. A dynamic migration strategy that monitors update angle deviations to detect data drift and reassign clients to more appropriate clusters.

## Algorithm Steps

The FedCM algorithm consists of three key phases:

### Phase 1: Warmup and Gradient Path Construction
1. The server initializes a global base model and distributes it to all participating clients.
2. Clients perform local warmup training for a set number of rounds.
3. During local training, clients record the parameter changes of their personalized layer (the final classification layer) at each local epoch.
4. The differences between the parameters before and after each iteration are stacked to form a gradient path matrix for each client.

### Phase 2: Client Clustering
1. The server collects the gradient path matrices from all clients.
2. It computes the "Gradient Path Similarity" between every pair of clients using the flattened cosine similarity of their gradient path matrices.
3. An undirected graph is constructed where clients are nodes, and edge weights represent the similarities between them.
4. The Louvain community detection algorithm is applied to the graph to partition the clients into clusters adaptively, maximizing modularity without pre-defining the number of clusters.

### Phase 3: Main Federated Training and Migration
1. In each global round, selected clients download the current model of their assigned cluster and perform local training.
2. Clients calculate their update direction by taking the normalized difference of their personalized layer parameters before and after the local training round.
3. The server computes a global average update direction for each cluster, which is the normalized weighted average of the update directions of the clients participating in that round from that cluster.
4. To detect data drift, the server calculates the cosine similarity between each client's individual update direction and the average update direction of its assigned cluster.
5. If the similarity falls below a predefined migration threshold, the client is flagged as an outlier experiencing data drift.
6. The outlier client is migrated to the cluster whose average update direction exhibits the highest similarity to the client's update direction.

## Requirements

Install the dependencies via:
pip install -r requirements.txt

## Execution

You can run experiments using the provided `main.py` script or run the automated tier-based experiments via `run_experiments.py`.
