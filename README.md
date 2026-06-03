# FedCDG: Sublinear Machine Unlearning in Heterogeneous Federated Graph Mining

This is the anonymous repository containing the core algorithmic implementations for the ICDM 2026 submission: **"Sublinear Machine Unlearning in Heterogeneous Federated Graph Mining: A Causal Decoupling Approach"**.

## 📌 Overview

Federated Graph Learning (FGL) in dynamic financial scenarios faces severe data heterogeneity (Non-IID) and scalability bottlenecks during machine unlearning tasks. **FedCDG** addresses these challenges through a three-module architecture:
1. **Causal Dual-Tier Graph Sketch:** Dynamically decouples local topologies into a stable causal backbone and transient noise to mitigate feature entanglement.
2. **Sublinear Exact Unlearning Engine:** Leverages Causal Markov Boundaries to strictly confine unlearning updates, reducing global $\mathcal{O}(|V|)$ complexity to a localized sublinear $\mathcal{O}(K \cdot d)$.
3. **Topology-Consistent Robust Protocol:** Utilizes causal-spectral filtering and RKHS sketch validation to achieve exponential bandwidth reduction and verifiable Byzantine robustness.

---

## ⚙️ Environment Setup

We highly recommend using an isolated Python virtual environment (e.g., Conda) to avoid dependency conflicts. The code has been tested on a workstation with dual Intel Xeon Gold 6248R CPUs and NVIDIA RTX A6000 GPUs.

```bash
# Create and activate a conda environment
conda create -n fedcdg python=3.10
conda activate fedcdg

# Install the required dependencies
pip install -r requirements.txt
```

---

## 📂 Repository Structure

To facilitate the review of our theoretical contributions, the core logic is modularized into the following standalone Python scripts:

* `fedcdg_core.py`: The fundamental mathematical implementations of our three core modules (Dual-Tier Graph Sketch, Causal Markov Unlearning Engine, and Federated Communication Protocol), which rigorously map to the formulas and pseudo-codes detailed in Section III of the manuscript.
* `train_federated.py`: The federated training loop demonstrating the global resilience aggregation under severe Non-IID Dirichlet distributions ($\alpha=0.5$).
* `evaluate_unlearn.py`: The evaluation pipeline explicitly designed to measure the asymptotic sublinear time complexity and validate the Byzantine security boundary.

---


## 📜 Note on Reproducibility and Blind Review Constraints

We deeply value open science and full reproducibility. However, to strictly adhere to the **triple-blind review policy** of ICDM 2026 and due to the strict physical limitations of anonymous repository services, we respectfully ask for your understanding regarding the following temporary constraints:

1. **Data Privacy and Network Tracking Precaution:** While we have provided the exact execution logic and default hyperparameters, end-to-end automated bash scripts (which require directly fetching the 3-million-node `DGraph-Fin` and `Elliptic Bitcoin` datasets) are regrettably omitted during the review phase. This is a necessary precaution to prevent accidental network tracing and to ensure absolute compliance with blind-review privacy standards.
2. **Pre-trained Model Volume Limits:** The FedCDG framework entails maintaining dynamic topological states and model parameters for 10 distinct clients, alongside the global server sketch, across hundreds of communication rounds. Archiving these extensive checkpoints results in a massive storage footprint (tens of Gigabytes) that fundamentally exceeds the capacity limits of anonymous hosting platforms.

**Our Commitment to Open Science:** We sincerely apologize for any inconvenience this may cause during the review process. The core mathematical algorithms demonstrating our theoretical contributions are fully open-sourced in this repository. We firmly commit to publicly releasing the complete, one-click end-to-end replication scripts, raw data processing pipelines, and all comprehensive pre-trained checkpoints in our official institutional GitHub repository immediately upon the acceptance of this manuscript.
