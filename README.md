This repository contains the code and data used in the paper 
"Systemic Risk in Decentralized Finance Networks" (under review).

We construct rolling correlation networks of DeFi protocol categories, develop network-based DeFi Correlation Fragility Indicator (CFI), and study node-level Risk Contribution Score (RCS) via counterfactual attack tests.

The repository enables full replication of all empirical results reported in the paper, including network construction, systemic risk index estimation, and robustness analyses.

# Repository Structure
.
├── data/                                   # Input data 

│   ├── tvl/

├── code/                                   # Core source code

│   ├── correlation_network_construction/

│   ├── data_fetch_preprocessing/

│   ├── network_metrics/

│   ├── node_metrics/

│   ├── plot/

│   └── robustness_analysis/

├── results/                                # Generated outputs (figures & tables)

│   ├── figures/

│   └── tables/

├── environment.yml                         # Conda environment

└── README.md

---

# Environment

All code is written in *Python (>=3.9)*.

Key dependencies include:
- numpy  
- pandas  
- scipy  
- scikit-learn  
- networkx  
- matplotlib  

The code has been tested under a standard scientific Python environment.
Package versions can be installed via `pip` or `conda` as needed.

---

# Replication Workflow

The empirical analysis follows a modular workflow:

1. *Network Construction*  
   Rolling correlation networks are constructed from TVL data.

2. *DeFi Correlation Fragility Indicator (CFI),*  
   Network metrics are computed and aggregated into a systemic risk indicator (SRI).

3. *Node-level  Risk Contribution Score (RCS)*  
   Counterfactual attack tests quantify the systemic importance of protocol types.

4. *Robustness Analysis*  
   Alternative network specifications and parameter choices are evaluated.

Each step is implemented in the corresponding subdirectory of the `code/` folder.
Running the main scripts in sequence reproduces all figures and tables in the paper.

---

# Data

The repository includes almost all raw data fetched in DeFiLlama required to reproduce the results reported in the paper.

---

# Anonymous Repository for Peer Review

This repository is prepared for *anonymous peer review*.

- No identifying information about the authors is included.
- Commit history and documentation are anonymized.

If the paper is accepted, a final version of the repository with extended documentation may be released.

---

# License

All rights reserved during the review process.
