# Second-Life Battery State of Health (SOH) Estimation using CatBoost & TabPFN

A comparative machine learning study evaluating **CatBoost** and **TabPFN** (Tabular Prior-data Fitted Network) against a **Bagged Gaussian Process Regression (GPR)** benchmark to rapidly and non-invasively estimate the State of Health (SOH) of retired lithium-ion EV batteries across different chemistries (NMC and LFP).

---

##  Project Overview

Retired electric vehicle (EV) batteries still retain ~80% of their original capacity and can be repurposed for second-life applications like stationary grid storage. However, safe reuse requires fast, accurate SOH screening without time-consuming full discharge tests. 

Following the methodology of *Takahashi et al. (2023)* , this project:
1. Parses multi-gigabyte raw battery cycling data (including nested MATLAB HDF5 `-v7.3` `.mat` archives).
2. Extracts **7 non-invasive statistical voltage features** (`V_mean`, `V_median`, `V_sum`, `V_std`, `V_var`, `V_kurt`, `V_iqr`) from constant-current charging data.
3. Applies **start-of-life feature shifting** per cell to normalize initial cell-to-cell variations and removes all capacity/ID columns to prevent data leakage.
4. Benchmarks **CatBoostRegressor** and **TabPFNRegressor** on a reproducible 70/30 train–test split (`random_state=42`).

---

## Key Results

**TabPFN achieved the lowest error across both battery chemistries**, outperforming both CatBoost and the Bagged GPR baseline—even when trained on a 10% subset (8,000 rows) of the large LFP dataset.

| Dataset (Chemistry) | Model | Train / Test Split | RMSPE (%) | MPE (%) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Oxford (NMC)** | Bagged GPR *(Baseline)* | 70% / 30% | 0.3384 *(median)* | 0.2860 *(median)* |
| **Oxford (NMC)** | CatBoost Regressor | 70% / 30% | 0.4166 | 0.3023 |
| **Oxford (NMC)** | **TabPFN Regressor** | 70% / 30% | **0.2115** | **0.1097** |
| **Attia/Severson (LFP)** | Bagged GPR *(Baseline)* | — | < 1.4800 | < 1.2900 |
| **Attia/Severson (LFP)** | CatBoost Regressor | 80,281 / 34,407 | 1.0699 | 0.6822 |
| **Attia/Severson (LFP)** | **TabPFN Regressor** | 8,000 / 34,407 | **0.8202** | **0.4546** |

### Key Takeaways
* **Accuracy:** TabPFN reduced RMSPE by **49.2%** on Oxford NMC and **23.3%** on Attia/Severson LFP compared to CatBoost [0.1.43].
* **Data Efficiency:** On the 114,688-row LFP dataset, TabPFN required only **8,000 training rows** (in-context learning without hyperparameter tuning) to beat CatBoost trained on all 80,281 rows [0.1.5, 0.1.19, 0.1.43].
* **Chemistry Insights:** LFP cells exhibit higher prediction errors than NMC cells due to LFP's flat voltage plateau and varied fast-charging protocols [0.1.13, 0.1.44].

---

## 🛠️ Tech Stack & Libraries

* **Language:** Python 3 [0.1.39]
* **Data Processing:** `numpy`, `pandas`, `h5py` (HDF5 v7.3 `.mat` parsing), `scipy` [0.1.35, 0.1.39]
* **Machine Learning:** `catboost`, `tabpfn`, `scikit-learn` [0.1.39]
* **Visualization:** `matplotlib` [0.1.39]

---

## 📂 Repository Structure

```text
├── catboost_soh_estimation.py   # Data loading, leakage-safe preprocessing, and CatBoost training/evaluation
├── tabpfn_soh_estimation.py     # TabPFN in-context inference, LFP subsampling (8k rows), and metric evaluation
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
