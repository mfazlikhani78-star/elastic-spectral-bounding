# Elastic Spectral Bounding (ESB)

**Elastic Spectral Bounding: Preserving Plasticity in Continual Reinforcement Learning via Exact Proximal Conditioning**  
*Mohammad Fazlikhani — Iran University of Science and Technology (IUST)*  
[![ORCID](https://img.shields.io/badge/ORCID-0009--0001--2452--6053-A6CE39?logo=orcid)](https://orcid.org/0009-0001-2452-6053)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25854747.svg)](https://doi.org/10.5281/zenodo.25854747)
---

## Overview

Unconstrained continual reinforcement learning (CRL) suffers from a **two-sided weight-space spectral pathology**: dominant singular values grow unboundedly ($\sigma_1 \gg 1$), destabilizing gradients and bootstrapping, while trailing singular values collapse toward zero ($\sigma_r \to 0$), destroying representational rank.

**Elastic Spectral Bounding (ESB)** is a lightweight, algorithm-agnostic proximal operator applied periodically to hidden linear layers (output heads excluded). It defines a zero-interference spectral deadzone $[s_{\min}, s_{\max}]$ and admits an exact closed-form global proximal solution via thin SVD:

$$\sigma_i^{\text{new}} = (1 - \alpha)\sigma_i + \alpha\,\text{clip}(\sigma_i, s_{\min}, s_{\max}), \qquad W^{\text{new}} = U\,\text{diag}(\sigma^{\text{new}})\,V^\top$$

* **Zero-interference deadzone:** Healthy singular values inside $[s_{\min}, s_{\max}]$ remain untouched.
* **Direction-preserving:** Retains learned singular vectors $(U, V)$ and stays decoupled from Adam optimizer moments.
* **Negligible overhead:** $<1\%$ CPU wall-clock overhead on standard MLP backbones (`[128, 128]`).

![ESB Method Overview](assets/esb_method_overview_final.png)

---

## Main Results (`HalfCheetah-v4`, Orthogonal Observation Shifts, 5 Seeds)

### 1. Continual High-UTD SAC (8 Tasks × 15,000 Steps, UTD = 2)

| Method | Overall Return (Mean ± SE) | Last-3 Return (Tasks 6–8) | Effective Rank (Avg / Task 8) | Post-Switch Dormant (%) | Mean Cond ($\kappa$) | Avg Task Time (vs. LN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Standard SAC | 125.2 ± 50.4 | 65.7 ± 59.2 | 30.1 / 29.2 | 11.04% | 2757.07 | 368.2s (—) |
| SAC + LayerNorm | 539.0 ± 112.9 | 361.8 ± 97.8 | 43.2 / 38.5 | 1.81% | 1916.12 | 420.5s (+0.00%) |
| SAC + LN + L2-Init | **751.0 ± 71.0** | 602.6 ± 72.1 | 43.2 / 41.3 | 1.79% | 1522.04 | 423.8s (+0.78%) |
| SAC + LN + ReDo | 582.9 ± 78.6 | 678.8 ± 212.9 | 46.3 / 41.5 | 2.19% | 1156.48 | 422.1s (+0.39%) |
| **SAC + LN + ESB** ($s_{\min}=0.5, \alpha=0.2$) | 652.7 ± 59.4 | 295.2 ± 139.8 | 50.5 / **52.3** | **0.88%** | **4.45** | **421.3s (+0.20%)** |
| **SAC + LN + ESB-Soft** ($s_{\min}=0.2, \alpha=0.1$) | 746.9 ± 51.0 | **741.0 ± 133.6** | **50.6** / 46.8 | 1.03% | 10.89 | 423.6s (+0.74%) |

![SAC Benchmark & Ablation](assets/esb_sac_benchmark_ablation.png)

### 2. Continual On-Policy PPO (10 Tasks × 40,000 Steps)

| Method | Overall Return (Mean ± SE) | Last-3 Return (Tasks 8–10) | Effective Rank (Avg / Task 10) | Post-Switch Dormant (%) | Mean Cond ($\kappa$) | Avg Task Time (vs. LN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Standard PPO | 16.2 ± 13.1 | 38.1 ± 58.9 | 37.1 / 32.9 | 4.08% | 32.25 | 61.9s (—) |
| PPO + LayerNorm | 222.3 ± 54.3 | 420.6 ± 136.5 | 48.3 / 48.3 | 2.99% | 868.63 | 71.0s (+0.00%) |
| PPO + LN + L2-Init | 206.8 ± 45.2 | 305.1 ± 43.8 | 54.1 / 48.2 | 2.00% | 146.87 | 70.4s (-0.90%) |
| PPO + LN + ReDo | 234.7 ± 45.6 | **447.8 ± 101.2** | 45.0 / 26.2 | 4.90% | 946.93 | 72.8s (+2.55%) |
| **PPO + LN + ESB (Ours)** | **259.9 ± 86.2** | 363.8 ± 153.7 | **65.4 / 66.5** | **0.73%** | **6.05** | **71.4s (+0.59%)** |

![PPO Benchmark](assets/esb_ppo_benchmark.png)

---

## Quick Start

```bash
pip install -r requirements.txt
