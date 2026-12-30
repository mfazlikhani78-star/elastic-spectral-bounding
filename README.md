# Elastic Spectral Bounding (ESB) for Continual Reinforcement Learning

Official implementation of **"Elastic Spectral Bounding: Preserving Plasticity in Continual Reinforcement Learning via Exact Proximal Conditioning"**.

<p align="center">
  <img src="assets/esb_method_overview_final.png" alt="ESB Overview" width="100%"/>
</p>

## Overview

Unconstrained continual deep reinforcement learning suffers from a **two-sided spectral pathology** in hidden linear layers: dominant singular values expand unboundedly ($\sigma_1 \gg 1$), amplifying gradient norms, while trailing singular values collapse toward zero ($\sigma_r \to 0$), destroying representational rank.

**Elastic Spectral Bounding (ESB)** resolves both failure modes via a lightweight, algorithm-agnostic proximal SVD operator with a zero-interference spectral deadzone $[s_{\min}, s_{\max}]$:

$$\sigma_i^{\text{new}} = (1 - \alpha)\,\sigma_i + \alpha\,\mathrm{clip}(\sigma_i, s_{\min}, s_{\max}), \quad W^{\text{new}} = U\,\mathrm{diag}(\sigma^{\text{new}})\,V^\top$$

### Key Properties
- **Two-Sided Conditioning:** Jointly bounds $\sigma_{\max}$ and prevents $\sigma_{\min} \to 0$, maintaining $\kappa(W) \approx 4.45$ (vs. $>10^3$ in LayerNorm, L2-Init, and ReDo).
- **Zero-Interference Deadzone:** Leaves well-conditioned singular values inside $[s_{\min}, s_{\max}]$ completely untouched.
- **Singular Vector Preservation:** Retains the exact learned singular-vector bases $(U, V)$ at each proximal step.
- **Algorithm-Agnostic & Fast:** Plugs into SAC and PPO without modifying RL losses or Adam moments ($<2\%$ CPU overhead).

## Installation

```bash
git clone [https://github.com/mfazlikhani78-star/elastic-spectral-bounding.git](https://github.com/mfazlikhani78-star/elastic-spectral-bounding.git)
cd elastic-spectral-bounding
pip install -r requirements.txt
