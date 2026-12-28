<div align="center">

# 🔶 PRISM
### AI Optimizer for a 6G Reconfigurable Intelligent Surface

*144 smart tiles. 4 blocked users. How should each tile turn?*

[![Live App](https://img.shields.io/badge/▶_Live_App-Open_PRISM-d4a22f?style=for-the-badge&labelColor=0a0806)](https://6g-prism-027.streamlit.app/)

![Python](https://img.shields.io/badge/Python-3.12-0a0806?logo=python&logoColor=f7d97c)
![PyTorch](https://img.shields.io/badge/PyTorch-learned_optimiser-ee4c2c?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-3D_app-1d170b?logo=streamlit&logoColor=f7d97c)
![Series](https://img.shields.io/badge/6G_%2B_AI-Project_6_of_8-d4a22f)

**By Deepak**

</div>

---

## ✨ Highlights

| ⚡ AI, 10 steps | 📈 Same steps, tuned classical | 🏔️ Share of the 300-step optimiser | 🎲 Against random tiles |
|:---:|:---:|:---:|:---:|
| **11.46** bit/s/Hz | **+5%** for the AI | **94%** | **2.5×** |

## 💡 The idea

The direct path from the base station is blocked. A wall panel of passive tiles can turn the phase of the reflected wave, so the signal arrives stronger where the users are. The hard part is choosing **144 phases at once** without one user drowning out another.

## 🖥️ Inside the app

| Tab | What you see |
|---|---|
| **Light room** | Draggable 3D scene: tiles turn step by step, AI against classical |
| **Arena** | Every method side by side |
| **Reality check** | 1 to 3 bit hardware and imperfect channel measurements |
| **Truth** | What this project does not claim |

## 🧠 How it works

```mermaid
flowchart LR
    A[📡 Channels] --> B[🔲 Split-surface start]
    B --> C[📐 Gradient of sum rate]
    C --> D[🤖 Small CNN picks<br>each tile's move]
    D -->|repeat 10 times| C
    D --> E[✨ 144 phases]
```

The network is a **learned optimiser**: it does not guess the answer in one shot. It learns how to take better steps.

**Setup:** 3.5 GHz · 12×12 surface · 8 base-station antennas · 4 users · zero-forcing precoder

## 📊 Results
2,000 test scenes · Kaggle T4

| Method | Sum rate (bit/s/Hz) |
|---|:---:|
| Classical optimiser, 300 steps × 3 | **12.16** |
| **AI learned optimiser, 10 steps** | **11.46** |
| Tuned classical optimiser, 10 steps | 10.87 |
| One-shot network | 9.60 |
| Network using positions only | 8.70 |
| Split surface | 4.94 |
| Random tiles | 4.53 |
| No surface | 2.88 |

![Method comparison and convergence](notebooks/overview.png)

### 🔧 Cheap hardware (AI learned optimiser)

| 1 bit per tile | 2 bits | 3 bits |
|:---:|:---:|:---:|
| 8.90 | 10.70 | 11.26 |

### 🌫️ Noisy channel measurements

| Error level | 0 | 0.1 | 0.3 | 1.0 |
|---|:---:|:---:|:---:|:---:|
| AI learned optimiser | 11.46 | 11.04 | 10.38 | 8.99 |
| Network using positions only | 8.70 | 8.70 | 8.70 | 8.70 |

With very noisy measurements, knowing **only where the users are** becomes almost as good.

## ⚠️ Honest limitations

- The lead over a tuned classical optimiser is **modest**, and more classical steps beat the AI.
- Simulation only: one fixed base-station-to-surface channel, ideal tiles, no coupling.
- The precoder assumes it knows the final channel exactly.

## 🚀 Run locally

```bash
git clone https://github.com/D0027/6g-prism.git
cd 6g-prism
pip install -r requirements.txt
streamlit run app.py
```

Tests: `pip install pytest && python -m pytest -q`

## 📁 Project structure

```text
├── app.py          # Streamlit app
├── prism/          # channels, optimiser, networks, 3D scene
├── models/         # trained networks
├── data/           # results from the Kaggle run
├── notebooks/      # training notebook and chart
└── tests/          # model and app tests
```