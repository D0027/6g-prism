<div align="center">

# 🔶 PRISM
### AI Optimizer for a 6G Reconfigurable Intelligent Surface
*144 smart tiles. 4 blocked users. How should each tile turn?*

Project 6 of 8 · by **Deepak**
</div>

## Results (2,000 test scenes, Kaggle T4)
| Method | Sum rate (bit/s/Hz) |
|---|:---:|
| Classical optimiser, 300 steps × 3 | 12.16 |
| **AI learned optimiser, 10 steps** | **11.46** |
| Tuned classical optimiser, 10 steps | 10.87 |
| One-shot network | 9.60 |
| Network using positions only | 8.70 |
| Random tiles | 4.53 |
| No surface | 2.88 |

```mermaid
flowchart LR
    A[Channels] --> B[Split-surface start] --> C[Gradient] --> D[Small CNN picks each tile's move] --> E[144 phases]
    D -. repeat 10 times .-> C
```

## Honest limitations
- The lead over a tuned classical optimiser is modest, and more classical steps beat the AI.
- Simulation only: fixed base-station-to-surface channel, ideal tiles, no coupling.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
pip install pytest && python -m pytest -q
```
