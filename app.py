"""PRISM: AI optimiser for a reconfigurable intelligent surface. Author: Deepak"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch

from prism import engine as E
from prism.scene import scene_html

ROOT = Path(__file__).parent
RES = json.loads((ROOT / "data" / "results.json").read_text())
T = {r["method"]: r for r in RES["test"]}
AI, CL, TOP, LR = "learned optimiser (10 steps)", "tuned optimiser (10 steps)", "optimiser (300 steps x 3)", RES["steps_to_95"]["tuned_lr"]
GOLD = ["#ffd76a", "#ff8a5c", "#7fe3c4", "#b9a2ff"]

st.set_page_config(page_title="PRISM | smart surface", page_icon="🔶", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@700;900&family=Manrope:wght@400;600&display=swap');
.stApp{background:radial-gradient(900px 480px at 50% -12%,#8a6a1f55,transparent),radial-gradient(600px 500px at 100% 60%,#7a2e1a33,transparent),#0a0806;font-family:Manrope,sans-serif}
.logo{text-align:center;font:900 clamp(2.8rem,12vw,6.5rem)/1 Cinzel,serif;letter-spacing:.12em;background:linear-gradient(105deg,#8a6a1f 20%,#fff3c4 45%,#d4a22f 60%,#8a6a1f 85%);background-size:250%;-webkit-background-clip:text;color:transparent;animation:shine 6s linear infinite}
@keyframes shine{from{background-position:100%}to{background-position:-60%}}
.tag{text-align:center;color:#c9b98e;margin-bottom:10px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:14px 0}
.card{text-align:center;border-radius:18px;padding:16px;border:1px solid #d4af3744;background:linear-gradient(170deg,#1d170bdd,#0d0a06dd);animation:up .7s both;transition:.3s}
.card:hover{transform:translateY(-5px);border-color:#f7e3a1;box-shadow:0 10px 34px #d4af3740}
.card b{display:block;font:700 1.9rem Cinzel,serif;color:#f7d97c}.card span{font-size:.8rem;color:#b9a87c}
@keyframes up{from{opacity:0;transform:translateY(16px)}}
[data-baseweb="tab-list"]{justify-content:center;flex-wrap:wrap;gap:8px}button[data-baseweb="tab"]{border:1px solid #d4af3755;border-radius:30px;padding:4px 18px}
@media(prefers-reduced-motion:reduce){.logo,.card{animation:none}}
</style>""", unsafe_allow_html=True)


def cards(items):
    st.markdown('<div class="cards">' + "".join(f'<div class="card"><b>{v}</b><span>{k}</span></div>' for v, k in items) + "</div>", unsafe_allow_html=True)


def show(fig, h=400):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=h,
                      margin=dict(l=0, r=0, t=30, b=0), legend=dict(orientation="h", y=-.25, title=None))
    st.plotly_chart(fig, config={"displayModeBar": False}, theme=None)


@st.cache_resource
def nets():
    torch.set_num_threads(2)
    out = []
    for cls, name in [(E.LearnedOpt, "learned_opt"), (E.CsiNet, "csi_net"), (E.PosNet, "pos_net")]:
        m = cls()
        m.load_state_dict(torch.load(ROOT / "models" / f"{name}.pt", map_location="cpu", weights_only=True))
        out.append(m.eval())
    return out


@st.cache_data(max_entries=24, show_spinner="Turning the tiles…")
def solve(seed, err):
    lopt, csi, posn = nets()
    true = E.users(1, seed)
    noise = E.cn(*true["h"].shape) * true["h"].abs().pow(2).mean(-1, keepdim=True).sqrt() * err ** 0.5
    seen = dict(true, h=true["h"] + noise)

    def state(theta):
        with torch.no_grad():
            u = E.user_rates(E.effective(true, theta))[0]
        return dict(t=[round(v, 3) for v in theta[0].tolist()], u=[round(v, 3) for v in u.tolist()], r=float(u.sum()))

    with torch.no_grad():
        ai = [state(x) for x in lopt(seen, keep=True)]
        one = state(csi(seen))["r"]
        pos = state(posn(seen))["r"]
    t = E.split_surface(seen).clone().requires_grad_(True)
    opt = torch.optim.Adam([t], lr=LR)
    cl = [state(t.detach().clone())]
    for _ in range(10):
        opt.zero_grad()
        (-E.rate(seen, t).sum()).backward()
        opt.step()
        cl.append(state(t.detach().clone()))
    top = state(E.optimise(seen, E.split_surface(seen), 300))["r"]
    users = [[(p[0] - 45) * 0.7, (p[1] + 4) * 0.6 - 1.5] for p in true["pos"][0].tolist()]
    return dict(ai=ai, cl=cl, top=top, u=users), one, pos


st.markdown('<div class="logo">PRISM</div><div class="tag">A wall of 144 smart tiles bends the signal around a blockage · AI chooses how each one turns · by <b>Deepak</b></div>', unsafe_allow_html=True)
cards([(f"{T[AI]['sum_rate']:.2f}", "AI, 10 steps (bit/s/Hz)"), (f"+{T[AI]['sum_rate'] - T[CL]['sum_rate']:.2f}", "over a tuned classical optimiser, same steps"),
       (f"{100 * T[AI]['sum_rate'] / T[TOP]['sum_rate']:.0f}%", "of the slow 300-step optimiser"), (f"{T[AI]['sum_rate'] / T['random phases']['sum_rate']:.1f}×", "random tile settings")])
room, arena, reality, truth = st.tabs(["Light room", "Arena", "Reality check", "Truth"])

with room:
    a, b = st.columns(2)
    seed = a.number_input("Where the 4 users stand (seed)", 0, 999999, 11)
    err = b.select_slider("Channel measurement error", [0.0, 0.03, 0.1, 0.3, 1.0], 0.0)
    data, one, pos = solve(int(seed), float(err))
    st.iframe(scene_html(data), height=680)
    cards([(f"{data['ai'][-1]['r']:.2f}", "AI, this scene"), (f"{data['cl'][-1]['r']:.2f}", "classical, this scene"),
           (f"{one:.2f}", "one-shot network"), (f"{pos:.2f}", "positions only, no channel data")])
    st.caption("Rates and tile phases are computed live. The room layout and light beams are an illustration, not ray tracing. One scene can favour either method.")

with arena:
    df = pd.DataFrame(RES["test"]).sort_values("sum_rate")
    show(px.bar(df, x="sum_rate", y="method", orientation="h", color="sum_rate", color_continuous_scale=["#4a2f10", "#d4a22f", "#fff3c4"]), 430)
    st.dataframe(df.iloc[::-1], hide_index=True)

with reality:
    st.subheader("Cheap hardware: only 1 to 3 bits per tile")
    show(px.bar(pd.read_csv(ROOT / "data" / "quantisation.csv"), x="bits", y="sum_rate", color="method", barmode="group", color_discrete_sequence=GOLD), 340)
    st.subheader("Imperfect channel measurements")
    d = pd.read_csv(ROOT / "data" / "csi_error.csv")
    d["channel error"] = d.nmse.astype(str)
    show(px.line(d, x="channel error", y="sum_rate", color="method", markers=True, color_discrete_sequence=GOLD), 360)

with truth:
    ms = RES["timing"]
    st.markdown(f"""### What this does not claim
- The AI's lead over a tuned classical optimiser is **modest**: +{T[AI]['sum_rate'] - T[CL]['sum_rate']:.2f} bit/s/Hz at 10 steps. With many more steps the classical method wins.
- The learned optimiser took {ms['learned_10_steps_ms']:.0f} ms against {ms['optimiser_ms']:.0f} ms for 300 steps × 3 restarts. That is not a like-for-like comparison, and the 10-step classical run was not timed.
- The one-shot network gives the weakest user less ({T['CSI network']['worst_user_rate']:.2f}).
- Simulation only: one fixed base-station-to-surface channel, ideal tiles, no coupling, and a precoder that knows the final channel.""")
