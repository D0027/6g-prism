"""RIS channels, rates, optimisers and networks, copied from the Kaggle notebook. Author: Deepak"""
import math
from pathlib import Path
import numpy as np
import torch, torch.nn as nn

CFG = {'M': 8, 'K': 4, 'SIDE': 12, 'P_DBM': 30.0, 'BW': 10000000.0, 'NF': 7.0, 'FC': 3500000000.0, 'BLOCK_DB': 30.0, 'BS': [0.0, 0.0, 10.0], 'RIS': [40.0, 10.0, 6.0], 'AREA': [32.0, 58.0, -12.0, 4.0], 'K_BR': 10.0, 'K_RU': 3.0, 'STEPS': 6000, 'BATCH': 512, 'L_STEPS': 5000, 'L_BATCH': 128, 'T': 10, 'TEST': 2000, 'ITERS': 300, 'RESTARTS': 3}
M, K, SIDE = CFG["M"], CFG["K"], CFG["SIDE"]; N = SIDE*SIDE
DEVICE = "cpu"
NOISE_DBM = -174 + 10*math.log10(CFG["BW"]) + CFG["NF"]
SCALE_C, SCALE_D = [2.5515917513985187e-05, 0.5570871829986572]
ix = torch.arange(SIDE).repeat(SIDE).float(); iz = torch.arange(SIDE).repeat_interleave(SIDE).float()
BSp = torch.tensor(CFG["BS"]); RISp = torch.tensor(CFG["RIS"])
_demo = np.load(Path(__file__).parents[1]/"data"/"demo.npz")    # the exact channel G used in training
G = torch.from_numpy(_demo["G"]); u1 = torch.from_numpy(_demo["u1"])

def beta(d, alpha, extra=0.0):                       # path gain (linear), 1 m reference = free space
    c0 = 20*math.log10(3e8/CFG["FC"]/(4*math.pi))
    return 10**((c0 - extra)/10) * d**(-alpha)

def cn(*shape): return torch.complex(torch.randn(*shape, device=DEVICE), torch.randn(*shape, device=DEVICE))/math.sqrt(2)

def ris_steer(v):                                    # half-wavelength panel in the x-z plane
    u = v/v.norm(dim=-1, keepdim=True)
    return torch.polar(torch.ones(*v.shape[:-1], N, device=DEVICE), math.pi*(u[..., :1]*ix + u[..., 2:3]*iz))

def users(B, seed=None):
    if seed is not None: torch.manual_seed(seed)
    x0, x1, y0, y1 = CFG["AREA"]; r = torch.rand(B, K, 2, device=DEVICE)
    pos = torch.stack([x0 + r[..., 0]*(x1-x0), y0 + r[..., 1]*(y1-y0), torch.full((B, K), 1.5, device=DEVICE)], -1)
    d_r = (pos-RISp).norm(dim=-1); d_b = (pos-BSp).norm(dim=-1); k = CFG["K_RU"]
    h = beta(d_r, 2.2).sqrt()[..., None]*(math.sqrt(k/(k+1))*ris_steer(pos-RISp) + math.sqrt(1/(k+1))*cn(B, K, N))
    d = beta(d_b, 3.5, CFG["BLOCK_DB"]).sqrt()[..., None]*cn(B, K, M)*math.sqrt(10**((CFG["P_DBM"]-NOISE_DBM)/10))
    return dict(pos=pos, h=h, d=d)

def solve_hpd(A, B):
    """Solve A X = B for Hermitian positive-definite A of size K x K (batched)."""
    X = torch.cat([A, B], -1)
    for i in range(A.shape[-1]):
        row = X[..., i:i+1, :]/X[..., i:i+1, i:i+1]
        X = X - X[..., :, i:i+1]*row
        X = torch.cat([X[..., :i, :], row, X[..., i+1:, :]], -2)
    return X[..., A.shape[-1]:]

def effective(ch, theta):                            # theta: (B,N) phases in radians
    r = ch["h"].conj()*torch.polar(torch.ones_like(theta), theta)[:, None, :]
    return ch["d"] + r @ G

def user_rates(H):
    I = torch.eye(K, device=H.device, dtype=H.dtype)
    W = H.conj().transpose(1, 2) @ solve_hpd(H @ H.conj().transpose(1, 2) + K*I, I.expand(len(H), K, K))
    W = W/W.norm(dim=1, keepdim=True).clamp(min=1e-12)/math.sqrt(K)      # equal power per user
    p = (H @ W).abs()**2
    s = torch.diagonal(p, dim1=1, dim2=2)
    return torch.log2(1 + s/(p.sum(-1) - s + 1))

def rate(ch, theta): return user_rates(effective(ch, theta)).sum(-1)

def cascade(ch): return ch["h"].conj()*u1

def split_surface(ch):
    """Give each user a quarter of the panel and co-phase it."""
    owner = ((ix >= SIDE/2).long() + 2*(iz >= SIDE/2).long())
    c = cascade(ch)
    return -torch.angle(c.gather(1, owner.expand(len(c), N)[:, None, :])[:, 0])

def optimise(ch, theta0, iters, lr=0.15, track=False):
    """Adam ascent on the sum rate. Returns best phases per sample (and the mean curve)."""
    t = theta0.clone().requires_grad_(True); opt = torch.optim.Adam([t], lr=lr)
    best = torch.full((len(t),), -1.0, device=DEVICE); arg = theta0.clone(); curve = []
    for i in range(iters+1):
        r = rate(ch, t); up = r.detach() > best
        best = torch.where(up, r.detach(), best); arg[up] = t.detach()[up]
        curve.append(float(best.mean())) if track else None
        if i < iters:
            opt.zero_grad(); (-r.sum()).backward(); opt.step()
    return (arg, curve) if track else arg

class CsiNet(nn.Module):
    def __init__(self, w=96):
        super().__init__()
        self.inp = nn.Conv2d(2*K, w, 3, padding=1); self.glob = nn.Linear(2*K*M + 3*K, w)
        self.blocks = nn.ModuleList([nn.Sequential(nn.GroupNorm(8, w), nn.SiLU(), nn.Conv2d(w, w, 3, padding=1 + i % 3, dilation=1 + i % 3)) for i in range(6)])
        self.out = nn.Conv2d(w, 2, 1)
    def forward(self, ch):
        c = cascade(ch)/SCALE_C; B = len(c)
        x = torch.cat([c.real, c.imag], 1).reshape(B, 2*K, SIDE, SIDE)
        d = ch["d"].flatten(1)/SCALE_D
        g = self.glob(torch.cat([d.real, d.imag, ch["pos"].flatten(1)/50], 1))
        x = self.inp(x) + g[..., None, None]
        for b in self.blocks: x = x + b(x)
        o = self.out(x).flatten(2)
        return torch.atan2(o[:, 1], o[:, 0] + 1e-6)

class PosNet(nn.Module):
    def __init__(self, w=512):
        super().__init__()
        self.register_buffer("freq", 2**torch.arange(6).float())
        self.net = nn.Sequential(nn.Linear(K*2*13, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 2*N))
    def forward(self, ch):
        p = (ch["pos"][..., :2] - torch.tensor([45.0, -4.0], device=DEVICE))/14
        a = p[..., None]*self.freq*math.pi
        o = self.net(torch.cat([p[..., None], torch.sin(a), torch.cos(a)], -1).flatten(1)).reshape(len(p), 2, N)
        return torch.atan2(o[:, 1], o[:, 0] + 1e-6)

class LearnedOpt(nn.Module):
    def __init__(self, w=64):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(2*K+6, w, 3, padding=1), nn.SiLU(), nn.Conv2d(w, w, 3, padding=2, dilation=2), nn.SiLU(),
                                 nn.Conv2d(w, w, 3, padding=4, dilation=4), nn.SiLU(), nn.Conv2d(w, 2, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self, ch, T=None, keep=False):
        T = T or CFG["T"]; t = split_surface(ch); B = len(t); m = v = 0; seq = [t]
        c = cascade(ch)/SCALE_C; c = torch.cat([c.real, c.imag], 1)
        for i in range(T):
            with torch.enable_grad():
                tt = t.detach().requires_grad_(True); gr, = torch.autograd.grad(rate(ch, tt).sum(), tt)
            m = 0.8*m + 0.2*gr; v = 0.95*v + 0.05*gr**2
            a = (m/(1 - 0.8**(i+1)))/((v/(1 - 0.95**(i+1))).sqrt() + 1e-8)
            gn = gr/(gr.pow(2).mean(1, keepdim=True).sqrt() + 1e-8)
            size = gr.abs().mean(1, keepdim=True).clamp(min=1e-9).log().expand(B, N)/5
            x = torch.cat([c, torch.stack([torch.cos(t), torch.sin(t), a, gn, torch.full_like(a, i/10), size], 1)], 1)
            o = self.net(x.reshape(B, -1, SIDE, SIDE)).flatten(2)
            t = t + 0.25*a*torch.exp(o[:, 0].clamp(-3, 3)) + o[:, 1]; seq.append(t)
        return seq if keep else t
