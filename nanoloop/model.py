"""nanoLoop core: dense and shared-loop (recursive) Transformers in one readable file.

Recurrence (HRM/TRM-style nested states, one *shared* block for H and L, as in arXiv 2609.39967):
    for h in range(H):                          # H_cycles
        for l in range(L):  z_L <- U_L(z_L, f(z_L + z_H + x))      # L_cycles
        z_H <- U_H(z_H, f(z_H + z_L))
One such pass is one ACT / supervision step. Carries are detached between steps (deep supervision).

Update rules U:
    naive      : z <- f(...)                                   (HRM/TRM base recurrence)
    accum      : z <- z + f(...)                               (unbounded residual, stress-test control)
    stabilized : D = f(...) - z ; r = |D|/(|z|+eps) ; D <- D / max(r/tau, 1)   (scale detached)
                 a = sigmoid(w.(gate input) + b) ; z <- RMSNorm(z + a*D)
                 `stab` picks which of the three parts are on ("bound+gate+norm" = full; "" = naive),
                 which is how the stabilizer ablation adds one part at a time to the naive recurrence.
Deep supervision (deep_sup="depth"): during training each batch runs H ~ U{h_min..h_max} H-cycles instead
of h_cycles. With mean(H) == h_cycles the expected forward FLOPs are unchanged and the backward FLOPs are
exactly unchanged (only the final K_H cycles carry gradients), so the model learns to give the right answer
at many depths -- including deeper than it is run at test time -- for zero extra training compute.
Truncated gradient horizon (K_L, K_H): only the final K_H H-cycles, and inside each of them only the
final K_L L-cycles, are run with autograd enabled; everything earlier runs under no_grad.
"""
from dataclasses import dataclass, asdict
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 16
    seq_len: int = 32
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4            # layers in the shared block (loop) or total depth (dense)
    ffn_mult: float = 4.0        # SwiGLU hidden size = ffn_mult * d_model
    arch: str = "loop"           # "dense" | "loop"
    update: str = "stabilized"   # "naive" | "accum" | "stabilized"
    h_cycles: int = 4
    l_cycles: int = 2
    k_h: int = 2                 # gradient horizon; <=0 means full backprop
    k_l: int = 2
    act_steps: int = 1           # supervision steps per training example
    tau: float = 0.7             # bound on relative update size
    dropout_core: float = 0.0    # recurrence-consistent dropout inside the block (+ input embeddings)
    dropout_state: float = 0.0   # dropout on z_H / z_L (mask shared across positions)
    state_noise: float = 0.0     # eta: u <- u + eta*|u|*eps at the start of each training ACT step
    halt_weight: float = 0.5     # weight of the halting-head BCE loss
    norm: str = "post"           # "post" (recipe) | "pre" (+ final norm; used for the deep dense baseline)
    stab: str = "bound+gate+norm"  # parts of the stabilized update that are on (ablation)
    deep_sup: str = ""           # "" | "depth": random H-cycles per training batch (see module docstring)
    h_min: int = 2
    h_max: int = 6

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps, self.weight = eps, nn.Parameter(torch.ones(d))

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def rope_cache(seq_len, head_dim, base=10000.0):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2).float() / head_dim)
    f = torch.outer(torch.arange(seq_len).float(), inv)
    return torch.cos(f), torch.sin(f)


def apply_rope(x, cos, sin):  # x: (B, H, S, hd)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2).type_as(x)


def drop(t, m):
    """Apply a pre-sampled inverted-dropout mask m=(bool_mask, scale); identity if m is None."""
    return t if m is None else t * m[0] * m[1]


class Layer(nn.Module):
    """Post-norm (or pre-norm) Transformer layer: bidirectional SDPA attention with RoPE + SwiGLU MLP."""

    def __init__(self, c: ModelConfig):
        super().__init__()
        d, self.nh = c.d_model, c.n_heads
        self.hid = int(c.ffn_mult * d)
        self.qkv, self.proj = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.w12, self.w3 = nn.Linear(d, 2 * self.hid, bias=False), nn.Linear(self.hid, d, bias=False)
        self.n1, self.n2, self.pre = RMSNorm(d), RMSNorm(d), c.norm == "pre"

    def forward(self, h, rope, m=None):
        m = m or {}
        B, S, D = h.shape
        qkv = drop(self.qkv(self.n1(h) if self.pre else h), m.get("qkv")).view(B, S, 3, self.nh, D // self.nh).transpose(1, 3)
        q, k, v = qkv.unbind(2)
        q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, S, D)
        h = h + drop(self.proj(a), m.get("attn"))
        h = h if self.pre else self.n1(h)
        u, g = self.w12(self.n2(h) if self.pre else h).chunk(2, dim=-1)
        f = self.w3(drop(F.silu(g) * u, m.get("ffn_mid")))
        h = h + drop(f, m.get("ffn"))
        return h if self.pre else self.n2(h)


class NanoLoop(nn.Module):
    """arch='dense': x -> n_layers once.  arch='loop': shared n_layers block run H*(L+1) times per ACT step."""

    def __init__(self, c: ModelConfig):
        super().__init__()
        self.c, d = c, c.d_model
        self.embed = nn.Embedding(c.vocab_size, d)
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.n_layers))
        self.head = nn.Linear(d, c.vocab_size, bias=False)
        self.norm_f = RMSNorm(d) if c.norm == "pre" else None
        self.q_head = nn.Linear(d, 1)  # halting / confidence head: P(answer is fully correct)
        cos, sin = rope_cache(c.seq_len, d // c.n_heads)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        if c.arch == "loop":
            self.zH0, self.zL0 = nn.Parameter(torch.randn(d) * 0.02), nn.Parameter(torch.randn(d) * 0.02)
            self.gate_L, self.gate_H = nn.Linear(d, 1), nn.Linear(d, 1)
            for g in (self.gate_L, self.gate_H):  # paper init: weight scaled by 0.1, bias 0 -> alpha ~ 1/2
                g.weight.data.mul_(0.1)
                nn.init.zeros_(g.bias)
            self.norm_L, self.norm_H = RMSNorm(d), RMSNorm(d)
        self.reset_counters()
        self.masks = None

    # ---- bookkeeping: exact count of layer applications (feeds nanoloop/flops.py) ----
    def reset_counters(self):
        self.apps_fwd, self.apps_grad = 0, 0

    def block(self, h):
        rope = (self.cos[: h.shape[1]], self.sin[: h.shape[1]])
        for i, layer in enumerate(self.layers):
            h = layer(h, rope, None if self.masks is None else self.masks["layers"][i])
        h = h if self.norm_f is None else self.norm_f(h)
        self.apps_fwd += len(self.layers)
        self.apps_grad += len(self.layers) if torch.is_grad_enabled() else 0
        return h

    # ---- recurrence-consistent dropout: masks sampled once per trajectory, reused every cycle/step ----
    def sample_masks(self, B, S, device):
        c, d = self.c, self.c.d_model
        if not self.training or (c.dropout_core <= 0 and c.dropout_state <= 0):
            return None

        def m(shape, p):
            return None if p <= 0 else (torch.rand(shape, device=device) >= p, 1.0 / (1.0 - p))

        pc, ps = c.dropout_core, c.dropout_state
        hid = self.layers[0].hid
        layers = [{"qkv": m((B, S, 3 * d), pc), "attn": m((B, S, d), pc), "ffn_mid": m((B, S, hid), pc),
                   "ffn": m((B, S, d), pc)} for _ in self.layers]
        return {"layers": layers, "x": m((B, S, d), pc), "H": m((B, 1, d), ps), "L": m((B, 1, d), ps)}

    # ---- loop primitives (public: used by search.py / distill.py) ----
    def init_carry(self, B, S):
        d = self.c.d_model
        return self.zH0.expand(B, S, d).clone(), self.zL0.expand(B, S, d).clone()

    def _update(self, z, cand, gate_in, which):
        mode = self.c.update
        if mode == "naive":
            return cand
        if mode == "accum":
            return z + cand
        parts, delta = self.c.stab, cand - z
        if "bound" in parts:
            r = delta.norm(dim=-1, keepdim=True) / (z.norm(dim=-1, keepdim=True) + 1e-8)
            delta = delta / torch.clamp(r / self.c.tau, min=1.0).detach()
        gate, norm = (self.gate_L, self.norm_L) if which == "L" else (self.gate_H, self.norm_H)
        z = z + (torch.sigmoid(gate(gate_in)) * delta if "gate" in parts else delta)
        return norm(z) if "norm" in parts else z

    def train_depth(self):
        """H-cycles for this training batch: random under deep supervision, else the fixed h_cycles."""
        c = self.c
        if self.training and c.deep_sup == "depth":
            return int(torch.randint(c.h_min, c.h_max + 1, (1,)))
        return c.h_cycles

    def act_step(self, xe, zH, zL, grad=True, trace=None, h_cycles=None):
        """One ACT step = H cycles of (L low-level updates + 1 high-level update), truncated BPTT."""
        c, M = self.c, self.masks or {}
        H, L = h_cycles or c.h_cycles, c.l_cycles
        kh = H if c.k_h <= 0 else min(c.k_h, H)
        kl = L if c.k_l <= 0 else min(c.k_l, L)
        xd = drop(xe, M.get("x"))
        for h in range(H):
            gh = grad and h >= H - kh
            for l in range(L):
                with torch.set_grad_enabled(gh and l >= L - kl):
                    s = drop(zL, M.get("L")) + drop(zH, M.get("H")) + xd
                    zL = self._update(zL, self.block(s), s, "L")
            with torch.set_grad_enabled(gh):
                s = drop(zH, M.get("H")) + drop(zL, M.get("L"))
                zH_new = self._update(zH, self.block(s), s, "H")
            if trace is not None:
                trace.append({"h": h, "zH": zH_new.detach(), "dz": (zH_new - zH).detach(),
                              "grad_L": zL.grad_fn is not None, "grad_H": zH_new.grad_fn is not None})
            zH = zH_new
        return zH, zL

    def readout(self, zH):
        return self.head(zH), self.q_head(zH.mean(dim=1)).squeeze(-1)

    def add_state_noise(self, *us):
        eta = self.c.state_noise
        if not self.training or eta <= 0:
            return us
        return tuple(u + eta * u.norm(dim=-1, keepdim=True).detach() * torch.randn_like(u) for u in us)

    # ---- full forward with deep supervision ----
    def forward(self, x, labels=None, steps=None, return_states=False):
        """x: (B,S) tokens. Returns dict(logits, q, loss?, zH?). steps overrides act_steps (test-time depth)."""
        c = self.c
        B, S = x.shape
        self.masks = self.sample_masks(B, S, x.device)
        xe = self.embed(x)
        losses, out = [], {}
        if c.arch == "dense":
            zH = self.block(drop(xe, (self.masks or {}).get("x")))
            logits, q = self.readout(zH)
            if labels is not None:
                losses.append(self.loss(logits, q, labels))
        else:
            zH, zL = self.init_carry(B, S)
            H = self.train_depth()
            for t in range(steps or c.act_steps):
                if t > 0:
                    zH, zL = zH.detach(), zL.detach()  # carry detached between ACT steps
                xe_t, zH, zL = self.add_state_noise(xe, zH, zL)
                zH, zL = self.act_step(xe_t, zH, zL, grad=torch.is_grad_enabled(), h_cycles=H)
                logits, q = self.readout(zH)
                if labels is not None:
                    losses.append(self.loss(logits, q, labels))
        self.masks = None
        out.update(logits=logits, q=q)
        if losses:
            out["loss"] = torch.stack(losses).mean()
        if return_states:
            out["zH"] = zH
        return out

    def loss(self, logits, q, labels):
        ce = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), ignore_index=-100)
        with torch.no_grad():
            valid = labels != -100
            correct = ((logits.argmax(-1) == labels) | ~valid).all(dim=1).float()
        return ce + self.c.halt_weight * F.binary_cross_entropy_with_logits(q.float(), correct)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())
