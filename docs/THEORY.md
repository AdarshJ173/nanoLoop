# Theory and implementation notes

This page states what `nanoloop/model.py` computes, where each piece comes from, and every place where nanoLoop departs from the papers or had to fill a gap. Anything marked **unverified** could not be checked against the paper text.

## 1. The loop

Input tokens are embedded once, `x = E[tokens]`. Two states, a fast low-level state `z_L` and a slow high-level (answer) state `z_H`, start from learned vectors broadcast over positions. One ACT step runs `H` high-level cycles; each cycle runs `L` low-level updates and then one high-level update, all with the same shared block `f` (4 post-norm Transformer layers, bidirectional attention, RoPE, RMSNorm, SwiGLU):

```
for h in 1..H:
    for l in 1..L:   z_L <- U(z_L, f(z_L + z_H + x))
    z_H <- U(z_H, f(z_H + z_L))
logits = W_out z_H,   q = w_q · mean_pos(z_H)
```

One ACT step therefore applies the block `H(L+1)` times. With the default `(H, L) = (4, 2)` that is 12 block applications, 48 layer applications. This recurrence and the `(4, 2)` schedule follow 2609.39967, which builds on HRM (2506.21734) and TRM (2510.04871).

## 2. Update rules `U(z, c)` (the `update` field)

| `update` | Rule | Used by |
|---|---|---|
| `naive` | `z' = c` (state replaced by the block output) | Loop-Naive: the HRM/TRM-style recurrence without stabilizers |
| `accum` | `z' = z + c` | Stress test only: an unbounded residual recurrence that diverges |
| `stabilized` | `Δ = c − z`; `r = ‖Δ‖ / (‖z‖ + 1e-8)` per token; `Δ̂ = Δ / max(r/τ, 1)` with the coefficient detached; `α = σ(wᵀs + b)`; `z' = RMSNorm(z + α Δ̂)` | Loop-Stabilized (2609.39967) |

`τ = 0.7`. The gate input `s` is the same sum fed to the block. The gate weight is initialized scaled by 0.1 and the bias at 0, so `α ≈ ½` at the start. The paper describes the gate as scalar per token; nanoLoop implements exactly that (`Linear(d, 1)`). **Inference:** the paper does not spell out whether the gate is shared between the L and H updates; nanoLoop uses two separate gates and two separate output norms.

## 3. Truncated gradient horizon

Only the last `K_H` high-level cycles and, inside those, the last `K_L` low-level updates run with autograd enabled. Everything earlier runs under `no_grad`, so its tensors have `grad_fn = None`. `(K_H, K_L) = (2, 2)` is the paper's default; `k_h ≤ 0` or `k_l ≤ 0` means full backpropagation through that level. `tests/test_model.py::test_gradient_horizon` checks the exact set of grad-carrying updates for (2,2), (1,1), (1,3) and full. Between ACT steps the carry is detached (deep supervision, as in HRM/TRM).

The training cost follows directly: backward FLOPs are charged only for grad-enabled applications (`flops.train_flops_per_example`).

## 4. Recurrence-consistent dropout and state noise

Dropout masks are sampled once per forward pass (one trajectory) and reused at every cycle and ACT step, for the QKV projection, attention residual, FFN intermediate, FFN residual, input embedding, and the two states (state masks are shared across positions). Rates per task follow the paper's table (arithmetic 0.025 core / 0.010 state; Game of Life 0.10 / 0; maze and Sudoku 0.010 / 0). Before each ACT step during training, `u ← u + η‖u‖ε` with `η = 0.005` is applied to `x`, `z_H` and `z_L` (the norm factor is detached).

## 5. Losses and halting

Cross-entropy over answer positions plus `0.5 × BCE(q, sequence fully correct)`, averaged over ACT steps (deep supervision). **Deviation:** the paper uses up to 16 ACT steps with a learned halting decision; nanoLoop trains with a fixed number of ACT steps (`act_steps`, default 1) because the benchmark spends extra depth at test time explicitly and accounts for it in FLOPs. The halting head `q` is still trained and is what the resampling strategies use to pick a start. **Deviation:** plain softmax cross-entropy, not stablemax. **Deviation:** `q` reads the position-mean of `z_H` rather than a dedicated token.

## 6. Optimizer

Adam-atan2 (`nanoloop/optim.py`): `θ ← θ − lr · a · atan2(m̂, b·√v̂)` with `a = 1.27`, `b = 1`, decoupled weight decay, no decay on vectors and scalars. **Unverified:** the formula and constants come from Everett et al. (2024, "Scaling Exponents Across Parameterizations and Optimizers"); 2609.39967 names Adam-atan2 but does not state them. Gradient clipping at 1.0 (the logged `grad_norm_preclip` is measured before clipping), EMA 0.999 for evaluation, linear warmup then cosine decay to `min_lr_ratio × lr`.

## 7. Test-time compute strategies (Hypothesis 1)

The unit is one *base pass*: the trained number of ACT steps. Each strategy gets a multiplier `m ∈ {1, 2, 4, 8}` and its measured FLOPs are logged next to its accuracy.

- **blind** — run `m·T` ACT steps (2609.39967's depth extrapolation).
- **resample_y** — `m` parallel starts; start 0 is the normal init, the others replace the answer state `z_H` with Gaussian noise rescaled to the init norm per position; pick the start with the highest halting logit. Inspired by Generative Answer Resampling (2610.16427), simplified to one shot without halting-gated restarts.
- **resample_z** — the same, resampling the latent state `z_L` instead (the GAR paper's weaker control).
- **contraction** — per-example adaptive depth: an example stops once `‖z_H,t − z_H,t−1‖ / ‖z_H,t‖ < ε` (ε = 0.01), and the ACT steps it did not use are given to the least-converged examples, under a global budget of `m·T` steps per example on average and a per-example cap of `4·m·T`. This follows the fixed-point halting test of 2606.18206 (which uses an ∞-norm residual); TaH2 (2609.35748) instead learns a continue probability, which is not implemented.
- **consistency** — run 0 is clean, runs 1…m−1 add relative latent noise (η = 0.02) before each ACT step; the most frequent full prediction wins, ties broken by the halting logit.

Input-side search such as ICS (2610.18547) is out of scope: it needs task-specific validity-preserving restatements.

## 8. Deep-to-shallow self-distillation (Hypothesis 2)

Teacher: the EMA copy of the student run with `2·T` ACT steps. Student: the normal `T`-step forward. Loss: `L_sup + λ_KL · KL(p_teacher ‖ p_student) + λ_z · ‖z_H,student − sg(z_H,teacher)‖²` (mean over elements), with `λ_KL = 1`, `λ_z = 0.1`, KL on supervised positions only. Teacher forward FLOPs are charged to the run's training FLOPs. The control continues the same checkpoint with plain supervised training until it has spent exactly the same training FLOPs.

## 9. Scale used here

The paper's model is `d = 512`, 8 heads, 13.6M parameters, trained for far longer than a $6 budget allows. nanoLoop's default benchmark model is `d = 256`, 4 heads, 4 layers (≈4.2M parameters) with task sizes reduced to match (see `nanoloop/presets.py`). Absolute accuracies are therefore not comparable with the paper's tables; the controlled comparisons inside this benchmark are the point.
