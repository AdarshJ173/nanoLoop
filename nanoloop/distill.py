"""Deep-to-shallow latent self-distillation (Hypothesis 2).

Teacher = the EMA copy of the student run with deep test-time compute (deep_mult * T ACT steps, no
labels needed). Student = the normal shallow forward (T steps). Loss on top of the usual supervised loss:
    L = L_sup + lam_kl * KL(p_teacher || p_student)  +  lam_z * || zH_student - sg(zH_teacher) ||^2 / d
The KL is taken at supervised positions only. Teacher FLOPs are charged to the training budget by
teacher_flops_per_example(), so the kill test compares against a baseline at exactly matched FLOPs.
"""
import torch
import torch.nn.functional as F

from .flops import inference_flops


def teacher_flops_per_example(cfg, S, deep_mult):
    return inference_flops(cfg, S, steps=deep_mult * cfg.act_steps)


def distill_loss(student, teacher, x, y, deep_mult=2, lam_kl=1.0, lam_z=0.1, temp=1.0):
    with torch.no_grad():
        t = teacher(x, steps=deep_mult * teacher.c.act_steps, return_states=True)
    s = student(x, labels=y, return_states=True)
    m = y != -100
    lt = F.log_softmax(t["logits"].float()[m] / temp, dim=-1)
    ls = F.log_softmax(s["logits"].float()[m] / temp, dim=-1)
    kl = F.kl_div(ls, lt, log_target=True, reduction="batchmean") * temp ** 2
    lz = (s["zH"].float() - t["zH"].float()).pow(2).mean()
    loss = s["loss"] + lam_kl * kl + lam_z * lz
    return loss, {"sup": s["loss"].item(), "kl": kl.item(), "lz": lz.item()}
