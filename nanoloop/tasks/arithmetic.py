"""Masked-operator RPN search (after arXiv 2609.39967).

An RPN expression with 3-8 operands from 1..9 and operators {+,-,*,/} (division only when exact) is shown
with every operator replaced by '?', followed by '=' and the 3-digit result. The model must fill in an
operator at every '?' such that the expression evaluates to the result. Grading is by *validity*
(any operator assignment that evaluates exactly to the target is correct), because several assignments
can be valid. Split (all disjoint by construction):
    train : operand multiset in the 80% bucket, target in [0, 101]
    id    : operand multiset in the held-out 20% bucket, target in [0, 101]
    ood   : operand multiset in the held-out 20% bucket, target in [102, 201]
"""
import numpy as np
import torch

from . import Split, Task, sha_bucket, sha_key

PAD, QMARK, EQ = 0, 11, 12
OPS = {13: "+", 14: "-", 15: "*", 16: "/"}
OP_IDS = list(OPS)


def digit(d):
    return 1 + d  # '0'..'9' -> 1..10


def eval_rpn(tokens):
    """tokens: list of ints (digit tokens 2..10 for operands 1..9, op tokens 13..16). Returns int or None."""
    st = []
    for t in tokens:
        if 2 <= t <= 10:
            st.append(t - 1)
        elif t in OPS:
            if len(st) < 2:
                return None
            b, a = st.pop(), st.pop()
            o = OPS[t]
            if o == "+":
                st.append(a + b)
            elif o == "-":
                st.append(a - b)
            elif o == "*":
                st.append(a * b)
            else:
                if b == 0 or a % b != 0:
                    return None
                st.append(a // b)
            if abs(st[-1]) > 10 ** 9:
                return None
        else:
            return None
    return st[0] if len(st) == 1 else None


def random_rpn(rng, n):
    """Random valid RPN token list with n operands (digits 1..9) and n-1 operators."""
    toks, stack, used_ops = [], 0, 0
    left = n
    while left or used_ops < n - 1:
        if left and (stack < 2 or rng.random() < 0.5):
            toks.append(digit(int(rng.integers(1, 10))))
            stack, left = stack + 1, left - 1
        else:
            toks.append(OP_IDS[int(rng.integers(0, 4))])
            stack, used_ops = stack - 1, used_ops + 1
    return toks


def multiset(toks):
    return tuple(sorted(t - 1 for t in toks if 2 <= t <= 10))


class Arithmetic(Task):
    name = "arithmetic"
    vocab_size = 17
    seq_len = 20
    eval_splits = ("id", "ood")

    def __init__(self, min_ops=3, max_ops=8, heldout_pct=20):
        super().__init__(min_ops=min_ops, max_ops=max_ops, heldout_pct=heldout_pct)
        self.min_ops, self.max_ops, self.heldout_pct = min_ops, max_ops, heldout_pct

    def encode(self, toks, value):
        x = [QMARK if t in OPS else t for t in toks] + [EQ] + [digit(int(c)) for c in f"{value:03d}"]
        y = [t if t in OPS else -100 for t in toks] + [-100] * 4
        pad = self.seq_len - len(x)
        return x + [PAD] * pad, y + [-100] * pad

    def generate(self, n_train, n_eval, seed):
        rng = np.random.default_rng(seed)
        want = {"train": n_train, "id": n_eval, "ood": n_eval}
        buf = {k: ([], [], []) for k in want}
        seen = set()
        while any(len(buf[k][0]) < want[k] for k in want):
            toks = random_rpn(rng, int(rng.integers(self.min_ops, self.max_ops + 1)))
            v = eval_rpn(toks)
            if v is None or v < 0 or v > 201:
                continue
            held = sha_bucket(multiset(toks)) < self.heldout_pct
            split = ("ood" if v > 101 else "id") if held else ("train" if v <= 101 else None)
            if split is None or len(buf[split][0]) >= want[split] or tuple(toks) in seen:
                continue
            seen.add(tuple(toks))
            x, y = self.encode(toks, v)
            buf[split][0].append(x)
            buf[split][1].append(y)
            buf[split][2].append(sha_key(multiset(toks)))
        return {k: Split(torch.tensor(a), torch.tensor(b), c) for k, (a, b, c) in buf.items()}

    def check(self, x, y, pred):
        out = torch.zeros(x.shape[0], dtype=torch.bool)
        xs, ps = x.tolist(), pred.tolist()
        for i, (xi, pi) in enumerate(zip(xs, ps)):
            e = xi.index(EQ)
            toks = [pi[j] if t == QMARK else t for j, t in enumerate(xi[:e])]
            target = int("".join(str(t - 1) for t in xi[e + 1:e + 4]))
            out[i] = eval_rpn(toks) == target
        return out
