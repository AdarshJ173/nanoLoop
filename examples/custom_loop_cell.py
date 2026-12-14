"""Template: swap in your own loop update rule in ~25 lines, then benchmark it like any variant."""
import torch
from nanoloop.model import ModelConfig, NanoLoop
from nanoloop.tasks import get_task


class GRULoop(NanoLoop):
    """Example: a GRU-style convex mix instead of the bounded-gated update. Edit _update only."""

    def _update(self, z, cand, gate_in, which):
        gate = self.gate_L if which == "L" else self.gate_H          # reuse the per-token scalar gates
        a = torch.sigmoid(gate(gate_in))
        return (1 - a) * z + a * torch.tanh(cand)                   # bounded by construction


if __name__ == "__main__":
    task = get_task("arithmetic")
    sp = task.splits(n_train=512, n_eval=64)
    cfg = ModelConfig(vocab_size=task.vocab_size, seq_len=task.seq_len, d_model=64, n_layers=2,
                      arch="loop", update="stabilized")
    model = GRULoop(cfg)
    out = model(sp["train"].x[:32], labels=sp["train"].y[:32])
    out["loss"].backward()
    print(f"params={model.num_params():,}  loss={out['loss'].item():.3f}  layer applications={model.apps_fwd}")
