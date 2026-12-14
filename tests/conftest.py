import os
import tempfile

import pytest
import torch

os.environ.setdefault("NANOLOOP_CACHE", os.path.join(tempfile.gettempdir(), "nanoloop-test-cache"))
torch.set_num_threads(min(4, os.cpu_count() or 1))

from nanoloop.model import ModelConfig, NanoLoop  # noqa: E402


def tiny(**kw):
    base = dict(vocab_size=17, seq_len=12, d_model=32, n_heads=4, n_layers=2, h_cycles=4, l_cycles=2,
                k_h=2, k_l=2, arch="loop", update="stabilized")
    base.update(kw)
    torch.manual_seed(0)
    return NanoLoop(ModelConfig(**base))


@pytest.fixture
def tiny_model():
    return tiny
