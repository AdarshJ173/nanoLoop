"""nanoLoop: a minimal lab and compute-normalized benchmark for looped / recursive reasoning models."""
from .flops import inference_flops, train_flops_per_example
from .model import ModelConfig, NanoLoop

__version__ = "0.2.0"
__all__ = ["ModelConfig", "NanoLoop", "inference_flops", "train_flops_per_example"]
