import time

from nanoloop.train import TrainConfig, train


def test_cpu_overfit_128_samples(tmp_path):
    """A tiny loop model memorises a 128-example arithmetic batch within ~60 s on CPU."""
    cfg = TrainConfig(name="overfit", task="arithmetic", n_train=128, n_eval=64, steps=450, batch=128, optimizer="adamw",
                      lr=1e-3, warmup=20, min_lr_ratio=1.0, schedule="constant", weight_decay=0.0, ema=0.0,
                      model=dict(d_model=64, n_heads=4, n_layers=2, h_cycles=2, l_cycles=1, k_h=1, k_l=1),
                      out_dir=str(tmp_path), log_every=1000)
    t0 = time.time()
    r, *_ = train(cfg, verbose=False)
    first, last = r["log"][0]["loss"], r["log"][-1]["loss"]
    assert time.time() - t0 < 120
    assert last < 0.05 * first and last < 0.1, (first, last)
    assert r["train_flops"] > 0 and r["effective_batch_size"] == 128
