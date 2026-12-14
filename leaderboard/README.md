# Leaderboard

`leaderboard/results/` holds one JSON file per completed job of the official runs; `nanoloop report` builds every table and figure in `RESULTS.md` from them, so nothing is edited by hand.

## Submitting a model

1. Train your model three times, with seeds 0, 1 and 2, on one task under one FLOP tier (S ≤ 1e15, M ≤ 1e16, L ≤ 1e17 training FLOPs per run).
2. Write one JSON file that follows [`schema.json`](schema.json). Each run needs `seed`, `params`, `train_flops`, `inference_flops_per_sample`, `wall_sec`, `physical_batch_size`, `effective_batch_size` and an accuracy for every evaluation split of the task (`id` plus all OOD splits). [`example_submission.json`](example_submission.json) shows the shape with placeholder numbers.
3. Check it:

   ```bash
   nanoloop verify-submission my_submission.json
   ```

   The checker rejects files with missing seeds, missing OOD splits, runs over the tier's FLOP cap, or an effective batch smaller than the physical batch.
4. Open a pull request that adds the file under `leaderboard/submissions/` and links the code that produced it.

FLOPs must be counted with the convention in `nanoloop/flops.py` (matmul only, backward = 2× forward for grad-enabled work). If your model is not a `NanoLoop`, explain your count in the `description` field.
