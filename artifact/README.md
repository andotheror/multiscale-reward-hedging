# Multiscale reward-hedging invariant checks

These scripts reproduce finite-instance consistency checks for the two weight
updates analyzed in the paper and the finite stress test in Figure 2. They are
not needed for the proofs.

Requirements: Python 3, NumPy, and Matplotlib.

Run:

```bash
python verify_exact.py --seed 0 --dimension 2 --rounds 300 --scales 6
python verify_robust.py --seed 0 --dimension 2 --rounds 300 --scales 5
python stress_test.py --outdir reproduced_stress --horizon 512 --seeds 12
```

`verify_exact.py` checks total-weight monotonicity, target-proxy survival and
doubling, threshold counts, and the truncated entropy bound.
`verify_robust.py` additionally injects suboptimal demonstrations and checks the
soft potential and robust threshold and cumulative bounds.
`stress_test.py` regenerates the figure and JSON summary. The included
`stress_test_reference.json` records the exact values reported in the paper.
