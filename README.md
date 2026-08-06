# Multiscale Reward Hedging from Correct Demonstrations

Preprint. The full paper is in [`main.pdf`](main.pdf), with all proofs in the main text and appendix. A reproducible stress test and its exact and robust invariant checks are in [`artifact/`](artifact/) (also bundled as [`artifact.zip`](artifact.zip)).

## Summary

Learning from correct demonstrations is harder than supervised learning when many answers are correct. After predicting, the learner sees one valid answer but not whether its own answer was valid, and never sees a reward. Existing reward-hedging guarantees therefore assume a finite reward class. This paper gives the first horizon-free guarantee for continuous classes.

The idea is to hedge in one shared vote over tolerant optimality tests at every accuracy scale. A target reward has one surviving proxy per scale, and a prediction with gap above that scale doubles the proxy. This yields the simultaneous tail bound

$$\left|\\{\\, t : \ell_t > 2^{-j} \\,\\}\right| \le \log_2 N_{\mathrm{cov}}(\mathcal{G}, 2^{-j-1}) + j,$$

where $\mathcal{G}$ is the class of optimality-gap functions and $N_{\mathrm{cov}}$ is its covering number. Integrating the tails bounds the cumulative hidden gap by a metric-entropy integral, independently of the number of rounds. Polynomial entropy $(A/\epsilon)^d$ gives $O(d \log A)$ total gap and a fast $O(d/m)$ statistical rate.

## Results

- **Horizon-free bound.** Cumulative hidden gap bounded by a metric-entropy integral, with no dependence on the number of rounds.
- **Contextual recommendation.** For bounded linear contextual recommendation the result is $O(d)$ regret for arbitrary compact menus. This is the first polynomial finite bound without structural restrictions on the menus, at the price of improper and generally inefficient prediction.
- **Lower bound.** A matching $\Omega(d)$ lower bound.
- **Corollaries.** Low-rank and bounded ReLU-network versions.
- **Robustness.** A robust theorem that adds only the demonstrator's cumulative suboptimality.
- **Empirics.** A finite adaptive stress test that illustrates the predicted scale adaptation and verifies the finite certificate.

The proof uses only action demonstrations and never observes a reward or a loss.

## Artifact

[`artifact/`](artifact/) contains three small NumPy programs:

- `stress_test.py` reproduces the adaptive stress test and its figure.
- `verify_exact.py` and `verify_robust.py` check the finite certificate for the exact and robust theorems.

Run `pip install -r artifact/requirements.txt` first. Reference outputs are in `artifact/stress_test_reference.json` and `artifact/stress_test_reference.png`.

## Citation

The author name and affiliation are recorded inside `main.pdf`. This repository and its release are posted anonymously.
