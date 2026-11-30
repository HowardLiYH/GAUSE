"""Null model for the lambda=0 'competition alone' claim: winners assigned uniformly at random, no scores."""
import numpy as np
def si(a):
    a = a / a.sum(); h = -(a * np.log(a + 1e-300)).sum(); return 1 - h / np.log(len(a))
def null_si(R, N, T, eta, trials=2000, seed=0):
    rng = np.random.default_rng(seed); out = []
    for _ in range(trials):
        n_wins = rng.binomial(T, 1.0 / N)                  # wins for one agent, winner uniform at random
        W = rng.multinomial(n_wins, np.ones(R) / R)        # regime of each win, uniform
        z = eta * (W - W.max()); out.append(si(np.exp(z)))
    return float(np.mean(out))
for R, eta in [(4, 0.1 * (16 - 4 + 1) / 3), (6, 0.1 * (36 - 6 + 1) / 5), (4, 0.1)]:
    print(f"R={R} N=8 T=500 eta={eta:.3f}: null SI (random winner, no competition, no data) = {null_si(R, 8, 500, eta):.3f}")
