# Plan

An AlphaZero-style Connect Four agent (7x6), trained only from self-play on CPU, with an exact solver used as the examiner.

1. **Engine and search** (Python + Numba, bitboards). Tests against a slow, obvious reference implementation.
2. **Exact solver** (own code, alpha-beta with a transposition table). Checked against published positions. Used only in `c4/evaluation`; a test asserts that training code never imports it.
3. **Frozen positions** before any training: a dev set for tuning choices and a test set for reporting, spread over four game stages, unique up to mirror image, each with the exact value of every move.
4. **Self-play**: many games in lockstep per process, one network batch per step, evaluation cache. Measure throughput, pick network size, estimate the run, then commit to it.
5. **Training**: synchronous generations, checkpoint after each one, resumable. The final model is the last one, not the best one on the test set.
6. **Evaluation** over checkpoints: perfect-move rate by stage, Elo with bootstrap intervals, random play, plain tree search at equal simulations and at equal time, first-player advantage. Varied openings, each played from both sides.
7. **Demo**: static page, plain JS, network and search in a worker. JS and Python outputs compared on fixed positions; page tested in Chromium at desktop and phone sizes.
8. **README and WRITEUP.md**, with every number read from result files that scripts in the repo produce.

Limits: 6 threads at most, `nice -n 10`, under 5 GB RAM, no GPU.
