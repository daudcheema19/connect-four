# Learning Connect Four from self-play, and checking it against perfect play

Connect Four is solved, so an agent's moves can be marked right or wrong instead of only compared with other agents. This project trains a small AlphaZero-style agent on a CPU and marks it with an exact solver.

## Method

**Agent.** A residual network (4 blocks, 48 channels, 182,000 parameters) takes the board and returns move probabilities and an expected result. A PUCT tree search uses both. No human games, opening book or solver output are involved in training; a test checks that no training file imports the solver.

**Training.** 80 generations of 4,000 games, 200 simulations per move. Each generation plays with the latest averaged weights, then trains on up to 20 recent generations. Of the games, 30% start with one to six random stones, so the network also sees odd positions. The value target is the average of the game's result and the search's own estimate. That came to 9.3 million positions, 1.87 billion simulations and 543 million network evaluations. The other simulations ended in a finished game or hit the evaluation cache. Self-play took 2.5 hours and the whole run 3.2 hours, on a PC shared with other jobs.

**Solver.** Alpha-beta on bitboards with a transposition table. It gives the published score on all 6,000 of Pascal Pons' test positions.

**Test positions.** 1,000 positions, 250 from each of four stages: opening (1–8 stones), early middle (9–16), late middle (17–24) and endgame (25–36). They come from games between random players and plain searches of mixed strength. Positions where every move leads to the same result were left out, so these are harder than typical positions. A separate set of 400 was used for tuning. Both sets were fixed by a committed seed and script before training started, although labelling finished while it ran.

**Choice of model.** The final checkpoint is simply the last one. It was not picked using the test set. The evaluation code was tried out once on the pilot network, test positions included; no setting was changed because of what it showed.

## Perfect moves

Share of moves that keep the best available result, with 200 simulations:

| Games trained | Opening | Early middle | Late middle | Endgame | All (95% interval) |
|---|---|---|---|---|---|
| 0 | 26.8 | 59.2 | 76.8 | 91.2 | 63.5 (60.6–66.5) |
| 12,000 | 73.6 | 72.0 | 79.6 | 90.0 | 78.8 (76.4–81.3) |
| 48,000 | 87.6 | 90.0 | 94.0 | 99.6 | 92.8 (91.2–94.4) |
| 100,000 | 92.0 | 95.2 | 97.6 | 100.0 | 96.2 (95.0–97.4) |
| 200,000 | 95.6 | 97.6 | 98.4 | 100.0 | 97.9 (97.0–98.8) |
| 320,000 | 96.4 | 97.6 | 98.0 | 100.0 | 98.0 (97.1–98.8) |
| Plain search, 200 sims | 56.5 | 73.3 | 84.0 | 96.3 | 77.5 (75.6–79.4) |
| Plain search, 100,000 sims | 78.8 | 85.6 | 94.8 | 99.6 | 89.7 (87.8–91.6) |
| Random moves | 34.4 | 37.7 | 45.7 | 48.7 | 41.6 (40.1–43.2) |

- The endgame needs little learning, because search alone nearly solves it. The opening is where training matters most.
- The network without search reaches 93.9%. With 3,200 simulations the agent reaches 98.7% (98.0–99.3).
- A stricter test asks for the fastest win or the slowest loss. The agent passes that 92.0% of the time (90.3–93.6). Its training target is only win, draw or loss, so nothing teaches it to hurry.

## Elo

![Elo over training](docs/elo.png)

Every pair of 17 players met 400 times: 200 random four-stone openings, each played from both sides. Ratings are relative to plain search with 200 simulations. Intervals come from resampling openings.

| Player | Elo | 95% interval |
|---|---|---|
| Random | -981 | -1070 to -915 |
| Untrained network, 200 sims | -309 | -355 to -266 |
| Plain search, 200 sims | 0 | (fixed) |
| Plain search, 20,000 sims | 295 | 259 to 340 |
| 48,000 games | 369 | 324 to 422 |
| 100,000 games | 565 | 498 to 642 |
| 200,000 games | 644 | 569 to 733 |
| 320,000 games | 656 | 579 to 747 |

Progress is small after about 200,000 games.

## Against plain search and random play

Plain search is the same kind of tree search with random playouts in place of the network. Its exploration constant was tuned on the dev set.

- **Equal simulations:** 96.2% of points at 200 each, and between 94.2% and 98.8% at every budget from 25 to 1,600.
- **Equal time, one thread each:** network evaluations are slow, so plain search gets far more simulations. The agent still wins.

| Agent sims | Plain sims in the same time | Time per move | Agent's score (95% interval) |
|---|---|---|---|
| 25 | 18,505 | 7 ms | 86.5% (82.0–90.8) |
| 50 | 29,911 | 12 ms | 85.8% (81.0–90.0) |
| 200 | 91,161 | 38 ms | 90.8% (87.0–94.2) |
| 800 | 218,845 | 111 ms | 90.5% (86.5–94.2) |

The time comparison depends on this code: compiled playouts against PyTorch evaluating one position at a time.

- **Random play:** 398 wins and 2 losses, both when moving second. A second set of 400 games with other seeds was 400 wins.

**Where the losses come from.** The solver says 121 of the 200 openings are wins for the first player, 39 are draws and 40 are wins for the second. In a replay against 200-simulation plain search, the agent won all 239 games it started from a won or drawn position. All 23 losses started from lost positions, and it never let a better result slip in any of them. Against 20,000 simulations it lost 37 games, and in 12 of those it did give away a result it had. So the 96% is close to a ceiling set by the openings, not a measure of how often the agent errs.

## First-player advantage

With perfect play the first player wins, by starting in the centre. Each checkpoint played itself 400 times from the empty board, with moves sampled for the first ten stones so games differ.

| Games trained | First wins | Draws | Second wins | Its own estimate for the first player |
|---|---|---|---|---|
| 0 | 208 | 29 | 163 | 46% |
| 48,000 | 204 | 30 | 166 | 54% |
| 100,000 | 162 | 65 | 173 | 52% |
| 140,000 | 178 | 138 | 84 | 58% |
| 200,000 | 371 | 18 | 11 | 80% |
| 320,000 | 399 | 1 | 0 | 95% |

The advantage did not grow steadily. It disappeared for a while around 100,000 games, then the agent found the winning line somewhere between 140,000 and 200,000. Elo moved only from 612 to 644 over that stretch. The Elo matches start from random openings, so they barely test play from the empty board.

The final agent also moved first against the solver, which chose at random among its longest-lasting replies. It won 100 of 100 games with 200 simulations, and 100 of 100 with 800. In each set, 99 of the 100 games were different. The checkpoint at 48,000 games won 20 and lost 67.

## The demo

The page runs the same network and search in a web worker. On fixed positions the browser's move probabilities are within 0.002 of Python's and its value within 0.002; the gap comes from storing weights in 16 bits. The final agent's top move matched on all 40 positions. For the 8,000-game checkpoint it matched on 39 of 40.

## What did not work

- **The first generation taught it nothing.** After 4,000 games it was no better than the untrained network (Elo -318 against -309).
- **The network alone levelled off.** It went from 92.8% to 93.9% over the last 180,000 games, and it stays weakest in the middle game.
- **Training loss was misleading late on.** Policy loss rose from 0.95 around generation 50 to 1.06 at generation 80 while play did not get worse. I did not look into why.
- **Labelling was far slower than planned.** My first script solved duplicate openings again and again, at about eight minutes each for the shortest ones. Removing duplicates before solving fixed it without changing which positions were chosen.
- **Plain JavaScript was too slow.** A 200-simulation move took 1.4 seconds in desktop Chromium. A small WebAssembly SIMD routine for the convolutions cut that to 0.12 seconds. The JavaScript version remains as a fallback.

## Limits

- One training run with one seed. The intervals cover test positions and openings, not differences between runs.
- Network size, search settings and learning rate were chosen by judgement and a short pilot, not a search. There are no ablations.
- The worker count changed from 4 to 6 after generation 27, when the labelling job freed two threads.
- The 100-for-100 result covers one situation: moving first from the empty board. On other positions the agent still makes mistakes, about 1 in 50 on the test set.
- The demo was tested in Chromium at desktop and phone sizes, not on a physical phone.
