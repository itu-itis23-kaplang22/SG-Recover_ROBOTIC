# Can comparison with corrected disturbances: final results

Date: December 28, 2026. 1,965 episodes, 0 errors. All runs used the same frozen policy (step 10,300), scores and alarm. Every report archive passed its checksum inventory. [episodes.csv](episodes.csv) has one row per episode; the archives with videos and step logs are kept outside Git because of their size.

| Run | Content | Episodes |
| --- | --- | ---: |
| SG-20 on Colab | main comparison, starts 56000-56006 complete, 56007 partly (session lost) | 260 |
| SG-22, SG-21 on Kaggle | main comparison, starts 56017-56049 | 1,155 |
| SG-20 on Kaggle | two corrected conditions, starts 50000-50004 | 70 |
| SG-19 on Kaggle | twelve parameter variants, starts 60000-60004 | 300 |
| SG-23 on Colab, SG-24 on Kaggle | follow-up: the rewind opens an empty gripper, starts 56035-56049 | 180 |

## Main comparison, successes of 40 starts

| Method | Nominal | Displacement | Initial shift | Gripper opening | Camera shift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Policy only | 33 | 18 | 31 | 17 | 22 |
| Detect and stop | 32 | 18 | 29 | 13 | 5 |
| Blind retry | 33 | 23 | 31 | 15 | 6 |
| Random-K | 33 | 22 | 31 | 16 | 7 |
| SG-Recover | 33 | 20 | 30 | 16 | 7 |
| Failure-aware | 33 | 22 | 30 | 17 | 8 |
| Early abort | 33 | 20 | 30 | 16 | 7 |

- Ranking showed no benefit: all 12 planned paired tests have a Holm-adjusted p of 1.0.
- Trying again after a displacement won five starts and lost none against policy only (exploratory, p = 0.063).
- After the camera shift, all methods that react to the alarm did much worse than policy only.
- After a rewind with a closed, empty gripper, the alarm was still on in 578 of 578 cases; with an open gripper in 9 of 292.
- Opening the empty gripper ([decision 0010](../../../docs/decisions/0010-open-empty-gripper.md)) won 3 or 4 of 30 disturbed episodes per method and lost at most 1. This is a small exploratory follow-up.

`python experiments/5_comparison/analysis/summarize.py` rebuilds the tables and tests from `episodes.csv`. The rewind facts come from `analysis/analyse_rewinds.py` and the full run archives, which are too large for Git.

## Limits

One task, one policy training seed and one size for each disturbance, all in simulation. We planned 50 starts; one Colab session was lost, and 40 starts were completed by all methods. With 40 starts only large differences can be detected, so "no benefit found" does not mean that the methods are equal. The 5% limit of the alarm does not cover disturbed runs or the time after a rewind.
