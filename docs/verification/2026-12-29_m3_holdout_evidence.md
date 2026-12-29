# M3 selection holdout: how it was run, checked and kept

This note names the evidence behind [the holdout report](../../results/m3_selection_holdout.md). All times are UTC. All hashes are SHA-256 unless called Git objects.

## Sequence

| Step | When | Commit that published it | CI run |
| --- | --- | --- | --- |
| Holdout code | 2026-12-28 21:24 | `e491b1aaf9708d6e4b6d4d1b20414a031f17a4bf` | 52388779009 |
| D-071 reproduction | 2026-12-28, started 21:48 | No new record | – |
| Freeze | 2026-12-28 22:09 | `53645ccf5a1d00eca852eb3c1f175ab717c376a9` | 52396180867 |
| Opening | 2026-12-28 22:37 | `72e04ef4f5b19bbe7b7e269fd9fab872db4f56a0` | 52400625059 |
| Forecasts | Run 2026-12-29 00:06 to 00:07, published 00:25 | `7cc6356e04ce2dc5b6e93b49ec05f2fe76210eb4` | 52416730425 |
| Joint scoring | Run 2026-12-29 01:02, published 01:23 | `0120cb61a465266e32f87d12b5bb6b9b1721798f` | 52424776427 |
| Official recheck | 2026-12-29 01:42 to 01:43 | No new record | – |

The holdout commands for the freeze, the opening, the forecasts, the scoring and the recheck each ran once and were not repeated. The CI runs passed on Windows and Linux. They run the tests, not the experiments.

## What was frozen

| Item | Identity |
| --- | --- |
| Source commit | `e491b1aaf9708d6e4b6d4d1b20414a031f17a4bf` |
| `src` (Git object) | `d6418bac0e0389c683f668d712a24a737a8d2882` |
| `pyproject.toml` (Git object) | `88e38e3f2461e73b015a78cc50eb69599f64782d` |
| `uv.lock` (Git object) | `c18010649d3203c964a566c0f3e0bda98c1e2417` |
| Data snapshot, 2010-11 to 2022-23 | `9808b3be5b5b3c84fc2240ce78c3559f72e3cf598c8211b2f4d1020b1e625370` |
| Scope, 760 matches | `75fc50abb01e5bbb07e305c1378c89d0e59b717a9fc02bae95994bcfa2b39b93` |
| Software | Python 3.11.9, NumPy 2.4.6, pandas 3.1.2, `OPENBLAS_NUM_THREADS=1` |

## Published records

| Record in `experiments/holdout/` | File hash |
| --- | --- |
| `freeze.json` | `5004356c1c9d051cdc3150511b0550f06245718f8833e324412cb43189aa7699` |
| `opening.json` | `68bd3885a7615f84a8e9df7c2a1f738ad42670ed06b6a0c58607611bdce7ff90` |
| `forecasts/elo/forecast.json` | `7b63982d31bdc5357d08f24c995edbc436add3c5ac86e23622071ab91b20097c` |
| `forecasts/poisson/forecast.json` | `7854879b9fabb18b2a0761089eed8bed5f2803a4a40a953507ae564bc5dafe71` |
| `forecasts/dixon-coles-2s/forecast.json` | `b90fafdb97badef9f00c12b74a3b037f04a9d919ce9f74e1a1e9caaf59df9519` |
| `result.json` | `1855293da57cc830353c1c0ac144b9e304d927115ee229061972ece699e9225c` |

## Reproduction

**D-071, before the freeze.** The published code made the 3,800 validation forecasts of each finalist again. All three content hashes were equal to the recorded ones. A separate comparison with the original files found no missing or extra match and a largest probability difference of 0.0.

**Official recheck, after the result.** `pla holdout recheck` ran once at commit `0120cb6`, for 58.9 s, and ended with exit code 0 and the message "OK, every forecast and every score is reproduced exactly". For this it requires exact equality, without a tolerance, of:

- the scores, differences and choice, calculated again from the stored forecasts, with `result.json`;
- the content hash of 760 new forecasts from each model, 2,280 in total, with the published hash below.

| Finalist | Forecast content hash |
| --- | --- |
| Elo | `0d504ec82556c0801d88575a8d846e1b2b2f633eb5a3dfba108bc8836558ae4c` |
| Poisson | `15575ca21e11b6c8734ef8b3926517e4dfea053d88fbd9b8119e8ef27f038576` |
| Dixon-Coles | `35afd020106d7f95fd4f45cdca63aefdedecc3c3f1db26455d9f8f2615ba7c30` |

The command prints and stores no recalculated value, so this equality is established by the command and was not compared a second time.

**Arithmetic of the aggregates.** Separate code, using only `result.json`, confirmed the record's hashes and format, that each overall value is the average of the two seasons, that all pairwise differences agree with the metrics and that the frozen rule selects Elo. The match-level scores were not calculated again by separate code.

## Review archives

| Stage | Archive | SHA-256 |
| --- | --- | --- |
| Holdout code | `m3-holdout-infrastructure-review-v2.zip` | `e56a0bd2e2b15f6ac67859aea8a884972a0d43c76dc62752420b97cd0c8a6fbe` |
| D-071 | `m3-d071-review.zip` | `2609bac39b55f58d45a48f4a4ebb1243865c4c21ca17e01dfb27d07233c24de6` |
| Freeze | `m3-freeze-review.zip` | `20a2279d8e0ab367549cbce1c13abb43426923f6ca05795c53c1c657cc0fd6bd` |
| Opening | `m3-opening-review.zip` | `83cd37c34b9d73669bd273dd300edb2c9bbefac8718938a437faf3e08913c08e` |
| Forecasts | `m3-holdout-forecast-review.zip` | `fac11ff91d96a3b0bf6d6a0fef6151ec3b05bfb229ae8bb8be03362635775715` |
| Scoring | `m3-holdout-score-review.zip` | `a00c6ebdfeb10a2e33d794489d41f371f0149982ebf6fb64053972af79abfd9b` |
| Recheck | `m3-holdout-recheck-review.zip` | `344b471e0280f2300a1af91bfda512dffe8563db9b1b30ec923c694a62292d6f` |

Each archive was reviewed, and the owner accepted it, before the next step was authorised.

## What stays local

| Evidence | Why it is not published |
| --- | --- |
| Three forecast tables | Probabilities for single matches (D-067) |
| Journal of all holdout commands, now `a7e7d53425b930193b629c4daf9481c1ef49bb678c9aeebe7a6d44b31a4b3325` | Local working file (D-070) |
| Review archives, transcripts and checking scripts | Kept outside the repository; the archive hashes are above |

**Backup.** Copies of the holdout folder were made after forecasting and after scoring, and their hashes were checked. They are in other folders on the same computer, so they do not protect against its loss. The copy of the journal is older than the recheck. If the forecast tables were lost, the frozen code and data could produce them again, and the published hashes would show whether they are the same. The journal could not be produced again.

## Access time of the combined results file

- **Observed:** on 2026-12-29 at 00:04:05, before the forecasts were made, the last-access time of `match_result.parquet` changed. This combined file also holds final-test results.
- **At the same second,** a Git Bash session of the preparation work ran a directory listing (`ls -la`) of its folder.
- **Likely cause:** a test on a scratch file showed that this command changes the access time. That supports the explanation but does not prove it for the real file. The test was not repeated on real data.
- **Unknown:** which bytes of the file were read.
- **Not observed:** any decoded or displayed result. The listing showed names, sizes and dates.
- **Other files:** the access times of the three separate final-test files did not change.

Access times are supporting evidence only. They do not prove isolation, whether they change or not.

## Limits

- **Same computer, same environment.** Both reproductions used the original computer, code, data and package versions. They show repeatability, not correctness, and say nothing about other systems.
- **Procedural safeguards.** The commands enforce the order of the steps, one opening and one completed scoring. They cannot stop a person with the files from reading them, deleting the local journal or using other code. That each approval was real rests on the owner.
- **"Before any holdout result was read"** refers to the experiment commands. The data preparation step had read all seasons earlier, and the results are public.
- **Reviews** used the archives. They did not include raw match results or forecasts for single matches, and they are not an outside replication.
- A hash shows that a file has not changed since. It does not show that its contents are right.
