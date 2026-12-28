# M3 Stage D: how the real-data runs were made, checked and kept

The goals models were run on the validation seasons on 2026-12-28, following a protocol accepted before the first run. The results are in `results/m3_goals_models.md`. No selection-holdout or final-test result was read. This note names the evidence that is kept outside the repository.

## Protocol and commands

| | |
| --- | --- |
| Source commit | `dc9c74a7106e4c42c702c0df5213ff2dbfed48e2` |
| Protocol, version 1 | SHA-256 `1c664206c66f4bec5363d352a6256747f0e553f0b79d27148c6e38488bf7a302` |
| Protocol, version 2 | SHA-256 `16808b8b1cee664cfa00d1cf4d5083487127d5350003eddfc592649b8ccd6adf` |
| Final execution ledger | SHA-256 `9c33f495153bdd27d54ff643a945a46becb1786c611197769123b51058e43636` |
| Prescribed commands | 252: each started once and finished once |

| Stage | Commands | What they did |
| --- | --- | --- |
| 1 | 48 | 24 fixed configurations for each goals family |
| 2 | 4 | One selection for each family, each rechecked |
| 3 | 10 | Two season-ahead 1X2 runs and four over/under runs, the latter rechecked |
| 4 | 64 | 29 saved comparisons, each rechecked, and six printed over/under comparisons |
| 5 | 126 | Three calibration reports and 60 diagnostic replays, each rechecked |

## The stop at the end of Stage 1

This was an administrative stop, not a failed experiment.

- **What happened:** all 48 commands had finished. The execution script then checked that no file outside `experiments/` had changed, and stopped by mistake. It had removed a leading space from Git's output and so misread the path of `experiments/index.csv`.
- **Correction:** the script now reads Git's output in a form that keeps every character. Version 2 of the protocol changed three administrative fields. The 252 commands, their order and the scientific content are identical.
- **Recovery:** the closing check was repeated under version 2. All 48 finished commands were skipped, no model was fitted again, and every record and forecast stayed byte-identical.
- **Record:** the ledger still contains the stop. Both protocols, the original script and the incident evidence are kept.

## Gates and reviews

Each gate names the hash of the one before it. The next stage started only after an independent review and the owner's approval.

| Gate | Gate record SHA-256 | Review archive SHA-256 |
| --- | --- | --- |
| 0 | `ed9efabcae561deb43f25627b36c26ad2644bcf7ca3c5d830c173d76a8a60277` | Reviewed with the Stage 1 archives |
| 1 | `95a14168fe9523c8d346e942497475ebde58fba5e2ae349c70e98465587260ca` | `ff401543fd636c1e27f2f5e717d7dbd7f617044440d3293e2df5360b7283912a` |
| 2 | `99ecc400e25836652e1dcbce8c2976fa47d2c70081b411c287cafdafff40bb87` | `af193509f0ffe3ac7d9c9ac3136d5ecdff825445e713bb374cb76fd5d7a5af56` |
| 3 | `5ec0902a0400426ab290d92ac86d30ba2b05d786132b4fae00c151988f068ab3` | `608878ba0fe50d2c3b88cacfeaebfd81cabd05f8674bae923861e26cd5b0ec15` |
| 4 | `c31e4d07b8b93d2d8c553ef21e73e5ab68334f88eadfc47c363d56e9b8093722` | `a088df5151a174e5a325412edfce8f4bf89ccec0e8be5f7384fc47504406b139` |
| 5 | `0a31fc99419d476968b698960cc56af1150a38d0f1701ae8400e6f006bbd9655` | `e8d2036d99652c9a6e27d592ecab7ca4ad44bf32d3565af69634598b57718431` |

Other archives: protocol review `51385d80967fedd8eddfb04f61e38ddd0d0d1de8e2a3eb19689ff49782955874`; Stage 1 stop `1463bdf85eb3fde004c7eebd6aa84d07f26ec96092535b3eb2bbf33d87c165bd`; script correction `3007beeb9d1c3ea8d20c57aa01b88a0bb5130043911b2f703f8f5c82ae7c075c`.

What the reviews reproduced, and what they did not, is listed in the results report.

## What is published and what stays local

The 89 evidence files were published in commit `2ae4f878b0b2a370879aec00386cbc6fd5224a0a`. The rules are in D-067.

| Evidence | Published | Reason |
| --- | --- | --- |
| Run records, selections, comparisons, over/under runs, calibration reports, index | Yes | Aggregates only (D-035, D-061, D-062, D-064, D-065) |
| Forecast tables | No | Probabilities for single matches (D-035) |
| 60 diagnostic records | No | Probabilities and team strengths for single dates (D-063). The report gives aggregate summaries and the sampled ρ values with their dates, as D-067 allows |
| Six over/under comparison files | No | There is no saved comparison format (D-064). The differences follow from the four published run records |
| Protocols, scripts, ledger, logs, gate records, incident evidence | No | They contain paths of the local computer. Their hashes are above |

A hash shows that a file has not changed since. It does not show that its contents are right.
