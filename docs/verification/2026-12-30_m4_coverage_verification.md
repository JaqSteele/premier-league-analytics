# M4 coverage investigation: verification record

Checked on 2026-12-30 from stored metadata only. No request was made to the provider, and no price or result was read.

| Evidence | SHA-256 |
|---|---|
| Approved archive | `a5a8d6adf51bee27980c6e19ba3d372caac9f5e77779613a0e9dd205584c8bf7` |
| Executed plan hash | `6525fbd6d591bdbcc0ca9cc92e101600c70d2b09a2852eec59cf944fafb4e8c5` |
| Sample ordering | `145d42a0b40b6db30a99ce9a4191de5d5b51f05d96c79493ad1e790e26286faf` |
| Journal (kept private) | `b899a9f457707ce1263fabb651f5d3a84d6645ddd29462c814681bdbc4b53847` |

## Execution history

| Step | Time (UTC, 2026-12-30) | Credits used on the account |
|---|---|---|
| Journal created | 01:08:43 | |
| Pilot opened | 01:10:20 | 0 |
| Sample size fixed at 120; pilot costs 1, 1, 1, 1 | 01:11:30 | 6 |
| Main run opened | 01:11:37 | 6 |
| Last answer | 01:13:43 | 341 |

The journal has 686 entries: 1 creation, 2 sessions, 1 size decision, 341 requests and 341 answers. There is no halt, account problem, retry, repeated request or unsettled charge. It holds no price, score, outcome or handicap field.

## Independent recalculation

A separate program wrote the published rules again and shares no code with the collection script. All 24 checks passed, and eight deliberately altered copies of the journal were all rejected. The checks cover:

- the plan hash, the full hash chain and the order of events;
- the ordering of all 1,520 fixtures, rebuilt from fixture columns only, and the 120 chosen;
- the size decision and the exact sequence of all 341 requests;
- 120 of 120 events matched once, with home and away the right way round;
- the three ages, with no snapshot or read time later than the request;
- exchanges, panel membership and order, coverage by season and block, named sources and verdict;
- credits: 102 event requests and 239 market requests at 1 credit each, all planned.

341 is one below the planned 342, because the kickoff conflict meant one near-closing request was not made.

## Discrepancies

1. **Older Betfair key.** The first version of the recalculation classed one more source as an exchange than the script's report. In 2020-21 the provider used the key `betfair`, always with a lay market. The script's panel rule looks at final-test seasons only, so excluding it from that list is correct, but its named-source table shows 0 of 30 for Betfair Exchange in 2020-21, where the older key was listed for 30 at both times (23 fresh at the cutoff, 30 near closing). The comparison was then limited to the same seasons as the rule. **No effect on the panel, coverage or verdict.**
2. **Kickoff differences.** Two of 120 fixtures differ from the project's kickoff times: one by 30 minutes (excluded near closing) and one by exactly 15 minutes (kept). Both follow the fixed rules and were not reclassified.

The other 118 kickoff times agree exactly when the project's times are read as UK local time. This supports that reading, but open question Q11 remains for the owner to decide.
