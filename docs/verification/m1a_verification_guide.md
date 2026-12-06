# M1-A verification guide

M1-A checks a sample of 80 matches from the openfootball dataset against an independent source. It closes open question Q14.

## Files

| File | Role | Edited by hand? |
| --- | --- | --- |
| `m1a_spot_check_sample.csv` | The immutable sample: 80 matches with our dataset's values. | Never |
| `m1a_spot_check_metadata.json` | How the sample was made: seed, method, raw snapshot hash, Git state, and the CSV's SHA-256. | Never |
| `m1a_verification_results.csv` | What external sources showed for each sampled match. | Yes |
| `m1a_reference_team_aliases.csv` | Reference-source team names that cannot be matched automatically, mapped to our `team_id`. | Yes, when needed |

**The results file is authoritative.** The metadata describes the original sample-generation design, in which reference values would be entered in the sample's own `ref_*` and outcome columns. That workflow was replaced before any verification began: the separately approved results file is now the authoritative record of verification outcomes. The sample's `ref_*` and outcome columns stay empty and `pending` for good, and the sample and metadata are not rewritten, so their recorded hashes stay valid. See `2026-12-06_m1a_workflow_clarification.md`.

**How the files link.** Each results row links to one sample row by `match_id`, and `sample_no` must agree. The results file never repeats the sample's factual fields (season, date, teams, scores); the validator compares against the sample directly.

## Results columns

| Column | Meaning |
| --- | --- |
| `sample_no` | Row number in the sample (1–80); must agree with the sample. |
| `match_id` | Linking key; each sampled match appears exactly once. |
| `verification_status` | One of the four statuses below. |
| `primary_source` | `premierleague.com` when the official site was consulted. |
| `primary_source_url` | The official match page actually visited, copied from the address bar. |
| `secondary_source` | `wikipedia`, only if Wikipedia was used. |
| `secondary_source_url` | A permanent revision link (`...?oldid=...`) to the Wikipedia page used. |
| `ref_match_date` | Date shown by the source, `YYYY-MM-DD`. |
| `ref_home_team`, `ref_away_team` | Team names as shown by the source. |
| `ref_ft_home_goals`, `ref_ft_away_goals` | Full-time goals as shown by the source. |
| `discrepancy_fields` | Facts that differ from the sample, separated by `;`, from: `match_date`, `home_team`, `away_team`, `ft_home_goals`, `ft_away_goals`. |
| `checked_by`, `checked_on` | Who checked, and the date of the check (`YYYY-MM-DD`). |
| `notes` | Anything else the record needs (see the rules below). |

## Statuses

| Status | Meaning |
| --- | --- |
| `pending` | Not yet checked. Reference, source and check fields are empty; `notes` may hold a remark, for example that the site was down. |
| `confirmed` | All five facts were established from a source and all agree with the sample. Wikipedia alone may support this only when the official site cannot establish the facts; `notes` must then say why the official site was insufficient and which facts Wikipedia established. |
| `discrepancy` | All five facts were established, and at least one differs from the sample. |
| `unable_to_verify` | The available sources could not establish all five facts well enough. `notes` must explain why. A URL is not required (the site may have been unreachable), but any source actually visited must be recorded. Facts that were established may still be recorded, and any that differ must be listed in `discrepancy_fields`. |

## Source rules

1. **Primary source.** The official Premier League website. Find the match through the site's own navigation, and record the URL of the page actually visited. Never build a URL from a pattern.
2. **Secondary source.** Wikipedia, only for facts the official site cannot establish. Record a permanent revision link (*Tools → Permanent link*).
3. **Every source consulted is recorded.** If the primary source was unavailable or incomplete, say so in `notes`.
4. **Only record what a page shows.** Never record a fact as coming from the official site unless its page actually showed it. When facts come from different sources, say in `notes` which came from where.
5. **Conflicts.** If both sources show a fact and they disagree, keep the official site's value and describe the conflict in `notes`.
6. **Time zones.** Do not assume one if the source does not state it. Note the time zone shown, if any.
7. **Rearranged fixtures.** Verify the date the match was actually played, not the originally scheduled date.
8. **No inference.** Never infer a missing date or score. Leave the field empty and use `unable_to_verify` if needed.
9. **Teams are compared as clubs, not spellings.** `ref_home_team` and `ref_away_team` always hold the names exactly as the source displays them, never a `team_id`. The validator resolves each name to a club internally:
   - Differences in case, punctuation, `&`/`and` and `FC`/`AFC` are ignored when matching against the club names in the sample (for example "Wolverhampton Wanderers F.C." matches "Wolverhampton Wanderers").
   - Any other name (for example "Wolves" or "Spurs") must be mapped explicitly in `m1a_reference_team_aliases.csv` to a `team_id` that appears in the sample.
   - Unknown names are rejected, never guessed.
   - Two clubs whose names normalise alike are reported, never merged.
   - A club on the wrong side (home and away swapped), or a different club altogether, is a discrepancy.
10. **Nothing is silently changed.** The sample, its metadata and the source data are never edited. A difference is recorded as a discrepancy, never corrected.

## Validating

From the repository root:

```powershell
uv run python scripts/validate_m1a_results.py
```

The validator only reads files and never writes. It checks:

- The sample is unchanged: its SHA-256 matches the metadata.
- Both files have 80 rows, and every `match_id` appears exactly once with the right `sample_no`.
- The results columns are exactly those above, and no sample facts are duplicated.
- Statuses are valid, and each status has the fields it requires and none it forbids.
- Source URLs are on the right sites, and Wikipedia links are permanent revision links.
- Dates and goals are well-formed.
- Every reference team name is a displayed name (not a `team_id`) that resolves to a club, and every alias points at a club in the sample.
- `discrepancy_fields` lists exactly the facts that differ from the sample.

It prints counts by status, then either `OK` or every problem found. The exit code is 1 if there are problems.

## Working in batches

Work through 8 batches of 10 matches (two seasons each, in sample order). After each batch:

1. Run the validator.
2. Review the batch.
3. Commit it, for example "data: M1-A verification batch 1 (2010-11, 2011-12)".

Edit the CSV in a text editor. Spreadsheet programs can silently reformat dates.
