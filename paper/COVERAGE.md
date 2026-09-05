# Evidence coverage audit (reviewer issue 6)

The complete [62-paper matrix](data/ch7_reporting_coverage.csv) records eight
metric types, one status and one primary-source locator per paper and metric.
Each row also records its inclusion reason, primary source, manuscript location
and notes. It is the input of Figure 9, not a table transcribed from its bars.

## Selection and scope

This is an explicitly audited subset of the survey, not a random sample or
an estimate of the entire 3DGS literature. The original 58 records were retained
and four newly discussed works were added: Faster-GS (ref96), Splaxel (ref97),
TideGS (ref98), and Nebula (ref99). Old rows and classifications were preserved.
The criteria are discussion in the target efficiency chapters, verifiable
primary full text or official supplement, and at least one quantitative
system-efficiency result. The earlier audit excluded ORANGE, GSArch and IRIS
when a readable primary source could not be verified; exclusion is not a
missing-metric code. Bibliography reference keys are local stable identifiers,
not printed citation numbers.

The matrix therefore supports statements about this audited subset. Selection
can favor accessible and quantitatively evaluated works; the denominator must
not be replaced by the whole bibliography. The repository keeps the historical
selection basis rather than silently pretending to conduct a new systematic
search or reclassifying old papers during this release.

## Coding rules

| CSV status | Meaning | Included in applicable denominator? |
|---|---|---|
| Reported | Numerical evidence in the primary paper/supplement | Yes |
| Reproduced by this survey | Numerical evidence supplied by this survey | Yes |
| Applicable but unavailable | Relevant to the audited scope, but no qualifying value verified | Yes |
| N/A | Outside the coded task or claimed evaluation scope | No |

Each N/A has a field-specific reason in its locator column. Static Gaussian
population and compressed file size count as representation evidence, not
automatically per-frame workload or runtime traffic. Stage timing requires a
named stage/kernel breakdown; total training iteration time alone is not a
stage breakdown. Runtime memory capacity and transferred bytes share a broad
availability category here, but are not interchangeable quantitative measures.
Power is applicable when the work claims or evaluates electrical efficiency;
software work without such a claim is not marked missing merely because power
could theoretically be measured. Training/online-state applicability follows
the task covered by the study.

For the new rows, Faster-GS workload evidence is survey-reproduced; TideGS's
whole-iteration measurements do not supply missing stage timing. Nebula's
modeled energy remains qualified as modeled in its locator/notes.

## Exact denominators

Availability counts Reported or Reproduced, with N/A excluded. Original statuses
remain visible, so users can separately count paper-only reporting.

| Metric | Available/applicable | Percent |
|---|---:|---:|
| Quality | 59/59 | 100.0% |
| Representation | 28/28 | 100.0% |
| Workload | 43/62 | 69.4% |
| Stage timing | 43/62 | 69.4% |
| End-to-end | 61/62 | 98.4% |
| Memory/traffic | 40/62 | 64.5% |
| Power/energy | 17/20 | 85.0% |
| Training/online state | 31/40 | 77.5% |

| Joint predicate | Available/applicable | Percent |
|---|---:|---:|
| A: Quality + E2E | 58/59 | 98.3% |
| B: A + Workload | 41/59 | 69.5% |
| C: B + Stage | 32/59 | 54.2% |
| D: B + Memory/traffic | 34/59 | 57.6% |

The [joint CSV](data/ch7_joint_evidence_coverage.csv) lists both numerator and
denominator paper IDs. Thus 98.4%/98.3% and 69.4%/69.5% are different predicates,
not rounding variants of one statistic. Co-availability means the required
fields occur somewhere in the paper or survey reproduction. It does not prove
that they share one configuration or establish a causal relationship.

Verify all statuses and counts without changing files:

```text
python paper/scripts/rebuild_evidence_coverage.py --check
python scripts/rebuild_paper_records.py --output-dir build/records
```

This release publishes the audit materials; it does not change Figure 9,
its layout, its values, or the paper's coverage prose.
