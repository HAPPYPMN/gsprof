"""Recompute coverage from the audited ledger; never infer or upgrade evidence.

Usage: python scripts/rebuild_evidence_coverage.py [--check] [--plot]
N/A is excluded per metric. Joint predicates require every field to be
applicable and available; they do not imply matched experimental settings.
"""
from pathlib import Path
import argparse
import csv
import io
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
AVAILABLE = {'Reported', 'Reproduced by this survey'}
ALLOWED = AVAILABLE | {'Applicable but unavailable', 'N/A'}


def read(name):
    with (DATA / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def joint_studies(ledger, joint):
    """A paper is original-only when every required field is paper-reported."""
    keys = [k + '_status' for k in joint['required_metrics'].split('+')]
    applicable = [r for r in ledger if all(r[k] != 'N/A' for k in keys)]
    available = [r for r in applicable if all(r[k] in AVAILABLE for k in keys)]
    reported = [r for r in available if all(r[k] == 'Reported' for k in keys)]
    return applicable, available, reported


def aggregate(ledger, metrics, joints):
    assert len({r['ref_id'] for r in ledger}) == len(ledger), 'Duplicate paper'
    for metric in metrics:
        key = metric['metric']
        assert all(r[key + '_locator'].strip() for r in ledger)
        counts = Counter(r[key + '_status'] for r in ledger)
        assert not counts.keys() - ALLOWED, counts
        reported = counts['Reported']
        reproduced = counts['Reproduced by this survey']
        unavailable = counts['Applicable but unavailable']
        applicable = len(ledger) - counts['N/A']
        assert applicable == reported + reproduced + unavailable
        assert applicable > 0
        metric.update(reported_n=reported, reproduced_n=reproduced,
                      unavailable_n=unavailable, not_applicable_n=counts['N/A'],
                      available_n=reported+reproduced, applicable_n=applicable,
                      available_percent=round(100*(reported+reproduced)/applicable, 1),
                      reported_percent_of_applicable=round(100*reported/applicable, 1),
                      reproduced_percent_of_applicable=round(100*reproduced/applicable, 1),
                      unavailable_percent_of_applicable=round(100*unavailable/applicable, 1))
    for joint in joints:
        applicable, available, _ = joint_studies(ledger, joint)
        joint.update(available_n=len(available), applicable_n=len(applicable),
                     available_percent=round(100*len(available)/len(applicable), 1),
                     available_ref_ids=';'.join(r['ref_id'] for r in available),
                     applicable_ref_ids=';'.join(r['ref_id'] for r in applicable))
    return metrics, joints


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--plot', action='store_true')
    args = ap.parse_args()
    names = ['ch7_reporting_coverage_counts.csv', 'ch7_joint_evidence_coverage.csv']
    expected = aggregate(read('ch7_reporting_coverage.csv'), *[read(n) for n in names])
    for name, rows in zip(names, expected):
        stream = io.StringIO(newline='')
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
        if args.check:
            assert list(csv.DictReader(io.StringIO(stream.getvalue()))) == read(name), name
        else:
            (DATA / name).write_bytes(stream.getvalue().encode('utf-8'))
    if args.plot:
        from figure_theme import apply_style
        from plot_survey_figures import plot_fig14
        apply_style()
        plot_fig14()
    print('PASS: per-metric and joint coverage verified' if args.check else 'Coverage regenerated')


if __name__ == '__main__':
    main()
