"""Fit a portable car/truck decision rule from cumulative reviewed detections.

Input is a local JSON list. Each row has a unique image SHA, route, split
(fit or check), reviewed label (2 or 7), box and original detections.
Never use the winning detector class as the reviewed label. Output contains
only the policy and aggregate results, not images or route identifiers.
"""
import argparse
import itertools
import json
from pathlib import Path
import re

from .core import iou
from .profile import filter_detections, validate_car_truck_tie


def predict(row, rules):
    matches = [(iou(d['box'], row['box']), d['class_id'])
               for d in filter_detections(row['det'], rules) if d['class_id'] in (2, 5, 7)]
    overlap, label = max(matches, default=(0, None))
    return label if overlap >= .5 else None


def compare(rows, baseline, rules):
    counts = dict(targets=len(rows), before=0, after=0, corrected=0, regressed=0, trucks=0, retained_trucks=0)
    for r in rows:
        old = predict(r, baseline) == r['label']
        new = predict(r, rules) == r['label']
        counts['before'] += old
        counts['after'] += new
        counts['corrected'] += new and not old
        counts['regressed'] += old and not new
        counts['trucks'] += r['label'] == 7
        counts['retained_trucks'] += r['label'] == 7 and new
    return counts


def refinement_grid(baseline):
    """Refine a prior tie rule without changing its aspect limits or score floor."""
    if not baseline.get('vehicle_duplicate_filter') or 'car_truck_tie' not in baseline:
        raise ValueError('Refinement requires an enabled prior car/truck tie rule')
    prior = baseline['car_truck_tie']
    validate_car_truck_tie(prior)
    for step in (0, 8, 16):
        width = prior['min_width'] - step
        if width < 64:
            continue
        for gap in (prior['max_gap'], round(prior['max_gap'] + .01, 10)):
            if gap <= .10:
                yield dict(prior, min_width=width, max_gap=gap)


def fit(rows, baseline, *, refine=False):
    training, check = [], []
    seen = set()
    for r in rows:
        if (not r['route'] or r['split'] not in ('fit', 'check') or r['label'] not in (2, 7)
                or not re.fullmatch('[a-f0-9]{64}', r['sha']) or r['sha'] in seen
                or r.get('reviewed') is not True):
            raise ValueError('Need unique reviewed car/truck examples with routes')
        seen.add(r['sha'])
        (training if r['split'] == 'fit' else check).append(r)
    if {r['route'] for r in training} & {r['route'] for r in check}:
        raise ValueError('Split the examples by route before fitting')
    if any({r['label'] for r in group} != {2, 7} for group in (training, check)):
        raise ValueError('Both splits need reviewed cars and real trucks')
    best = None
    # First maximize new correct classifications without losing any existing
    # correct targets. Prefer narrower margins and stronger evidence on ties.
    grid = itertools.product((80, 96, 120, 128, 144, 160), (1.15, 1.2, 1.25), (1.4, 1.45, 1.5),
                             (.4, .42, .45), (.02, .04, .06, .08))
    candidates = (refinement_grid(baseline) if refine else
                  (dict(min_width=w, min_aspect=lo, max_aspect=hi, min_car_score=s, max_gap=g)
                   for w, lo, hi, s, g in grid))
    for tie in candidates:
        validate_car_truck_tie(tie)
        candidate = dict(baseline, car_truck_tie=tie)
        stats = compare(training, baseline, candidate)
        if stats['regressed'] or not stats['corrected']:
            continue
        key = (stats['corrected'], -tie['max_gap'], tie['min_car_score'], tie['min_width'],
               tie['min_aspect'], -tie['max_aspect'])
        if best is None or key > best[0]:
            best = key, candidate, stats
    if best is None:
        raise ValueError('No non-regressing improvement on training examples')
    _, candidate, stats = best
    held = compare(check, baseline, candidate)
    return dict(rules=candidate, fit=stats, check=held,
                passed=bool(held['corrected'] and not held['regressed']),
                scope='Reviewed targets only. Check every changed example before publishing.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('reviews', type=Path)
    parser.add_argument('prior_profile', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--refine', action='store_true',
                        help='Try two smaller width steps and one gap step from an existing rule')
    args = parser.parse_args()
    from .profile import load_profile
    result = fit(json.loads(args.reviews.read_text(encoding='utf-8')), load_profile(args.prior_profile)['rules'],
                 refine=args.refine)
    with args.report.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2)
    if not result['passed']:
        raise SystemExit('Held-out targets did not improve without losses')


if __name__ == '__main__':
    main()
