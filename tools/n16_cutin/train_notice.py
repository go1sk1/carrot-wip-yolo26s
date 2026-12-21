"""Fit a local advisory model on reviewed vehicle tracks. Never write to a device."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .fusion import DECISION_SCHEMA, notice_features, notice_model_id


def fit(rows):
  """L2 logistic regression. Each class has half the mass, split evenly between cases."""
  counts = Counter(r['case'] for r in rows)
  classes = {y: {r['case'] for r in rows if r['label'] is y} for y in (False, True)}
  if not all(classes.values()) or classes[False] & classes[True] or len({r['sample'] for r in rows}) != len(rows):
    raise ValueError('Need distinct, consistently labelled cases in both classes')
  if any(type(r['label']) is not bool or not r['group'] or not r['case'] or not r['sample'] for r in rows):
    raise ValueError('Missing case, group, sample or binary label')
  for case in counts:
    if len({r['group'] for r in rows if r['case'] == case}) != 1:
      raise ValueError('A case cannot span evaluation groups')
  x = np.array([notice_features(r['track']) for r in rows])
  y = np.array([not r['label'] for r in rows], dtype=float)
  weights = np.array([.5 / counts[r['case']] / len(classes[r['label']]) for r in rows])
  penalty = np.diag([0., .04, .04])
  coeff = np.zeros(3)
  for _ in range(40):
    p = 1. / (1. + np.exp(-x @ coeff))
    grad = x.T @ (weights * (p - y)) + penalty @ coeff
    hess = x.T @ ((weights * p * (1. - p))[:, None] * x) + penalty
    coeff -= np.linalg.solve(hess, grad)
    if np.max(np.abs(grad)) < 1e-11:
      break
  else:
    raise ValueError('Fit did not converge')
  return [round(float(c), 10) for c in coeff]


def predict(rows, coeff):
  values = np.array([notice_features(r['track']) for r in rows]) @ np.array(coeff)
  return [dict(sample=r['sample'], cutin=r['label'], score=round(float(s), 6))
          for r, s in zip(rows, 1. / (1. + np.exp(-values)), strict=True)]


def train(rows):
  weights = fit(rows)
  if min(weights[1:]) <= 0 or max(map(abs, weights)) > 5:
    raise ValueError('Unexpected geometric response. Review labels and keep the previous model.')
  folds = []
  for group in sorted({r['group'] for r in rows}):
    test = [r for r in rows if r['group'] == group]
    coeff = fit([r for r in rows if r['group'] != group])
    folds.append(dict(held_group=group, weights=coeff, predictions=predict(test, coeff)))
  model = dict(schema='notice-geometry-v1', weights=weights, id=notice_model_id(weights))
  return model, dict(folds=folds, training=predict(rows, weights))


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument('reviewed', type=Path)
  cli.add_argument('output', type=Path)
  cli.add_argument('--decision', action='store_true', help='Export a separately identified fusion model for offline validation')
  args = cli.parse_args()
  model, report = train(json.loads(args.reviewed.read_bytes())['train'])
  output = 'notice-v1.json'
  if args.decision:
    model.update(schema=DECISION_SCHEMA, id=notice_model_id(model['weights'], DECISION_SCHEMA))
    output = 'decision-v2.json'
  args.output.mkdir(parents=True, exist_ok=False)
  for name, data in [(output, model), ('evaluation.json', report)]:
    (args.output / name).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf8')


if __name__ == '__main__':
  main()
