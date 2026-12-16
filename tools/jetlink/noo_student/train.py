"""Offline distillation and held-drive evaluation. Does not connect to a car."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .features import FEATURE_COUNT, HORIZON, ODD, MOTION_COUNT, baseline

SEED = 161210
STEPS = 1200
WARMUP = 700
SCALE = np.array([.5, 1.4, 3., 5., .14, .55, 1.5, 3., 1., 1.5, 2.5, 3.5], np.float32)


class Student(nn.Module):
  def __init__(self):
    super().__init__()
    self.net = nn.Sequential(nn.Linear(FEATURE_COUNT, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 15))

  def forward(self, x):
    return self.net(x)


def targets(d):
  # Desire classes 1 and 2 are turns. Preserve the remainder as other, never call it straight.
  p = d['desire'].astype(np.float32)
  p /= p.sum(1, keepdims=True)
  return np.stack((p[:, [0,3,4,5,6,7]].sum(1), p[:,1], p[:,2]), axis=1)


def mirror(x, y, p):
  rx, ry = x.copy(), y.copy()
  rx[:, ODD] *= -1
  ry[:, 4:8] *= -1
  return np.vstack((x, rx)), np.vstack((y, ry)), np.vstack((p, p[:, [0, 2, 1]]))


def fit(d, prior, with_route):
  torch.manual_seed(SEED)
  x = d['x'].copy()
  if not with_route:
    x[:, MOTION_COUNT:] = 0
  y = (d['y'] - baseline(x)) / SCALE
  p = targets(d)
  train, dev = d['split'] == 0, d['split'] == 1
  xx, yy, pp = mirror(x[train], y[train], p[train])
  mean, std = xx.mean(0), np.maximum(xx.std(0), .07)
  convert = lambda a: torch.from_numpy(np.clip((a - mean) / std, -6, 6))
  a, b, c = convert(xx), torch.from_numpy(yy), torch.from_numpy(pp)
  va, vb, vc = convert(x[dev]), torch.from_numpy(y[dev]), torch.from_numpy(p[dev])
  # Spend gradient steps on actual turns without resampling evaluation or changing the split.
  weights = 1 + 1.5 * (1 - c[:, 0])
  model = Student()
  opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.02)
  best = float('inf')
  log = []
  gen = torch.Generator().manual_seed(SEED + 1)
  # Only measured motion from the separate older drives. No synthetic turn label.
  old = np.zeros((len(prior['x']), FEATURE_COUNT), dtype=np.float32)
  old[:, :MOTION_COUNT] = prior['x']
  ar, br, _ = mirror(old, (prior['y'] - baseline(old)) / SCALE, np.zeros((len(old), 3)))
  pa, pb = convert(ar), torch.from_numpy(br)
  pa[:, MOTION_COUNT:] = 0.
  for step in range(WARMUP):
    idx = torch.randint(len(pa), (256,), generator=gen)
    opt.zero_grad(set_to_none=True)
    loss0 = F.smooth_l1_loss(model(pa[idx])[:, :12], pb[idx], beta=.4)
    loss0.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
    opt.step()
  opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.02)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.00015)

  def loss(z, t, probs):
    h = F.smooth_l1_loss(z[:, :12], t, reduction='none', beta=.4)
    return .5*h[:, :4].mean(1) + h[:, 4:8].mean(1) + .4*h[:, 8:12].mean(1) + .4*F.cross_entropy(z[:, 12:], probs, reduction='none')

  for step in range(1, STEPS + 1):
    idx = torch.randint(len(a), (256,), generator=gen)
    opt.zero_grad(set_to_none=True)
    batch = a[idx].clone()
    # Mask entire navigation context on half of samples to avoid memorising a handful of roads.
    batch[torch.rand(len(batch), generator=gen) < .5, MOTION_COUNT:] = 0.
    err = (loss(model(batch), b[idx], c[idx]) * weights[idx]).mean()
    err.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
    opt.step()
    sched.step()
    if step % 50 == 0:
      with torch.no_grad():
        score = loss(model(va), vb, vc).mean().item()
      log.append([step, err.item(), score])
      if score < best:
        best_step, best, saved = step, score, copy.deepcopy(model.state_dict())
  model.load_state_dict(saved)
  model.eval()
  return model, mean, std, dict(selected_step=best_step, dev_loss=best, history=log)


def trained_outputs(fit_result, x):
  model, mean, std, _ = fit_result
  with torch.no_grad():
    z = model(torch.from_numpy(np.clip((x - mean) / std, -6, 6)))
    return z[:, :12].numpy() * SCALE + baseline(x), torch.softmax(z[:, 12:], 1).numpy()


def metrics(y, p, pred, prob, mask):
  diff = np.abs(y[mask]-pred[mask])
  result = {'frames':int(mask.sum()),'mae_x_m':diff[:, :4].mean(0).tolist(),'mae_y_m':diff[:, 4:8].mean(0).tolist(),
            'p95_y_m':np.percentile(diff[:, 4:8], 95, axis=0).tolist(),'mae_v_m_s':diff[:, 8:].mean(0).tolist()}
  if prob is not None:
    aa, bb = p[mask].argmax(1), prob[mask].argmax(1)
    cm = np.bincount(aa*3+bb, minlength=9).reshape(3,3)
    fs = 2*np.diag(cm) / np.maximum(1, cm.sum(0) + cm.sum(1))
    result.update(brier=float(((p[mask]-prob[mask])**2).sum(1).mean()), turn_confusion=cm.tolist(),
                  macro_f1=float(fs.mean()), turn_f1=fs[1:].tolist())
  return result


def run(labels, motion_file, out, package):
  torch.set_num_threads(1)
  torch.use_deterministic_algorithms(True)
  with np.load(labels, allow_pickle=False) as f:
    d = {k:f[k] for k in f.files}
  assert set(d['split']) == {0,1,2}
  assert all(np.isfinite(d[k]).all() for k in ('x','y','desire'))
  with np.load(motion_file, allow_pickle=False) as f:
    prior = {k:f[k] for k in f.files}
  old_drives = {s.rsplit('--',1)[0] for s in prior['segments']}
  assert not old_drives.intersection(s.rsplit('--',1)[0] for s in d['segment'])
  base = fit(d, prior, False)
  net = fit(d, prior, True)
  model, mean, std, _ = net
  w = dict(mean=mean, std=std, scale=SCALE)
  for i, m in enumerate(model.net[::2]):
    w[f'w{i}'] = m.weight.detach().numpy().T.copy()
    w[f'b{i}'] = m.bias.detach().numpy()
  np.savez(package / 'student.npz', **w)
  info = dict(seed=SEED, steps=STEPS, parameters=sum(p.numel() for p in model.parameters()), labels_sha256=hashlib.sha256(labels.read_bytes()).hexdigest(),
              weights_sha256=hashlib.sha256((package / 'student.npz').read_bytes()).hexdigest(),
              split=[int(sum(d['split']==i)) for i in range(3)],horizon_s=HORIZON.tolist(),
              route=net[3], motion=base[3], evaluation={})
  info.update(pretrain_steps=WARMUP, pretrain_examples=len(prior['x']), pretrain_drives=len(old_drives),
              pretrain_sha256=hashlib.sha256(motion_file.read_bytes()).hexdigest())
  test = d['split']==2
  x, y, p = d['x'][test], d['y'][test], targets(d)[test]
  mask = {'all':np.ones(len(y), bool), 'near_60m':d['metres'][test]<=60.,
          'bending_3s':np.abs(y[:,6])>=2, 'early_turn':(d['metres'][test]<=60.) & (np.abs(x[:,2]/5.)<.04)}
  blank = x.copy()
  blank[:,MOTION_COUNT:] = 0.
  full = trained_outputs(net, x)
  motion = trained_outputs(base, blank)
  for name, (pred, prob) in {'route':full,'motion':motion,'constant_yaw':(baseline(x),None)}.items():
    info['evaluation'][name] = {k:metrics(y,p,pred,prob,m) for k,m in mask.items() if m.any()}
    print(name,info['evaluation'][name]['all'],flush=True)
  info['unseen_cues'] = sorted(set(d['cue'][test].tolist()) - set(d['cue'][d['split']==0].tolist()))
  info['test_by_record'] = {}
  for seg in sorted(set(d['segment'][test])):
    m = d['segment'][test]==seg
    info['test_by_record'][seg] = {k:metrics(y,p,a,b,m) for k,(a,b) in {'route':full,'motion':motion}.items()}
  np.savez_compressed(out/'evaluation-private.npz',x=x,y=y,p=p,pred=full[0],prob=full[1],motion=motion[0],motion_prob=motion[1])
  (out/'training.json').write_text(json.dumps(info, indent=2, allow_nan=False))
  print(info['parameters'],info['weights_sha256'],net[3]['selected_step'],base[3]['selected_step'])


if __name__ == '__main__':
  ap = argparse.ArgumentParser()
  ap.add_argument('labels',type=Path)
  ap.add_argument('motion',type=Path)
  ap.add_argument('out',type=Path)
  ap.add_argument('package',type=Path)
  a = ap.parse_args()
  run(a.labels, a.motion, a.out, a.package)
