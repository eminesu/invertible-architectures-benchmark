"""FR3 Task 2, Part 3: fine-tune a trained FMPE or cFMPE run for a few more epochs with its own loss and data.

    .venv/Scripts/python.exe experiments/finetune_fmpe.py fr3_6d_fmpe_e300_s0 --epochs 5 --lr 1e-5 --device cuda

Starts from experiments/runs/<run>/model.pt and writes experiments/runs/<run>_ft<E>e_lr<lr>/ (config.json,
log.csv, summary.json, model.pt). <run> itself is never changed. The fine-tuned run is evaluated like any
other run (experiments/evaluate_fmpe.py, experiments/evaluate_conditional_fmpe.py).

The fine-tuning keeps everything of the run except the schedule:
- the same flow-matching loss and training data. The data is rebuilt from the run's data seed and its sha256
  is checked against the run's config.json, or against the Task 1 Part C record for seed-0 runs. The
  normalisation is checked against the checkpoint's.
- the same batch size, weight decay and gradient clip.
- Adam, as in the run. The run kept no optimizer state and its cosine schedule ended at lr 0. So first
  --fill-epochs epoch(s) run at lr 0. They fill Adam's moment estimates and do not move the weights (checked).
- then the lr follows a cosine from --lr to 0 over --epochs epochs.
- the validation loss with the training script's fixed noise is logged before fine-tuning and after every
  epoch. The value before should equal the run's last logged validation loss.

--fresh-data (Part 3b) changes one thing: each fine-tuning epoch e (from 0) trains on a new training set of
the run's size, drawn like the run's own from data seed FRESH_SEED_BASE + e (generator seed 10000 + it, as
in the training scripts). The lr-0 fill, the validation loss and the normalisation stay the run's own.
Output: <run>_ft<E>e_lr<lr>_fresh. Each set's seed and sha256 are written to summary.json.
"""

import argparse
import copy
import csv
import json
import math
import os
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from experiments.train_fmpe import RUNS, array_sha256, pick_device

ROOT = Path(__file__).resolve().parents[1]
PARTC_DATA = ROOT / 'metrics' / 'analysis' / 'fr3_shared_ground_truth_convergence_seeds_partc_data.csv'
FRESH_SEED_BASE = 100  # --fresh-data: epoch e trains on data seed 100 + e (the runs use data seeds 0-2)


def finetune_name(run, epochs, lr, fresh=False):
    return f'{run}_ft{epochs}e_lr{lr:g}' + ('_fresh' if fresh else '')


def fresh_data_seeds(cfg, epochs, base=FRESH_SEED_BASE):
    """Data seeds of the new training sets, one per fine-tuning epoch; never the run's own data seed."""
    seeds = [base + e for e in range(epochs)]
    if data_seed_of(cfg) in seeds:
        raise ValueError(f'fresh data seed {data_seed_of(cfg)} is the run\'s own data seed')
    return seeds


def kind_of(cfg):
    return 'cfmpe' if 'prior_range' in cfg or 'prior_names' in cfg else 'fmpe'


def load_model(run, kind, device):
    if kind == 'fmpe':
        from experiments.evaluate_fmpe import load_run
    else:
        from experiments.evaluate_conditional_fmpe import load_run
    return load_run(run, device)[0]


def data_seed_of(cfg):
    """The run's data seed. Older configs store data_seed = null (or none at all), meaning the run's seed,
    as in the training scripts."""
    return cfg['seed'] if cfg.get('data_seed') is None else cfg['data_seed']


def rebuild_data(cfg, kind):
    """The run's (train, val) arrays: (x, y) for FMPE, (x, y, c) for cFMPE."""
    data_seed = data_seed_of(cfg)
    if kind == 'fmpe':
        from experiments.train_fmpe import fmpe_data
        return fmpe_data(cfg['problem'], cfg['n_train'], cfg['n_val'], data_seed)
    from experiments.train_conditional_fmpe import cfmpe_data
    return cfmpe_data(cfg['problem'], cfg['n_train'], cfg['n_val'], data_seed, tuple(cfg['prior_range']),
                      cfg['nominal_fraction'])


def fresh_train_data(cfg, kind, data_seed):
    """A training set like the run's own (same size, prior and forward model) from another data seed;
    the generator seed is 10000 + data_seed, as in fmpe_data / cfmpe_data. No validation set."""
    if kind == 'fmpe':
        from data.toy_data import make_dataset
        return make_dataset(cfg['problem'], cfg['n_train'], seed=10_000 + data_seed)
    from experiments.fr3_fif_cfmpe_adapters import make_conditional_dataset
    return make_conditional_dataset(cfg['problem'], cfg['n_train'], 10_000 + data_seed, tuple(cfg['prior_range']),
                                    cfg['nominal_fraction'])


def expected_data_sha256(run, cfg, partc_csv=PARTC_DATA):
    """{'train', 'val'} sha256 recorded for the run's data: config.json, else the Task 1 Part C table."""
    if cfg.get('data_sha256'):
        return cfg['data_sha256']
    if Path(partc_csv).exists():
        with open(partc_csv, newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                if row['run'] == run:
                    return {'train': row['train_sha256'], 'val': row['val_sha256']}
    return None


def same_normalization(model, ref):
    """True if the normalisation buffers (x/y mean and std) of two models agree."""
    a, b = dict(model.named_buffers()), dict(ref.named_buffers())
    keys = [k for k in a if k.endswith(('_mean', '_std'))]
    return bool(keys) and all(torch.allclose(a[k].cpu(), b[k].cpu(), rtol=1e-5, atol=1e-6) for k in keys)


@torch.no_grad()
def val_loss(model, tensors, noise, batch_size=10_000):
    total, n = 0.0, len(tensors[0])
    for s in range(0, n, batch_size):
        sl = slice(s, s + batch_size)
        total += model.loss(*(t[sl] for t in tensors), noise=(noise[0][sl], noise[1][sl])).item() * len(tensors[0][sl])
    return total / n


def run_epoch(model, opt, tensors, batch_size, grad_clip, sched=None):
    """One pass over the training data in random order; returns the mean batch loss."""
    model.train()
    n = len(tensors[0])
    steps = n // batch_size
    perm = torch.randperm(n, device=tensors[0].device)
    running = 0.0
    for b in range(steps):
        idx = perm[b * batch_size:(b + 1) * batch_size]
        loss = model.loss(*(t[idx] for t in tensors))
        if not torch.isfinite(loss):
            raise RuntimeError(f'non-finite loss at batch {b}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        if sched is not None:
            sched.step()
        running += loss.item()
    model.eval()
    return running / steps


def finetune(model, train, val, *, epochs, lr, weight_decay, grad_clip, batch_size, alpha, fill_epochs=1,
             seed=0, log=None, train_for_epoch=None):
    """Fine-tune model in place. train / val: tuples of tensors on the model's device. train_for_epoch: if
    given, fine-tuning epoch e trains on train_for_epoch(e) (same size as train) instead of train; the lr-0
    fill always uses train. Returns a dict with the validation loss before and after, per-epoch rows and
    the times."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(1)  # the training scripts' fixed validation noise
    n_val, x_dims = len(val[0]), val[0].shape[1]
    dev = val[0].device
    noise = (torch.randn(n_val, x_dims, generator=g).to(dev),
             (torch.rand(n_val, 1, generator=g) ** (1 / (1 + alpha))).to(dev))
    rows = []

    def record(epoch, phase, train_loss, current_lr, t0):
        rows.append({'epoch': epoch, 'phase': phase, 'train_loss': train_loss, 'val_loss': val_loss(model, val, noise),
                     'lr': current_lr, 'seconds': time.time() - t0})
        if log:
            log(rows[-1])

    t0 = time.time()
    model.eval()
    record(-1, 'before', None, None, t0)
    opt = torch.optim.Adam(model.parameters(), lr=0.0, weight_decay=weight_decay)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for e in range(fill_epochs):  # lr 0: fills Adam's moment estimates, leaves the weights as they are
        train_loss = run_epoch(model, opt, train, batch_size, grad_clip)
        record(e, 'fill (lr 0)', train_loss, 0.0, t0)
    moved = [k for k, v in model.state_dict().items() if not torch.equal(v, before[k])]
    if moved:
        raise RuntimeError(f'the lr-0 fill changed weights: {moved[:5]}')
    fill_seconds = time.time() - t0
    for group in opt.param_groups:
        group['lr'] = lr
    steps = len(train[0]) // batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps))
    for e in range(epochs):
        data = train if train_for_epoch is None else train_for_epoch(e)
        if len(data[0]) != len(train[0]):
            raise ValueError(f'epoch {e}: {len(data[0])} training rows, the schedule assumes {len(train[0])}')
        train_loss = run_epoch(model, opt, data, batch_size, grad_clip, sched)
        del data
        record(e, 'fine-tune', train_loss, sched.get_last_lr()[0], t0)
    return {'val_loss_before': rows[0]['val_loss'], 'val_loss_after': rows[-1]['val_loss'], 'rows': rows,
            'fill_seconds': fill_seconds, 'seconds': time.time() - t0}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run', help='a train_fmpe.py or train_conditional_fmpe.py run in experiments/runs/')
    p.add_argument('--epochs', type=int, required=True, help='fine-tuning epochs (after the lr-0 fill)')
    p.add_argument('--lr', type=float, required=True, help='start of the cosine schedule (to 0)')
    p.add_argument('--fill-epochs', type=int, default=1, help="epochs at lr 0 that fill Adam's state")
    p.add_argument('--seed', type=int, default=0, help='batch order and loss noise of the fine-tuning')
    p.add_argument('--device', default='auto')
    p.add_argument('--name', default=None, help='output run name; default <run>_ft<E>e_lr<lr>[_fresh]')
    p.add_argument('--fresh-data', action='store_true',
                   help=f'train each fine-tuning epoch on a new training set (data seed {FRESH_SEED_BASE} + epoch)')
    args = p.parse_args(argv)
    if args.epochs < 1 or args.fill_epochs < 0 or not (math.isfinite(args.lr) and args.lr > 0):
        p.error('need --epochs >= 1, --fill-epochs >= 0 and a positive --lr')

    src = Path(RUNS) / args.run
    cfg = json.loads((src / 'config.json').read_text(encoding='utf-8'))
    kind = kind_of(cfg)
    try:
        fresh_seeds = fresh_data_seeds(cfg, args.epochs) if args.fresh_data else None
    except ValueError as err:
        p.error(str(err))
    name = args.name or finetune_name(args.run, args.epochs, args.lr, fresh=args.fresh_data)
    out = Path(RUNS) / name
    if (out / 'model.pt').exists():
        p.error(f'{out} is already done (model.pt exists); choose another --name')
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)

    t = time.time()
    train_data, val_data = rebuild_data(cfg, kind)
    sha = {'train': array_sha256(*train_data), 'val': array_sha256(*val_data)}
    expected = expected_data_sha256(args.run, cfg)
    if expected is None:
        p.error(f'no recorded data sha256 for {args.run}; cannot check that the data is the run\'s own')
    if sha != {'train': expected['train'], 'val': expected['val']}:
        p.error(f'rebuilt data differ from the run\'s: {sha} vs {expected}')
    data_seconds = time.time() - t
    print(f'{args.run} ({kind}): data rebuilt in {data_seconds:.0f}s, sha256 matches the record', flush=True)

    model = load_model(args.run, kind, 'cpu')
    train_cpu = tuple(torch.from_numpy(a) for a in train_data)
    ref = copy.deepcopy(model)
    ref.set_normalization(*train_cpu)
    if not same_normalization(model, ref):
        p.error('the checkpoint\'s normalisation does not match the rebuilt training data')
    model.to(device)
    train = tuple(t_.to(device) for t_ in train_cpu)
    val = tuple(torch.from_numpy(a).to(device) for a in val_data)

    config = {**cfg, 'run_name': name, 'run': name, 'data_seed': data_seed_of(cfg), 'data_sha256': sha,
              'device_resolved': str(device),
              'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
              'finetune': {'from_run': args.run, 'epochs': args.epochs, 'lr': args.lr,
                           'fill_epochs': args.fill_epochs, 'seed': args.seed, 'optimizer': 'Adam',
                           'schedule': f'{args.fill_epochs} epoch(s) at lr 0, then cosine from lr to 0',
                           'weight_decay': cfg['weight_decay'], 'grad_clip': cfg['grad_clip'],
                           'batch_size': cfg['batch_size'], 'loss': 'flow matching, as the run',
                           'train_data': ('the run\'s own' if fresh_seeds is None else
                                          f'a new set per fine-tuning epoch, data seeds {fresh_seeds[0]}-'
                                          f'{fresh_seeds[-1]}; the lr-0 fill and the validation loss on the '
                                          f'run\'s own data'),
                           'fresh_data_seeds': fresh_seeds}}
    (out / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')

    fresh_log = []  # (data seed, sha256 of the training set, seconds to draw it)

    def fresh_epoch(e):
        t_ = time.time()
        arrays = fresh_train_data(cfg, kind, fresh_seeds[e])
        fresh_log.append((fresh_seeds[e], array_sha256(*arrays), time.time() - t_))
        return tuple(torch.from_numpy(a).to(device) for a in arrays)

    log_path = out / 'log.csv'
    with open(log_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['epoch', 'phase', 'train_loss', 'val_loss', 'lr', 'seconds'])
        w.writeheader()

        def log(row):
            w.writerow(row)
            f.flush()
            print(f"{row['phase']:<12} epoch {row['epoch']:3d}  train {row['train_loss'] if row['train_loss'] is not None else float('nan'):.4f}"
                  f"  val {row['val_loss']:.6f}  ({row['seconds']:.0f}s)", flush=True)

        res = finetune(model, train, val, epochs=args.epochs, lr=args.lr, weight_decay=cfg['weight_decay'],
                       grad_clip=cfg['grad_clip'], batch_size=cfg['batch_size'], alpha=cfg['alpha'],
                       fill_epochs=args.fill_epochs, seed=args.seed, log=log,
                       train_for_epoch=fresh_epoch if args.fresh_data else None)

    shas = [sha_ for _, sha_, _ in fresh_log]
    if len(set(shas)) != len(shas) or expected['train'] in shas:  # cannot happen with distinct seeds
        raise RuntimeError('the fresh training sets are not all new; model.pt not written')
    torch.save(model.state_dict(), out / 'model.pt')
    logged = None
    src_log = src / 'log.csv'
    if src_log.exists():
        with open(src_log, newline='', encoding='utf-8') as f:
            last = list(csv.DictReader(f))[-1]
        logged = float(last['val_loss'])
    summary = {'run': name, 'from_run': args.run, 'kind': kind, 'epochs': args.epochs, 'lr': args.lr,
               'fill_epochs': args.fill_epochs, 'val_loss_logged_by_run': logged,
               'val_loss_before': res['val_loss_before'], 'val_loss_after': res['val_loss_after'],
               'train_seconds': res['seconds'], 'fill_seconds': res['fill_seconds'],
               'data_seconds': data_seconds, 'device': str(device), 'gpu': config['gpu'],
               'fresh_data': args.fresh_data}
    if args.fresh_data:
        summary.update(fresh_data_seeds=[s_ for s_, _, _ in fresh_log], fresh_train_sha256=shas,
                       fresh_data_seconds=sum(t_ for _, _, t_ in fresh_log))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    if logged is not None and abs(logged - res['val_loss_before']) > 1e-3:
        print(f'WARNING: val loss before fine-tuning {res["val_loss_before"]:.6f} differs from the run\'s last '
              f'logged {logged:.6f}; check the data and normalisation', flush=True)
    return summary


if __name__ == '__main__':
    main()
