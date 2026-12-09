"""Train the official IKFlow network (https://github.com/jstmn/ikflow) on this benchmark's data.

Put this file in experiments/ of invertible-architectures-benchmark and run it in the `ikflow` conda env
(python 3.11, torch cu126, FrEIA 0.2, `pip install -e` of the ikflow repo, pytorch-kinematics), from the benchmark root:

    python experiments/train_ikflow_repo.py --problem fr3_6d --steps 300 --log-every 50 --eval-every 100 --run-name smoke
    python experiments/train_ikflow_repo.py --problem fr3_6d --steps 400000 --run-name fr3_6d_repo_s0
    python experiments/train_ikflow_repo.py --problem fr3_6d --run-name fr3_6d_repo_s0 --resume --steps 400000

Taken from the repo (ikflow/model.py, ikflow/training/lt_model.py, ikflow/training/training_utils.py, scripts/train.py):
  * the network: ikflow.model.glow_cNF_model (GLOW blocks, PermuteRandom seed i before each block, 3 x 1024 LeakyReLU
    subnets, clamp 2.5, input scaled by 1 / max|joint limit|, zero padding of the joints up to `width`)
  * the loss: 0.5 |z|^2 - log|det J|; SoftFlow noise c ~ U(0, 1), noise std c * 1e-3 on joints and padding, plus a fixed
    1e-3 * randn on the padding; the condition is [pose, c]
  * AdamW(lr 5e-4, weight decay 1.8e-5), StepLR(gamma 0.97946 every 39062 steps), clip_grad_value_(1.0)
  * raw (not standardised) joint angles and pose (--standardize-y standardises the pose only)
Different from the repo: no Lightning / wandb; a fixed number of steps (--steps) instead of max_epochs = 5000; the
condition size is y_dims + 1 instead of the hard-coded 7 + 1; the data come from data.toy_data.make_dataset with the
same split seeds as the other models of this benchmark; checkpoints can be resumed.

Not tested on the target machine when this was written: start with the smoke command above.
"""

import argparse
import csv
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from data.toy_data import MODELS, make_dataset  # noqa: E402
from ikflow.model import IkflowModelParameters, glow_cNF_model  # noqa: E402

RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs_repo')


# --------------------------------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------------------------------

def joint_limits_for(problem, x):
    """[(lo, hi)] per joint, used for the network's input scaling (the repo divides by max|limit|)."""
    if problem.startswith('fr3'):
        try:
            from robot_ik.kinematics import joint_limits
            lo, hi = (torch.as_tensor(v).double().flatten().tolist() for v in joint_limits())
            if len(lo) == x.shape[1]:
                return list(zip(lo, hi))
        except Exception as e:  # fall back to the range of the training data
            print(f'joint limits from robot_ik.kinematics not usable ({e!r}); using the training-data range')
    return list(zip(x.min(0).tolist(), x.max(0).tolist()))


def build_net(x_dims, y_dims, limits, width, nb_nodes, hidden, layers, clamp):
    """The repo's network. glow_cNF_model only reads robot.ndof and robot.actuated_joints_limits."""
    p = IkflowModelParameters()
    p.nb_nodes, p.coeff_fn_internal_size, p.coeff_fn_config, p.rnvp_clamp = nb_nodes, hidden, layers, clamp
    p.dim_latent_space, p.sigmoid_on_output = width, False
    robot = SimpleNamespace(ndof=x_dims, actuated_joints_limits=[tuple(l) for l in limits])
    return glow_cNF_model(p, robot, y_dims + 1, width)  # + 1: the SoftFlow level c


def nll_loss(net, x, y_cond, width, softflow_scale, noise=True):
    """lt_model.IkfLitModel.ml_loss_fn. noise=False: SoftFlow level c = 0 (what sampling uses), for validation."""
    b, x_dims = x.shape
    pad = 0.001 * torch.randn(b, width - x_dims, device=x.device)
    x = torch.cat([x, pad], dim=1)
    if noise:
        c = torch.rand(b, 1, device=x.device)
        x = x + torch.randn_like(x) * c * softflow_scale
    else:
        c = torch.zeros(b, 1, device=x.device)
    z, jac = net(x, c=torch.cat([y_cond, c], dim=1), jac=True)
    return (0.5 * (z ** 2).sum(1) - jac).mean()


class Sampler:
    """sampler(y, n) -> (len(y), n, x_dims) joint-angle samples for each pose y (raw pose units)."""

    def __init__(self, net, cfg, latent_scale=1.0):
        self.net, self.cfg, self.latent_scale = net, cfg, latent_scale
        self.dev = next(net.parameters()).device
        self.y_mean = torch.tensor(cfg['y_mean'], dtype=torch.float32, device=self.dev)
        self.y_std = torch.tensor(cfg['y_std'], dtype=torch.float32, device=self.dev)

    @torch.no_grad()
    def __call__(self, y, n):
        y = torch.as_tensor(y, dtype=torch.float32, device=self.dev)
        b = y.shape[0]
        y_cond = ((y - self.y_mean) / self.y_std).repeat_interleave(n, dim=0)
        cond = torch.cat([y_cond, y_cond.new_zeros(b * n, 1)], dim=1)  # SoftFlow level 0 for inference
        z = self.latent_scale * torch.randn(b * n, self.cfg['width'], device=self.dev)
        out, _ = self.net(z, c=cond, rev=True)
        return out[:, :self.cfg['x_dims']].reshape(b, n, self.cfg['x_dims'])


def load_run(run, runs_dir=RUNS, latent_scale=1.0):
    """Rebuild the net of a finished (or checkpointed) run -> (net, cfg, sampler)."""
    d = os.path.join(runs_dir, run)
    cfg = json.load(open(os.path.join(d, 'config.json')))
    net = build_net(cfg['x_dims'], cfg['y_dims'], cfg['limits'], cfg['width'], cfg['nb_nodes'], cfg['hidden'],
                    cfg['layers'], cfg['clamp'])
    path = os.path.join(d, 'model.pt')
    state = torch.load(path, map_location='cpu', weights_only=False)
    net.load_state_dict(state)
    net.eval()
    return net, cfg, Sampler(net, cfg, latent_scale)


# --------------------------------------------------------------------------------------------------------------------
# Evaluation during training
# --------------------------------------------------------------------------------------------------------------------

def _resim(problem_obj, x):
    try:
        return problem_obj.forward_process(x, strict=False)
    except TypeError:
        return problem_obj.forward_process(x)


@torch.no_grad()
def validate(net, sampler, problem_obj, x_va, y_va, y_cond_va, width, softflow_scale, resim_ok,
             n_targets=200, n_samples=10):
    nll = float(np.mean([float(nll_loss(net, x_va[i:i + 1000], y_cond_va[i:i + 1000], width, softflow_scale, False))
                         for i in range(0, len(x_va), 1000)]))
    res = (float('nan'), float('nan'), float('nan'))
    if resim_ok:
        ys = y_va[:n_targets]
        xs = sampler(ys, n_samples).reshape(-1, x_va.shape[1])
        y_sim = np.asarray(_resim(problem_obj, xs.double().cpu().numpy()), dtype=np.float64).reshape(len(xs), -1)
        y_ref = np.repeat(ys.double().cpu().numpy(), n_samples, axis=0)
        err = np.linalg.norm(y_sim - y_ref, axis=1)
        ok = np.isfinite(err)
        res = (float(err[ok].mean()), float(np.median(err[ok])), float(1 - ok.mean())) if ok.any() \
            else (float('nan'), float('nan'), 1.0)
    return nll, res


# --------------------------------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--problem', choices=list(MODELS), required=True)
    p.add_argument('--run-name', default=None)
    p.add_argument('--resume', action='store_true', help='continue the run --run-name from its ckpt.pt')
    # architecture (the README's FR3 example: 12 blocks; width = joints + 2 is the paper's choice, 50.9M parameters)
    p.add_argument('--nb-nodes', type=int, default=12)
    p.add_argument('--width', type=int, default=None, help='flow width, >= dim x; default dim x + 2')
    p.add_argument('--hidden', type=int, default=1024)
    p.add_argument('--layers', type=int, default=3)
    p.add_argument('--clamp', type=float, default=2.5)
    p.add_argument('--softflow-scale', type=float, default=1e-3)
    p.add_argument('--standardize-y', action='store_true', help='standardise the pose condition (the repo does not)')
    # optimisation
    p.add_argument('--optimizer', choices=['adamw', 'ranger'], default='adamw')
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--weight-decay', type=float, default=1.8e-5)
    p.add_argument('--lr-decay', type=float, default=0.9794578299341784)
    p.add_argument('--lr-decay-steps', type=int, default=int(2.5e6 / 64))
    p.add_argument('--clip-value', type=float, default=1.0, help='clip_grad_value_ (the repo default); 0 = off')
    p.add_argument('--clip-norm', type=float, default=0.0, help='clip_grad_norm_; 0 = off')
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--steps', type=int, default=400_000)
    p.add_argument('--n-train', type=int, default=1_000_000)
    p.add_argument('--n-val', type=int, default=20_000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--tf32', action='store_true', help="torch.set_float32_matmul_precision('high'); the repo does not")
    # logging
    p.add_argument('--log-every', type=int, default=500)
    p.add_argument('--eval-every', type=int, default=5000)
    p.add_argument('--save-every', type=int, default=20000)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.tf32:
        torch.set_float32_matmul_precision('high')

    run_name = args.run_name or f'{args.problem}_repo_s{args.seed}_{time.strftime("%Y%m%d-%H%M%S")}'
    out = os.path.join(RUNS, run_name)
    ckpt_path = os.path.join(out, 'ckpt.pt')
    if os.path.exists(out) and not args.resume:
        p.error(f'{out} exists: pass --resume to continue it, or choose another --run-name')
    os.makedirs(out, exist_ok=True)

    # Data: same split seeds as the other models of the benchmark.
    problem_obj = MODELS[args.problem]()
    t = time.time()
    x_np, y_np = make_dataset(args.problem, args.n_train, seed=10_000 + args.seed)
    xv_np, yv_np = make_dataset(args.problem, args.n_val, seed=20_000 + args.seed)
    x_dims, y_dims = x_np.shape[1], y_np.shape[1]
    print(f'data: x {x_np.shape}, y {y_np.shape} generated in {time.time() - t:.0f}s')
    width = args.width or x_dims + 2
    if width < x_dims:
        p.error(f'--width {width} < dim x = {x_dims}')

    limits = joint_limits_for(args.problem, x_np)
    net = build_net(x_dims, y_dims, limits, width, args.nb_nodes, args.hidden, args.layers, args.clamp)
    dev = next(net.parameters()).device
    n_params = sum(q.numel() for q in net.parameters() if q.requires_grad)

    if args.standardize_y:
        y_mean, y_std = y_np.mean(0), y_np.std(0) + 1e-8
    else:
        y_mean, y_std = np.zeros(y_dims, np.float32), np.ones(y_dims, np.float32)
    cfg = {**vars(args), 'run_name': run_name, 'x_dims': x_dims, 'y_dims': y_dims, 'width': width, 'limits': limits,
           'y_mean': y_mean.tolist(), 'y_std': y_std.tolist(), 'n_params': n_params, 'device': str(dev),
           'torch': torch.__version__}
    json.dump(cfg, open(os.path.join(out, 'config.json'), 'w'), indent=2)
    print(f'{run_name}: x {x_dims}, y {y_dims}, width {width}, {args.nb_nodes} blocks, subnets {args.layers} x '
          f'{args.hidden}, {n_params:,} trainable parameters, device {dev}')

    x_tr, y_tr = torch.from_numpy(x_np).to(dev), torch.from_numpy(y_np).to(dev)
    x_va, y_va = torch.from_numpy(xv_np).to(dev), torch.from_numpy(yv_np).to(dev)
    ym, ys = torch.from_numpy(y_mean).to(dev), torch.from_numpy(y_std).to(dev)
    yc_tr, yc_va = (y_tr - ym) / ys, (y_va - ym) / ys
    sampler = Sampler(net, cfg)

    params = list(net.parameters())
    if args.optimizer == 'adamw':
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    else:
        from ikflow.thirdparty.ranger import RangerVA
        opt = RangerVA(params, lr=args.lr, betas=(0.95, 0.999), eps=1e-04, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=args.lr_decay_steps, gamma=args.lr_decay)

    step = 0
    if args.resume:
        if not os.path.exists(ckpt_path):
            p.error(f'--resume: {ckpt_path} not found')
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        net.load_state_dict(ck['net'])
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        step = ck['step']
        print(f'resumed from step {step}')
    start_step = step

    def save_ckpt():
        tmp = ckpt_path + '.tmp'
        torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'step': step}, tmp)
        os.replace(tmp, ckpt_path)

    def save_model():
        torch.save(net.state_dict(), os.path.join(out, 'model.pt'))

    cols = ['step', 'train_loss', 'grad_norm', 'lr', 'seconds', 'val_nll', 'resim_mean', 'resim_median', 'resim_nan']
    log_path = os.path.join(out, 'log.csv')
    new_log = not (args.resume and os.path.exists(log_path))
    log_f = open(log_path, 'a' if not new_log else 'w', newline='')
    log = csv.writer(log_f)
    if new_log:
        log.writerow(cols)

    resim_ok, diverged = True, False
    run_loss, run_n, perm, pos = torch.zeros((), device=dev), 0, None, 0
    t0 = time.time()
    try:
        while step < args.steps:
            if perm is None or pos + args.batch_size > args.n_train:
                perm, pos = torch.randperm(args.n_train, device=dev), 0
            idx = perm[pos:pos + args.batch_size]
            pos += args.batch_size

            loss = nll_loss(net, x_tr[idx], yc_tr[idx], width, args.softflow_scale)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            log_now = (step + 1) % args.log_every == 0 or step + 1 == args.steps
            gn = float(torch.nn.utils.clip_grad_norm_(params, float('inf'))) if log_now else float('nan')
            if args.clip_value > 0:
                torch.nn.utils.clip_grad_value_(params, args.clip_value)
            if args.clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(params, args.clip_norm)
            opt.step()
            sched.step()
            run_loss += loss.detach()
            run_n += 1
            step += 1

            if log_now:
                tl = float(run_loss) / run_n
                run_loss, run_n = torch.zeros((), device=dev), 0
                if not np.isfinite(tl):
                    diverged = True   # keep the last good ckpt.pt: do not overwrite it with NaN weights
                    raise RuntimeError(f'non-finite training loss at step {step}')
                row = [step, tl, gn, sched.get_last_lr()[0], time.time() - t0, '', '', '', '']
                msg = f'step {step:7d}  loss {tl:+.4f}  grad {gn:9.3f}  lr {row[3]:.2e}  ({row[4]:.0f}s, ' \
                      f'{(step - start_step) / max(row[4], 1e-9):.1f} it/s)'
                if step % args.eval_every == 0 or step == args.steps:
                    try:
                        nll, (rm, rmed, rnan) = validate(net, sampler, problem_obj, x_va, y_va, yc_va, width,
                                                         args.softflow_scale, resim_ok)
                    except Exception as e:
                        print(f're-simulation check disabled: {e!r}')
                        resim_ok = False
                        nll, (rm, rmed, rnan) = validate(net, sampler, problem_obj, x_va, y_va, yc_va, width,
                                                         args.softflow_scale, False)
                    row[5:] = [nll, rm, rmed, rnan]
                    msg += f'  | val_nll {nll:+.4f}  resim mean {rm:.4f} median {rmed:.4f} nan {rnan:.2f}'
                print(msg, flush=True)
                log.writerow(row)
                log_f.flush()
            if step % args.save_every == 0:
                save_ckpt()
    except KeyboardInterrupt:
        print('\ninterrupted: saving a checkpoint (continue with --resume)')
    finally:
        if not diverged:
            save_ckpt()
            save_model()
        log_f.close()
    print(f'stopped at step {step}; model: {os.path.join(out, "model.pt")}')


if __name__ == '__main__':
    main()
