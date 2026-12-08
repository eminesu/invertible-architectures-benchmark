# SPDX-License-Identifier: MIT
"""Post-hoc refinement of FR3 IK samples (FR3 Task 2, Part 3c). Model-agnostic: works on any samples
x (M, n, 7) for conditions y_star (M, dim_y), whatever model drew them; the model is not changed.

clamp(x)
    Every joint into its URDF limits. On the 5-D task joint 7 does not move the flange position or axis,
    so clamping it never changes the pose.

dls(task, x, y_star, steps, damping)
    Damped least squares toward the target pose, starting from clamp(x) and clamping after every step:

        dq = J_w^T (J_w J_w^T + damping^2 I)^-1 e_w

    6-D task: all 7 joints; e = [position error; rotation error log(R* R^T)] (base frame), J the
    geometric Jacobian at the flange (robot_ik.kinematics.jacobian).
    5-D task: joints 1-6 only (joint 7 is the free roll and is not touched); e = [position error; axis
    error in the tangent chart at the target axis], J = robot_ik.kinematics.pa_jacobian.
    The position rows are weighted by W_POS, so that 1 mm weighs as much as 1 degree, the two parts of the
    success threshold (1 mm / 1 degree); damping is in the same weighted units.

Returns snapshots after the requested numbers of steps, so one call serves a grid of step counts, and the
seconds each took (cumulative, excluding the copies of the snapshots).
"""

import math
import time

import numpy as np
import torch

from robot_ik import kinematics as K

W_POS = math.radians(1.0) / 1e-3  # rad per metre: 1 mm of position error counts as 1 degree of rotation


def _limits(like):
    lo, hi = K.joint_limits()
    return (torch.as_tensor(lo, dtype=like.dtype, device=like.device),
            torch.as_tensor(hi, dtype=like.dtype, device=like.device))


def clamp(x):
    """x (..., 7) numpy or tensor, clamped into the joint limits (same type)."""
    if isinstance(x, torch.Tensor):
        lo, hi = _limits(x)
        return torch.minimum(torch.maximum(x, lo), hi)
    lo, hi = K.joint_limits()
    return np.clip(x, lo, hi)


def so3_log(R):
    """Rotation vectors (N, 3) of rotation matrices R (N, 3, 3): R = exp([w]x), |w| in [0, pi]."""
    s = 0.5 * torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], dim=1)
    sin = torch.linalg.norm(s, dim=1)
    cos = ((R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2] - 1) / 2).clamp(-1.0, 1.0)
    angle = torch.atan2(sin, cos)
    factor = torch.where(sin > 1e-12, angle / sin.clamp_min(1e-300), torch.ones_like(sin))
    w = s * factor[:, None]
    # Near pi the skew part vanishes and loses the axis: take it from R + I (rank one, = 2 a a^T at pi).
    near_pi = angle > math.pi - 1e-4
    if near_pi.any():
        B = R[near_pi] + torch.eye(3, dtype=R.dtype, device=R.device)
        col = torch.linalg.norm(B, dim=1).argmax(dim=1)                    # column with the largest norm
        axis = torch.nn.functional.normalize(B[torch.arange(len(B)), :, col], dim=1)
        sign = torch.where((axis * s[near_pi]).sum(1) < 0, -1.0, 1.0).to(R.dtype)
        w[near_pi] = axis * (sign * angle[near_pi])[:, None]
    return w


def _solve(Jw, e, damping):
    """DLS step J_w^T (J_w J_w^T + damping^2 I)^-1 e for a batch: Jw (N, r, c), e (N, r)."""
    A = Jw @ Jw.transpose(1, 2)
    A = A + (damping ** 2) * torch.eye(A.shape[1], dtype=A.dtype, device=A.device)
    return (Jw.transpose(1, 2) @ torch.linalg.solve(A, e[:, :, None]))[:, :, 0]


def _step_6d(q, p_t, R_t, damping):
    J, p, R = K.jacobian(q)
    e = torch.cat([W_POS * (p_t - p), so3_log(R_t @ R.transpose(1, 2))], dim=1)
    Jw = torch.cat([W_POS * J[:, :3], J[:, 3:]], dim=1)
    return q + _solve(Jw, e, damping)


def _axis_error(a, a_t):
    """The rotation (N, 3) that turns the axis a into a_t along the great circle (|w| = angle)."""
    c = torch.cross(a, a_t, dim=1)
    sin = torch.linalg.norm(c, dim=1)
    angle = torch.atan2(sin, (a * a_t).sum(1).clamp(-1.0, 1.0))
    w = c * torch.where(sin > 1e-12, angle / sin.clamp_min(1e-300), torch.ones_like(sin))[:, None]
    opposite = (sin <= 1e-12) & (angle > 1.0)        # antipodal axes: any axis normal to a will do
    if opposite.any():
        u1, _ = K.tangent_basis(a[opposite])
        w[opposite] = math.pi * u1
    return w


def _step_5d(q, p_t, a_t, u1, u2, damping):
    rows, p, a = K.pa_jacobian(q[:, :6], u1, u2)
    da = torch.cross(_axis_error(a, a_t), a, dim=1)  # first-order change of a toward a_t
    e = torch.cat([W_POS * (p_t - p), (u1 * da).sum(1, keepdim=True), (u2 * da).sum(1, keepdim=True)], dim=1)
    Jw = torch.cat([W_POS * rows[:, :3], rows[:, 3:]], dim=1)
    return torch.cat([q[:, :6] + _solve(Jw, e, damping), q[:, 6:]], dim=1)


def _sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def dls(task, x, y_star, steps, damping, device='cpu', dtype=torch.float64, chunk=200_000):
    """DLS refinement of samples x (M, n, 7) toward y_star (M, dim_y); task '6d' or '5d'.

    steps: an int or a list of ints; returns {k: refined samples (M, n, 7) float64 numpy after k steps},
    and {k: seconds} (cumulative compute time of the first k steps, clamping included). k = 0 is clamp(x).
    """
    if task not in ('6d', '5d'):
        raise ValueError(f'unknown task {task!r}')
    wanted = sorted({int(s) for s in np.atleast_1d(steps)})
    if wanted[0] < 0:
        raise ValueError('steps must be >= 0')
    x = np.asarray(x, dtype=np.float64)
    M, n, d = x.shape
    q_all = x.reshape(M * n, d)
    y_all = np.repeat(np.asarray(y_star, dtype=np.float64), n, axis=0)
    out = {k: np.empty_like(q_all) for k in wanted}
    seconds = dict.fromkeys(wanted, 0.0)
    for s in range(0, M * n, chunk):
        q = torch.as_tensor(q_all[s:s + chunk], dtype=dtype, device=device)
        y = torch.as_tensor(y_all[s:s + chunk], dtype=dtype, device=device)
        _sync(device)
        t0, run = time.perf_counter(), 0.0  # run: compute time of this chunk so far, snapshot copies excluded
        p_t = y[:, :3]
        if task == '6d':
            R_t = K.decode_rotation(y)
        else:
            a_t = torch.nn.functional.normalize(y[:, 3:6], dim=1)
            u1, u2 = K.tangent_basis(a_t)
        q = clamp(q)
        for k in range(wanted[-1] + 1):
            if k > 0:
                q = _step_6d(q, p_t, R_t, damping) if task == '6d' else _step_5d(q, p_t, a_t, u1, u2, damping)
                q = clamp(q)
            if k in out:
                _sync(device)
                run += time.perf_counter() - t0
                seconds[k] += run
                out[k][s:s + chunk] = q.double().cpu().numpy()
                t0 = time.perf_counter()
    return {k: v.reshape(M, n, d) for k, v in out.items()}, seconds
