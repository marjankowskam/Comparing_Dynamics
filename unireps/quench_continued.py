"""Quench Continued: full-batch GD, window checks, and resumable compute budgets.

Install this file as unireps/quench_continued.py. It uses the existing runs,
quench and metrics modules. Original parent/40k files are only read.

Protocol
--------
* Start at the matching original 40k checkpoint and its original quench LR.
* Execute GD updates without a per-step line search.
* Check full windows: 5000, 10000, 20000, or 40000 updates as LR is halved.
  Thus each window has the same sum of step sizes, 5000 * original LR.
* Two consecutive windows must have RMS Euclidean full-gradient norm <= 1e-3
  AND maximum relative distance from the window's starting weights <= 1e-3.
  RMS is over time, NOT over parameters. Movement is checked at every update.
* At a boundary, halve LR only if the window failed AND loss is rising, or
  oscillation accompanies stalled progress. Oscillation means >20% significant
  loss increases OR gradient reversals (cosine < -0.1). Stalled progress means
  the mean loss in the second half improved by <=1e-4 relative to the first.
  A significant stepwise loss increase exceeds 1e-6 relative (or 8 dtype eps).
* Three halvings maximum. At the floor, KEEP RUNNING; never stop for the LR.
* additional_steps is a PER-CALL budget. Reaching it gives paused_budget, not a
  claim that convergence is impossible. Repeating the call adds more updates.
  Use additional_steps=None to run without a finite compute budget.
* Finite-weight minima/vanishing ordinary gradients are not guaranteed for
  ReLU or unregularized cross-entropy. The stopping test is operational
  approximate stationarity, not a Hessian-based certificate of a local minimum.

Files: diagnostics.csv, windows.csv, lr_schedule.csv, recovery.pt, result.pt,
and weights at the configured sparse milestones. Each checkpoint contains the
window accumulators and schedule, so pausing does not restart a checking window.
The exact original steps and continuation LR changes are exported. For a paired
noisy control, replay this schedule for the SAME total number of updates; do not
adapt the noisy run independently and then attribute all differences to noise.

Numerical thresholds are explicit practical choices, not literature guarantees.
Relevant sources:
Cohen et al. (2021), https://arxiv.org/abs/2103.00065
Chakravarty et al. (2005), https://doi.org/10.1063/1.2129327
Asl & Overton (2020), https://doi.org/10.1080/10556788.2019.1673388
Soudry et al. (2018), https://jmlr.org/papers/v19/18-188.html
"""
from bisect import bisect_right
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import copy
import hashlib
import json
import math
import os

import pandas as pd
import torch
from tqdm.auto import tqdm

from .runs import get_model_state, load_config, safe_filename, state_hash, torch_load


PROTOCOL = 'quench_continued_window_gd_v1'


@dataclass(frozen=True)
class QuenchOptions:
    grad_tol: float = 1e-3
    drift_tol: float = 1e-3
    window_steps: int = 5_000
    stable_windows: int = 2
    max_lr_halvings: int = 3  # set 0 to keep the original LR fixed
    loss_increase_rtol: float = 1e-6
    oscillation_fraction: float = 0.20
    reversal_cosine: float = -0.10
    progress_rtol: float = 1e-4
    log_every: int = 1_000
    recovery_every: int = 1_000
    save_steps: tuple = (80_000, 160_000)
    eval_seed: int = 20260930
    n_eval: int = 512

    def __post_init__(self):
        for key in ('grad_tol', 'drift_tol', 'loss_increase_rtol', 'progress_rtol'):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f'{key} must be finite and positive')
        for key in ('window_steps', 'stable_windows', 'log_every', 'recovery_every', 'n_eval'):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f'{key} must be a positive integer')
        if self.window_steps < 2:
            raise ValueError('window_steps must be at least 2')
        if type(self.max_lr_halvings) is not int or self.max_lr_halvings < 0:
            raise ValueError('max_lr_halvings must be a nonnegative integer')
        if not 0 < self.oscillation_fraction < 1:
            raise ValueError('oscillation_fraction must be in (0, 1)')
        if not -1 < self.reversal_cosine < 0:
            raise ValueError('reversal_cosine must be in (-1, 0)')
        if any(type(s) is not int or s < 0 for s in self.save_steps):
            raise ValueError('save_steps must contain nonnegative integers')

    def identity(self):
        # Saving cadence and the caller's compute budget do not change dynamics.
        return {k: v for k, v in asdict(self).items()
                if k not in ('log_every', 'recovery_every', 'save_steps')}


def _validate_budget(additional_steps):
    if additional_steps is not None and (type(additional_steps) is not int or additional_steps < 1):
        raise ValueError('additional_steps must be a positive integer or None')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _vector(model):
    return torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()


@torch.no_grad()
def _put_vector(model, vector):
    offset = 0
    for p in model.parameters():
        p.copy_(vector[offset:offset + p.numel()].view_as(p))
        offset += p.numel()


def _cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _atomic_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        torch.save(obj, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        frame.to_csv(tmp, index=False)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _evaluate(model, objective):
    model.zero_grad(set_to_none=True)
    loss = objective()
    if loss.ndim != 0:
        raise ValueError('objective() must return a scalar')
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError('Non-finite full-data loss')
    loss.backward()
    g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p))
                   .detach().reshape(-1) for p in model.parameters()])
    g2 = float(g.double().square().sum())
    if not math.isfinite(g2):
        raise FloatingPointError('Non-finite full gradient')
    return float(loss.detach()), g, g2, torch.finfo(loss.dtype).eps


def _new_window(step, lr, halvings, options):
    return dict(start_step=step, lr=lr, length=options.window_steps * 2 ** halvings,
                count=0, grad_sq_sum=0., max_relative_movement=0.,
                uphill_steps=0, reversal_steps=0, first_sum=0., second_sum=0.)


def _window_summary(window):
    n = window['count']
    first_n = min(n, window['length'] // 2)
    second_n = n - first_n
    first = window['first_sum'] / first_n if first_n else float('nan')
    second = window['second_sum'] / second_n if second_n else float('nan')
    return dict(
        window_start=window['start_step'], window_updates=n,
        window_target_updates=window['length'],
        window_grad_rms=math.sqrt(window['grad_sq_sum'] / n) if n else float('nan'),
        window_max_relative_movement=window['max_relative_movement'],
        uphill_fraction=window['uphill_steps'] / n if n else float('nan'),
        reversal_fraction=window['reversal_steps'] / n if n else float('nan'),
        first_half_loss=first, second_half_loss=second,
        relative_loss_improvement=(first - second) / max(abs(first), 1e-30)
        if first_n and second_n else float('nan'),
    )


def _checkpoint(engine, model):
    state = copy.deepcopy({k: v for k, v in engine.items()
                           if k not in ('weights', 'anchor', 'model_state_dict')})
    state['model_state_dict'] = _cpu_state(model)
    state['weights'] = engine['weights'].detach().cpu().clone()
    state['anchor'] = engine['anchor'].detach().cpu().clone()
    return state


def lr_at_step(schedule, step):
    """LR for the update w[step] -> w[step+1]. Load the CSV ONCE before a loop.

    schedule = pd.read_csv(result['lr_schedule_path'])
    lr = lr_at_step(schedule, total_step)
    For a paired control, replay through result['steps']; do not extrapolate past it.
    """
    if not isinstance(schedule, pd.DataFrame):
        schedule = pd.DataFrame(schedule)
    starts = schedule['step'].tolist()
    if not starts or starts != sorted(set(starts)):
        raise ValueError('Schedule steps must be strictly increasing')
    i = bisect_right(starts, step) - 1
    if i < 0:
        raise ValueError('Requested step precedes the schedule')
    return float(schedule.iloc[i]['lr'])


def relax_gd(model, objective, *, base_lr, start_step=40_000, additional_steps=120_000,
             options=None, resume=None, callback=None, progress=True):
    """Actual GD updates; no line search. callback(engine, record, terminal).

    Complete checking windows are independent of logging, pausing and restarting.
    An increased/repeated compute budget continues exactly where recovery stopped.
    Identical replay requires the same objective, device, dtype and deterministic
    arithmetic; bitwise CPU/GPU agreement is not promised.
    """
    options = options or QuenchOptions()
    _validate_budget(additional_steps)
    if not math.isfinite(base_lr) or base_lr <= 0:
        raise ValueError('base_lr must be finite and positive')
    if type(start_step) is not int or start_step < 0:
        raise ValueError('start_step must be a nonnegative integer')
    if base_lr / 2 ** options.max_lr_halvings == 0:
        raise ValueError('The minimum LR underflows')
    model.eval()
    device = next(model.parameters()).device
    if resume is None:
        weights = _vector(model)
        schedule = [dict(step=0, lr=base_lr, reason='original_fixed_quench')]
        if start_step:
            schedule.append(dict(step=start_step, lr=base_lr, reason='continuation_start'))
        engine = dict(
            protocol=PROTOCOL, settings=options.identity(), base_lr=base_lr,
            start_step=start_step, step=start_step, flow_time=start_step * base_lr,
            weights=weights, anchor=weights.cpu().clone(), lr=base_lr,
            last_lr=base_lr, halvings=0, passes=0, history=[], windows=[],
            schedule=schedule, status='running', error=None,
            window=_new_window(start_step, base_lr, 0, options),
        )
    else:
        engine = copy.deepcopy(resume)
        if (engine['protocol'] != PROTOCOL or engine['settings'] != options.identity()
                or engine['base_lr'] != base_lr or engine['start_step'] != start_step):
            raise ValueError('Recovery belongs to a different source/protocol/settings')
        model.load_state_dict(engine['model_state_dict'], strict=True)
        engine['weights'] = engine['weights'].to(device)
        engine['status'], engine['error'] = 'running', None
    value, g, g2, eps = _evaluate(model, objective)
    engine.update(loss=value, grad_norm=math.sqrt(g2))
    anchor = engine['anchor'].to(device=device, dtype=torch.float64)
    anchor_norm = max(1., float(anchor.norm()))
    invocation_start = engine['step']
    target = None if additional_steps is None else invocation_start + additional_steps
    bar = tqdm(total=additional_steps, desc=f"GD after step {invocation_start}",
               unit='step', leave=False, disable=not progress)

    def emit(terminal=False):
        summary = _window_summary(engine['window'])
        completed = bool(engine['windows'] and engine['windows'][-1]['step'] == engine['step'])
        if completed:
            summary = {k: v for k, v in engine['windows'][-1].items()
                       if k not in ('status', 'step', 'lr', 'next_lr')}
        record = dict(
            **summary, step=engine['step'], loss=engine['loss'],
            grad_norm=engine['grad_norm'], weight_norm=float(engine['weights'].double().norm()),
            lr=engine['last_lr'], next_lr=engine['lr'], halvings=engine['halvings'],
            flow_time=engine['flow_time'], stable_windows=engine['passes'],
            window_complete=completed, status=engine['status'], error=engine['error'],
        )
        if engine['history'] and engine['history'][-1]['step'] == engine['step']:
            engine['history'][-1] = record
        else:
            engine['history'].append(record)
        if callback:
            callback(engine, dict(record), terminal)

    try:
        if engine['passes'] >= options.stable_windows:
            engine['status'] = 'converged'
            emit(True)
        else:
            emit()
        while engine['status'] == 'running':
            # A step is committed to the counters only after finite loss/gradient
            # evaluation. On interruption or arithmetic failure restore that state.
            lr = engine['lr']
            _put_vector(model, engine['weights'] - lr * g)
            try:
                new_value, new_g, new_g2, new_eps = _evaluate(model, objective)
            except FloatingPointError as exc:
                _put_vector(model, engine['weights'])
                engine.update(status='numerical_error', error=str(exc))
                emit(True)
                break
            new_weights = _vector(model)
            window = dict(engine['window'])
            window['count'] += 1
            window['grad_sq_sum'] += new_g2
            movement = float((new_weights.double() - anchor).norm()) / anchor_norm
            window['max_relative_movement'] = max(window['max_relative_movement'], movement)
            tol = max(options.loss_increase_rtol, 8 * max(eps, new_eps)) * max(abs(value), 1e-30)
            window['uphill_steps'] += int(new_value > value + tol)
            reversed_gradient = (g2 > 0 and new_g2 > 0 and
                                 float(torch.dot(g.double(), new_g.double())) <
                                 options.reversal_cosine * math.sqrt(g2 * new_g2))
            window['reversal_steps'] += int(reversed_gradient)
            half = 'first_sum' if window['count'] <= window['length'] // 2 else 'second_sum'
            window[half] += new_value
            step = engine['step'] + 1
            update = dict(step=step, weights=new_weights, loss=new_value,
                          grad_norm=math.sqrt(new_g2), last_lr=lr,
                          flow_time=engine['flow_time'] + lr, window=window)
            window_end = window['count'] == window['length']
            if window_end:
                summary = _window_summary(window)
                passed = (summary['window_grad_rms'] <= options.grad_tol and
                          summary['window_max_relative_movement'] <= options.drift_tol)
                passes = engine['passes'] + 1 if passed else 0
                improvement = summary['relative_loss_improvement']
                oscillating = max(summary['uphill_fraction'], summary['reversal_fraction']) > options.oscillation_fraction
                rising = improvement < -options.progress_rtol
                stalled = improvement <= options.progress_rtol
                reduce = (not passed and engine['halvings'] < options.max_lr_halvings
                          and (rising or (oscillating and stalled)))
                halvings = engine['halvings'] + int(reduce)
                next_lr = base_lr / 2 ** halvings
                reason = 'rising_loss' if rising else 'oscillation_without_progress'
                windows = engine['windows'] + [dict(
                    **summary, step=step, lr=lr, next_lr=next_lr,
                    passed=passed, reduced_lr=reduce,
                    decision=reason if reduce else ('passed' if passed else 'continue'),
                )]
                schedule = engine['schedule']
                if reduce:
                    schedule = schedule + [dict(step=step, lr=next_lr, reason=reason)]
                update.update(
                    lr=next_lr, halvings=halvings, passes=passes, windows=windows,
                    schedule=schedule, anchor=new_weights.cpu().clone(),
                    window=_new_window(step, next_lr, halvings, options),
                    status='converged' if passes >= options.stable_windows else 'running',
                )
            # Commit all per-step bookkeeping together before any callback.
            engine.update(update)
            if window_end:
                anchor = engine['anchor'].to(device=device, dtype=torch.float64)
                anchor_norm = max(1., float(anchor.norm()))
            value, g, g2, eps = new_value, new_g, new_g2, new_eps
            if engine['status'] == 'running' and target is not None and step >= target:
                engine['status'] = 'paused_budget'
            terminal = engine['status'] != 'running'
            if (terminal or window_end or step % options.log_every == 0 or
                    step % options.recovery_every == 0 or step in options.save_steps):
                emit(terminal)
            bar.update(1)
    except KeyboardInterrupt:
        _put_vector(model, engine['weights'])
        if engine['status'] != 'converged':
            engine['status'] = 'interrupted'
        emit(True)
        raise
    finally:
        bar.close()
    return _checkpoint(engine, model)


def _normalized_config(cfg):
    cfg = copy.deepcopy(cfg)
    name = str(cfg.task_name).lower().replace('-', '').replace('_', '')
    if name in ('mnistunderparametrized', 'underparametrizedmnist'):
        cfg.task_name = 'mnist'
    elif name in ('fashionmnist', 'fmnist'):
        cfg.task_name = 'fashion_mnist'
    return cfg


def _objective_identity(cfg):
    cfg = _normalized_config(cfg)
    return {k: getattr(cfg, k) for k in ('model_name', 'model_params', 'task_name', 'task_params')}


def _verify_source(q, parent_state, parent_vector, cfg):
    """Require weight-level parent evidence; never trust a filename or CKA alone."""
    digest = state_hash(parent_state)
    identity = q.get('cache_identity') or {}
    evidence = []
    for saved_hash in (identity.get('parent_hash'), q.get('parent_hash')):
        if saved_hash is not None:
            evidence.append(saved_hash == digest)
    if 'parent_parameters' in q:
        evidence.append(torch.equal(parent_vector.cpu(), q['parent_parameters'].cpu()))
    initial = q.get('states', {}).get(0, q.get('states', {}).get('0', {}))
    if 'model_state_dict' in initial:
        evidence.append(state_hash(initial['model_state_dict']) == digest)
    if not evidence or not all(evidence):
        raise ValueError('The saved quench does not verify against the selected parent. '
                         'An extended preparation needs its own quench; the old child cannot be reused.')
    if identity.get('config'):
        from types import SimpleNamespace
        old = identity['config']
        old = json.loads(old) if isinstance(old, str) else old
        if _digest(_objective_identity(SimpleNamespace(**old))) != _digest(_objective_identity(cfg)):
            raise ValueError('Saved quench and selected config describe different objectives.')
    return digest


def continue_quench(row, *, checkpoint_dir, quench_dir, source_path=None,
                    additional_steps=120_000, options=None, device=None, progress=True):
    """Continue the original quench; return (result, result_path, status).

    Original parent/quench files are read-only. Repeating this call resumes the
    current protocol's recovery, including partial windows. Only converged results
    are reused without updates. additional_steps is an extra budget on EACH call.
    Old extended_quench.py outputs have different identities and are not reused.
    """
    from .quench import (build_model_from_state, build_task_for_model, full_batch_loss,
                         extract_representations_from_model, maybe_accuracy, test_accuracy)
    from .metrics import linear_cka
    options = options or QuenchOptions()
    _validate_budget(additional_steps)
    get = row.get if hasattr(row, 'get') else lambda key, default=None: getattr(row, key, default)
    run_id = str(get('run_id'))
    source_path = source_path if source_path is not None else get('quench_path')
    parent_path = get('parent_path')
    if not isinstance(source_path, (str, Path)) or not Path(source_path).is_file():
        raise FileNotFoundError(f'{run_id}: supply the existing original quench_path/source_path.')
    if not isinstance(parent_path, (str, Path)) or not Path(parent_path).is_file():
        raise FileNotFoundError(f'{run_id}: selected parent checkpoint is missing.')
    source_path, parent_path = Path(source_path), Path(parent_path)
    q = torch_load(source_path)
    if q.get('extended_protocol'):
        raise ValueError('Pass the ORIGINAL quench_path; continuation recovery is automatic.')
    if q.get('run_id') is not None and str(q['run_id']) != run_id:
        raise ValueError('The source quench is labeled with a different run_id.')
    cfg = load_config(run_id, checkpoint_dir)
    if cfg is None:
        raise FileNotFoundError(f'Config_{run_id} not found in checkpoint_dir or extended_preparation.')
    cfg = _normalized_config(cfg)
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    parent_state = get_model_state(torch_load(parent_path))
    model = build_model_from_state(parent_state, cfg, device)
    parent_vector = _vector(model).cpu()
    parent_hash = _verify_source(q, parent_state, parent_vector, cfg)
    source_steps, base_lr = int(q['steps']), float(q['quench_lr'])
    if source_steps < 0 or not math.isfinite(base_lr) or base_lr <= 0:
        raise ValueError('Invalid source step count or quench learning rate.')
    temperature = q.get('temperature', get('temperature'))
    if temperature is None and cfg.task_params.get('batch_size'):
        temperature = cfg.opt_params.get('lr', float('nan')) / cfg.task_params['batch_size']
    old_states = q.get('states', {})
    old_final = old_states.get(source_steps, old_states.get(str(source_steps), {}))
    source_state = get_model_state(q if 'model_state_dict' in q or 'state_dict' in q else old_final)
    source_loss = q.get('final_loss', old_final.get('metrics', old_final).get('loss'))
    identity = dict(protocol=PROTOCOL, parent_hash=parent_hash,
                    source_hash=state_hash(source_state), source_steps=source_steps,
                    base_lr=base_lr, objective=_objective_identity(cfg), options=options.identity())
    folder = Path(quench_dir) / 'extended' / f'{safe_filename(run_id)}_{_digest(identity)[:16]}'
    final_path, recovery_path = folder / 'result.pt', folder / 'recovery.pt'
    result = torch_load(final_path) if final_path.is_file() else None
    if result:
        if _digest(result['extension_identity']) != _digest(identity):
            raise ValueError(f'Continuation identity mismatch: {final_path}')
        if result['status'] == 'converged':
            return {**result, 'steps_this_call': 0}, final_path, 'converged'
    recovered = torch_load(recovery_path) if recovery_path.is_file() else None
    if recovered and _digest(recovered['extension_identity']) != _digest(identity):
        raise ValueError(f'Continuation identity mismatch: {recovery_path}')
    if result and (not recovered or result['steps'] > recovered['engine']['step']):
        recovered = dict(extension_identity=identity,
                         engine=result['continuation_state'], states=result['states'])

    task = build_task_for_model(model, cfg, device)
    full_data, weights = task.get_full_data(), task.initial_loss_weights()
    if not isinstance(full_data, (tuple, list)) or len(full_data) != 2:
        raise ValueError('This UniReps adapter expects full_data=(images, labels).')
    generator = torch.Generator(device='cpu').manual_seed(options.eval_seed)
    eval_indices = torch.randperm(len(full_data[0]), generator=generator)[:options.n_eval]
    eval_data = tuple(x[eval_indices.to(x.device)] for x in full_data)
    parent_reps = extract_representations_from_model(model, task, eval_data)
    model.eval()
    with torch.no_grad():
        parent_loss = float(full_batch_loss(model, task, full_data, weights))
    states = {}
    for step, state in old_states.items():
        metrics = state.get('metrics', state)
        states[int(step)] = {k: v for k, v in metrics.items()
                             if k not in ('representations', 'reps', 'model_state_dict')
                             and not torch.is_tensor(v)}
    states.setdefault(0, {}).update(step=0, loss=parent_loss, representations=parent_reps)
    model.load_state_dict(source_state, strict=True)
    model.eval()
    with torch.no_grad():
        actual_source_loss = float(full_batch_loss(model, task, full_data, weights))
    if (source_loss is not None and math.isfinite(float(source_loss)) and
            not math.isclose(actual_source_loss, float(source_loss), rel_tol=5e-5, abs_tol=1e-6)):
        raise ValueError('Saved endpoint loss disagrees with the current full-data objective. '
                         'Check dataset, normalization, regularization and source checkpoint.')
    del q, parent_state, source_state, old_states, result
    if recovered:
        states = recovered['states']
    layers = [k for k in parent_reps if k != 'logits']
    invocation_start = recovered['engine']['step'] if recovered else source_steps

    def objective():
        return full_batch_loss(model, task, full_data, weights)

    def save_event(engine, record, terminal):
        step = engine['step']
        record['normalized_displacement'] = float(
            (engine['weights'].cpu().double() - parent_vector.double()).norm() /
            parent_vector.double().norm().clamp_min(1e-30))
        states[step] = {**states.get(step, {}), **record}
        engine['history'][-1].update(record)
        snapshot = (engine['status'] != 'interrupted' and
                    (terminal or step == source_steps or step in options.save_steps))
        recover_now = (terminal or record['window_complete'] or
                       step % options.recovery_every == 0 or snapshot)
        # Persist accepted weights BEFORE optional representation/accuracy work.
        # This also makes an interruption during that work resumable.
        if recover_now:
            _atomic_save(dict(extension_identity=identity,
                              engine=_checkpoint(engine, model), states=states), recovery_path)
        if snapshot:
            reps = extract_representations_from_model(model, task, eval_data)
            record['train_accuracy'] = maybe_accuracy(model, task, full_data)
            record['test_accuracy'] = test_accuracy(model, task, device)
            model.eval()
            values = {k: float(linear_cka(parent_reps[k], reps[k])) for k in layers}
            record['cka_parent_mean'] = sum(values.values()) / len(values) if values else float('nan')
            states[step].update(record, representations=reps, cka_parent_layers=values)
            engine['history'][-1].update(record)
            if step in options.save_steps and step != source_steps:
                _atomic_save(dict(model_state_dict=_cpu_state(model), step=step,
                                  metrics=record, extension_identity=identity),
                             folder / f'step_{step}.pt')
            _atomic_save(dict(extension_identity=identity,
                              engine=_checkpoint(engine, model), states=states), recovery_path)
        _atomic_csv(pd.DataFrame(engine['history']), folder / 'diagnostics.csv')
        window_columns = list(_window_summary(engine['window'])) + [
            'step', 'lr', 'next_lr', 'passed', 'reduced_lr', 'decision']
        _atomic_csv(pd.DataFrame(engine['windows'], columns=window_columns), folder / 'windows.csv')
        _atomic_csv(pd.DataFrame(engine['schedule']), folder / 'lr_schedule.csv')

    engine = relax_gd(model, objective, base_lr=base_lr, start_step=source_steps,
                      additional_steps=additional_steps, options=options,
                      resume=recovered['engine'] if recovered else None,
                      callback=save_event, progress=progress)
    final = states[engine['step']]
    result = dict(
        model_state_dict=engine['model_state_dict'], parameters=engine['weights'],
        parent_parameters=parent_vector, states=states, run_id=run_id,
        parent_path=str(parent_path), parent_hash=parent_hash,
        source_quench_path=str(source_path), start_steps=source_steps,
        steps=engine['step'], extension_steps=engine['step'] - source_steps,
        steps_this_call=engine['step'] - invocation_start,
        parent_loss=parent_loss, parent_grad_norm=states[0].get('grad_norm'),
        parent_accuracy=states[0].get('test_accuracy'), final_loss=final['loss'],
        final_grad_norm=final['grad_norm'], final_accuracy=final['test_accuracy'],
        window_grad_rms=final['window_grad_rms'],
        window_max_relative_movement=final['window_max_relative_movement'],
        quench_lr=base_lr, quench_lr_mode='window_scheduled',
        final_lr=engine['last_lr'], next_lr=engine['lr'],
        flow_time=engine['flow_time'], status=engine['status'], error=engine['error'],
        converged=engine['status'] == 'converged', extended_protocol=PROTOCOL,
        extension_identity=identity, continuation_state=engine,
        eval_indices=eval_indices, eval_seed=options.eval_seed, cka_n_examples=len(eval_indices),
        lr_schedule=engine['schedule'], lr_schedule_path=str(folder / 'lr_schedule.csv'),
        windows_path=str(folder / 'windows.csv'), diagnostics_path=str(folder / 'diagnostics.csv'),
        options=asdict(options), created_at=datetime.now(timezone.utc).isoformat())
    if temperature is not None:
        result['temperature'] = float(temperature)
    _atomic_save(result, final_path)
    return result, final_path, result['status']


def continue_quenches(runs, *, checkpoint_dir, quench_dir, additional_steps=120_000,
                     options=None, device=None, progress=True, continue_on_error=False):
    """Run sequentially, saving an index after each run. No trivial-run filtering.

    Input quench_path must point to the ORIGINAL quench, not a continuation.
    Index quench_path points to the new result; source_quench_path remains original.
    Do not run multiple writers against the same quench_dir concurrently.
    """
    options = options or QuenchOptions()
    _validate_budget(additional_steps)
    required = {'run_id', 'parent_path', 'quench_path'}
    if required - set(runs.columns):
        raise ValueError(f'Missing run columns: {sorted(required - set(runs.columns))}')
    if runs.run_id.duplicated().any():
        raise ValueError('The batch must contain one row per run_id.')
    index_path = Path(quench_dir) / 'extended' / 'extended_quench_files.csv'
    existing = pd.read_csv(index_path) if index_path.is_file() else pd.DataFrame()
    rows = []
    for i, (_, row) in enumerate(runs.iterrows(), 1):
        entry = {k: row[k] for k in ('experiment', 'listed_trivial', 'lr', 'batch_size', 'seed', 'weight_decay')
                 if k in row}
        entry.update(run_id=str(row.run_id), parent_path=str(row.parent_path),
                     source_quench_path=str(row.quench_path), quench_path=None,
                     protocol=PROTOCOL, options_hash=_digest(options.identity()), status='error', error=None)
        print(f'[{i}/{len(runs)}] {row.run_id}', flush=True)
        try:
            q, path, status = continue_quench(
                row, checkpoint_dir=checkpoint_dir, quench_dir=quench_dir,
                additional_steps=additional_steps, options=options, device=device, progress=progress)
            entry.update(quench_path=str(path), parent_hash=q['parent_hash'], status=status, error=q['error'])
            for key in ('steps', 'steps_this_call', 'start_steps', 'final_loss', 'final_grad_norm',
                        'window_grad_rms', 'window_max_relative_movement', 'final_lr', 'next_lr',
                        'lr_schedule_path', 'created_at'):
                entry[key] = q[key]
            print(f"  {status}: +{q['steps_this_call']} updates, total={q['steps']}, "
                  f"|g|={q['final_grad_norm']:.3g}, lr={q['final_lr']:.3g}", flush=True)
            del q
        except KeyboardInterrupt:
            entry.update(status='interrupted', error='Interrupted; accepted updates saved in recovery.pt.')
            raise
        except Exception as exc:
            entry['error'] = f'{type(exc).__name__}: {exc}'
            print(f"  ERROR: {entry['error']}", flush=True)
            if not continue_on_error:
                raise
        finally:
            rows.append(entry)
            kept = existing[~existing.run_id.astype(str).isin([r['run_id'] for r in rows])] if not existing.empty else existing
            _atomic_csv(pd.concat([kept, pd.DataFrame(rows)], ignore_index=True), index_path)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def load_continued_quench(row, *, quench_dir, options=None, require_converged=True):
    """Load the indexed result for this parent/settings. No silent old-file fallback."""
    options = options or QuenchOptions()
    get = row.get if hasattr(row, 'get') else lambda key, default=None: getattr(row, key, default)
    index = pd.read_csv(Path(quench_dir) / 'extended' / 'extended_quench_files.csv')
    match = index[index.run_id.astype(str).eq(str(get('run_id')))]
    if len(match) != 1:
        raise ValueError('No unique indexed continuation for this run.')
    record = match.iloc[0]
    if record.status in ('error', 'interrupted') or pd.isna(record.quench_path):
        raise ValueError('The most recent attempted continuation failed/interrupted; inspect the index.')
    if record.get('protocol') != PROTOCOL:
        raise ValueError('Indexed result belongs to an older protocol; run continue_quenches first.')
    if record.options_hash != _digest(options.identity()):
        raise ValueError('Indexed continuation used different stopping settings.')
    digest = state_hash(get_model_state(torch_load(get('parent_path'))))
    if record.parent_hash != digest:
        raise ValueError('Indexed continuation belongs to an older/different parent.')
    q = torch_load(record.quench_path)
    if (q.get('extended_protocol') != PROTOCOL or q['parent_hash'] != digest or
            _digest(q['extension_identity']['options']) != _digest(options.identity())):
        raise ValueError('Index and result identity disagree.')
    if require_converged and not q['converged']:
        raise ValueError(f"Quench has status={q['status']!r}, not convergence.")
    return q


