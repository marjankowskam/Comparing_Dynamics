"""Continue a saved quench with deterministic GD and an automatic stopping rule.

The original quench is read-only. All step counts include its completed steps.
Backtracking is bounded by base_lr / 8 by default, with a relative floating-point
allowance in the loss comparison. Hitting a numerical limit is NOT convergence.
Only converged or budget-completed results are reused without another attempt.
"""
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


PROTOCOL = 'extended_quench_v2_bounded_backtracking'


@dataclass(frozen=True)
class QuenchOptions:
    grad_tol: float = 1e-3
    drift_tol: float = 1e-3
    window_steps: int = 5_000  # window duration = this times the original GD lr
    stable_windows: int = 2
    min_steps: int = 40_000
    max_steps: int = 160_000  # TOTAL steps, not another 160k after the old quench
    log_every: int = 1_000
    recovery_every: int = 1_000
    save_steps: tuple = (80_000, 160_000)
    armijo: float = 1e-4
    shrink: float = 0.5
    max_lr_halvings: int = 3  # global floor: base_lr * shrink ** max_lr_halvings
    loss_roundoff_factor: float = 8.0  # relative comparison allowance, in dtype eps
    min_lr: float = 1e-12
    max_backtracks: int = 30
    eval_seed: int = 20260930
    n_eval: int = 512

    def __post_init__(self):
        for key in ('grad_tol', 'drift_tol', 'min_lr', 'loss_roundoff_factor'):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f'{key} must be finite and positive')
        for key in ('window_steps', 'stable_windows', 'max_steps', 'log_every',
                    'recovery_every', 'max_backtracks', 'n_eval'):
            if not isinstance(getattr(self, key), int) or getattr(self, key) < 1:
                raise ValueError(f'{key} must be a positive integer')
        if not isinstance(self.min_steps, int) or not 0 <= self.min_steps < self.max_steps:
            raise ValueError('Require 0 <= min_steps < max_steps')
        if not 0 < self.shrink < 1 or not 0 < self.armijo < 1:
            raise ValueError('shrink and armijo must lie in (0, 1)')
        if not isinstance(self.max_lr_halvings, int) or self.max_lr_halvings < 0:
            raise ValueError('max_lr_halvings must be a nonnegative integer')
        if any(not isinstance(s, int) or s < 0 for s in self.save_steps):
            raise ValueError('save_steps must contain nonnegative integers')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _vector(model):
    return torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()


@torch.no_grad()
def _put_vector(model, vector):
    offset = 0
    for p in model.parameters():
        p.copy_(vector[offset:offset + p.numel()].view_as(p))
        offset += p.numel()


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


def relax_gd(model, objective, *, base_lr, start_step=40_000,
             options=None, resume=None, callback=None, progress=True):
    """Core engine; objective() returns the scalar full-data regularized loss.

    callback(engine, record, terminal) is called at scalar/checkpoint/window events.
    Its engine argument is fully resumable, including the unfinished drift window.
    Resume on the same device/dtype for reproducible numerical trajectories.
    Stopping is approximate first-order stationarity, not a minimum certificate.
    """
    options = options or QuenchOptions()
    if not math.isfinite(base_lr) or base_lr < options.min_lr:
        raise ValueError('base_lr must be finite and >= min_lr')
    if not isinstance(start_step, int) or not 0 <= start_step <= options.max_steps:
        raise ValueError('start_step must lie between zero and max_steps')
    model.eval()  # no dropout, changing batch statistics, or stochastic batches
    if resume is None:
        engine = dict(step=start_step, flow_time=start_step * base_lr,
                      window_time=0., anchor=_vector(model).cpu(), passes=0,
                      lr=base_lr, backtracks=0, history=[], status='running')
    else:
        engine = copy.deepcopy(resume)
        model.load_state_dict(engine['model_state_dict'], strict=True)
        engine['status'] = 'running'
    device = next(model.parameters()).device
    anchor = engine['anchor'].to(device)
    window_duration = options.window_steps * base_lr
    lr_floor = max(options.min_lr, base_lr * options.shrink ** options.max_lr_halvings)
    status = 'running'
    bar = tqdm(total=options.max_steps, initial=engine['step'],
               desc='Extended quench', leave=False, disable=not progress)
    try:
        while True:
            model.zero_grad(set_to_none=True)
            loss = objective()
            if loss.ndim != 0:
                raise ValueError('objective() must return a scalar loss')
            if bool(torch.isfinite(loss)):
                loss.backward()
                g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p))
                               .detach().reshape(-1) for p in model.parameters()])
                g2 = float(g.double().square().sum())
            else:
                g2 = float('nan')
            value, grad_norm = float(loss.detach()), math.sqrt(g2)
            w = _vector(model)
            drift = float('nan')
            window_end = engine['window_time'] >= window_duration * (1 - 1e-12)
            if window_end:
                drift = float((w.double() - anchor.double()).norm() /
                              anchor.double().norm().clamp_min(1.0))
                passed = (grad_norm <= options.grad_tol and drift <= options.drift_tol
                          and engine['step'] >= options.min_steps)
                engine['passes'] = engine['passes'] + 1 if passed else 0
                anchor = w.clone()
                engine['anchor'] = anchor.cpu()
                engine['window_time'] = 0.0
            if not math.isfinite(value) or not math.isfinite(grad_norm):
                status = 'non_finite'
            elif engine['passes'] >= options.stable_windows:
                status = 'converged'
            elif engine['step'] >= options.max_steps:
                status = 'max_steps'

            record = dict(step=engine['step'], loss=value, grad_norm=grad_norm,
                          lr=engine['lr'], flow_time=engine['flow_time'],
                          lr_floor=lr_floor,
                          loss_roundoff_tol=(options.loss_roundoff_factor *
                                             torch.finfo(loss.dtype).eps * abs(value)),
                          window_time=engine['window_time'], relative_drift=drift,
                          stable_windows=engine['passes'], backtracks=engine['backtracks'],
                          weight_norm=float(w.double().norm()), status=status)
            if (engine['history'] and engine['history'][-1]['step'] == engine['step']
                    and not window_end):
                # A recovery saved exactly at a window boundary has already checked
                # that window. Preserve its diagnostic without counting it twice.
                record['relative_drift'] = engine['history'][-1]['relative_drift']

            def emit(terminal=False):
                engine['status'] = record['status'] = status
                if engine['history'] and engine['history'][-1]['step'] == engine['step']:
                    engine['history'][-1] = dict(record)
                else:
                    engine['history'].append(dict(record))
                engine['model_state_dict'] = _cpu_state(model)
                if callback:
                    callback(engine, dict(record), terminal)

            if (status != 'running' or window_end or not engine['history'] or
                    engine['step'] % options.log_every == 0 or
                    engine['step'] % options.recovery_every == 0 or
                    engine['step'] in options.save_steps):
                emit(status != 'running')
            if status != 'running':
                break

            # Try one larger step after a prior reduction, capped at the original lr.
            # No momentum or preconditioning: the search direction is always -g.
            trial_lr = min(base_lr, max(lr_floor, engine['lr'] / options.shrink))
            accepted = False
            failure_status = 'line_search_failed'
            trial_value = float('nan')
            for _ in range(options.max_backtracks + 1):
                candidate = w - trial_lr * g
                if g2 > 0 and torch.equal(candidate, w):
                    failure_status = 'precision_stalled'
                    break  # finite-precision stagnation is NOT convergence
                _put_vector(model, candidate)
                with torch.no_grad():
                    trial_value = float(objective())
                # Account for finite-precision loss comparisons without changing
                # gradient/drift tolerances or allowing a large absolute increase.
                target = (value - options.armijo * trial_lr * g2 +
                          record['loss_roundoff_tol'])
                if math.isfinite(trial_value) and trial_value <= target:
                    accepted = True
                    break
                engine['backtracks'] += 1
                if trial_lr <= lr_floor:
                    failure_status = 'step_size_limit'
                    break
                trial_lr = max(lr_floor, trial_lr * options.shrink)
            if not accepted:
                _put_vector(model, w)
                status = failure_status
                record['backtracks'] = engine['backtracks']
                record.update(last_trial_lr=trial_lr, last_trial_loss=trial_value)
                emit(True)
                break
            engine['lr'] = trial_lr
            engine['step'] += 1
            engine['flow_time'] += trial_lr
            engine['window_time'] += trial_lr
            bar.update(1)
    finally:
        bar.close()
    return engine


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


def extend_quench(row, *, checkpoint_dir, quench_dir, source_path=None,
                  options=None, device=None, progress=True):
    """Continue one row from runs.discover_runs (or a Series/dict with the same keys).

    Required row fields: run_id, parent_path, quench_path (or supply source_path).
    Returns (legacy-compatible result, result_path, status). Original files are never
    overwritten. Repeating the same call resumes recovery.pt or reuses result.pt.
    """
    from .quench import (build_model_from_state, build_task_for_model, full_batch_loss,
                         extract_representations_from_model, maybe_accuracy, test_accuracy)
    from .metrics import linear_cka
    options = options or QuenchOptions()
    get = row.get if hasattr(row, 'get') else lambda key, default=None: getattr(row, key, default)
    run_id = str(get('run_id'))
    source_path = source_path if source_path is not None else get('quench_path')
    parent_path = get('parent_path')
    if not isinstance(source_path, (str, Path)) or not Path(source_path).is_file():
        raise FileNotFoundError(f'{run_id}: supply the existing quench_path/source_path.')
    if not isinstance(parent_path, (str, Path)) or not Path(parent_path).is_file():
        raise FileNotFoundError(f'{run_id}: selected parent checkpoint is missing.')
    source_path, parent_path = Path(source_path), Path(parent_path)
    q = torch_load(source_path)
    if q.get('extended_protocol'):
        raise ValueError('Pass the ORIGINAL quench_path; recovery is automatic in its extended folder.')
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
    source_steps = int(q['steps'])
    base_lr = float(q['quench_lr'])
    temperature = q.get('temperature', get('temperature'))
    if temperature is None and cfg.task_params.get('batch_size'):
        temperature = cfg.opt_params.get('lr', float('nan')) / cfg.task_params['batch_size']
    if not 0 <= source_steps < options.max_steps:
        raise ValueError('The source must have fewer total steps than max_steps.')
    source_state = get_model_state(q if 'model_state_dict' in q or 'state_dict' in q
                                   else q['states'].get(source_steps, q['states'].get(str(source_steps))))
    old_final = q.get('states', {}).get(source_steps, q.get('states', {}).get(str(source_steps), {}))
    source_loss = q.get('final_loss', old_final.get('metrics', old_final).get('loss'))
    identity = dict(protocol=PROTOCOL, parent_hash=parent_hash,
                    source_hash=state_hash(source_state), source_steps=source_steps,
                    base_lr=base_lr, objective=_objective_identity(cfg), options=asdict(options))
    tag = _digest(identity)[:16]
    folder = Path(quench_dir) / 'extended' / f'{safe_filename(run_id)}_{tag}'
    final_path, recovery_path = folder / 'result.pt', folder / 'recovery.pt'
    if final_path.is_file():
        result = torch_load(final_path)
        if _digest(result['extension_identity']) != _digest(identity):
            raise ValueError(f'Extension identity mismatch: {final_path}')
        if result['status'] in ('converged', 'max_steps'):
            return result, final_path, result['status']
    recovered = torch_load(recovery_path) if recovery_path.is_file() else None
    if recovered and _digest(recovered['extension_identity']) != _digest(identity):
        raise ValueError(f'Extension identity mismatch: {recovery_path}')
    if recovered and recovered['engine'].get('status') == 'non_finite':
        recovered = None  # retry from the original finite source, not invalid weights

    task = build_task_for_model(model, cfg, device)
    full_data, weights = task.get_full_data(), task.initial_loss_weights()
    if not isinstance(full_data, (tuple, list)) or len(full_data) != 2:
        raise ValueError('This UniReps adapter expects full_data=(images, labels).')
    n = len(full_data[0])
    generator = torch.Generator(device='cpu').manual_seed(options.eval_seed)
    eval_indices = torch.randperm(n, generator=generator)[:min(options.n_eval, n)]
    eval_data = tuple(x[eval_indices.to(x.device)] for x in full_data)
    # Recompute parent/40k representations on the declared common examples. Legacy
    # files may have used full-data CKA or a different subset; do not mix their reps.
    parent_reps = extract_representations_from_model(model, task, eval_data)
    model.eval()
    parent_loss = float(full_batch_loss(model, task, full_data, weights).detach())
    states = {}
    for step, state in q.get('states', {}).items():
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
                         'Check the dataset, normalization, regularization, and source checkpoint.')
    del q, parent_state, source_state
    model.eval()
    if recovered:
        states = recovered['states']
    layers = [k for k in parent_reps if k != 'logits']

    def objective():
        return full_batch_loss(model, task, full_data, weights)

    def save_event(engine, record, terminal):
        step = engine['step']
        existing = states.get(step, {})
        record = dict(record)
        record['normalized_displacement'] = float(
            (_vector(model).cpu().double() - parent_vector.double()).norm() /
            parent_vector.double().norm().clamp_min(1e-30))
        snapshot = terminal or step == source_steps or step in options.save_steps
        if snapshot:
            reps = extract_representations_from_model(model, task, eval_data)
            record['train_accuracy'] = maybe_accuracy(model, task, full_data)
            record['test_accuracy'] = test_accuracy(model, task, device)
            model.eval()
            values = {k: linear_cka(parent_reps[k], reps[k]) for k in layers}
            record['cka_parent_mean'] = (sum(values.values()) / len(values)
                                         if values else float('nan'))
            states[step] = {**existing, **record, 'representations': reps,
                            'cka_parent_layers': values}
            if step in options.save_steps and step != source_steps:
                _atomic_save(dict(model_state_dict=engine['model_state_dict'], step=step,
                                  metrics=record, extension_identity=identity),
                             folder / f'step_{step}.pt')
        else:
            states[step] = {**existing, **record}
        # Scalars remain tiny; no growing list of full parameter vectors.
        engine['history'][-1].update(record)
        _atomic_csv(pd.DataFrame(engine['history']), folder / 'diagnostics.csv')
        if step % options.recovery_every == 0 or snapshot:
            _atomic_save(dict(extension_identity=identity, engine=engine, states=states), recovery_path)

    engine = relax_gd(model, objective, base_lr=base_lr, start_step=source_steps,
                      options=options, resume=recovered['engine'] if recovered else None,
                      callback=save_event, progress=progress)
    final = states[engine['step']]
    result = dict(model_state_dict=engine['model_state_dict'], parameters=_vector(model).cpu(),
                  parent_parameters=parent_vector, states=states, run_id=run_id,
                  parent_path=str(parent_path), parent_hash=parent_hash,
                  source_quench_path=str(source_path), start_steps=source_steps,
                  steps=engine['step'], extension_steps=engine['step'] - source_steps,
                  parent_loss=parent_loss, parent_grad_norm=states[0].get('grad_norm'),
                  parent_accuracy=states[0].get('test_accuracy'), final_loss=final['loss'],
                  final_grad_norm=final['grad_norm'], final_accuracy=final['test_accuracy'],
                  quench_lr=base_lr, quench_lr_mode='bounded_backtracking', final_lr=engine['lr'],
                  flow_time=engine['flow_time'], status=engine['status'],
                  converged=engine['status'] == 'converged', extended_protocol=PROTOCOL,
                  extension_identity=identity, eval_indices=eval_indices,
                  eval_seed=options.eval_seed, cka_n_examples=len(eval_indices),
                  created_at=datetime.now(timezone.utc).isoformat())
    if temperature is not None:
        result['temperature'] = float(temperature)
    _atomic_save(result, final_path)
    return result, final_path, result['status']


def extend_quenches(runs, *, checkpoint_dir, quench_dir, options=None,
                   device=None, progress=True, continue_on_error=False):
    """Sequential batch over existing discovered/selected rows; keep no model list.

    quench_path must name each original completed quench. The returned CSV/table
    contains exact extended paths and statuses, so analysis need not glob old files.
    """
    options = options or QuenchOptions()
    required = {'run_id', 'parent_path', 'quench_path'}
    if required - set(runs.columns):
        raise ValueError(f'Missing run columns: {sorted(required - set(runs.columns))}')
    if runs.run_id.duplicated().any():
        raise ValueError('The batch must contain one row per run_id.')
    index_path = Path(quench_dir) / 'extended' / 'extended_quench_files.csv'
    existing = pd.read_csv(index_path) if index_path.is_file() else pd.DataFrame()
    rows = []
    for i, row in enumerate(runs.itertuples(index=False), 1):
        entry = dict(run_id=row.run_id, parent_path=str(row.parent_path),
                     source_quench_path=str(row.quench_path), quench_path=None,
                     options_hash=_digest(asdict(options)), status='error', error=None)
        print(f'[{i}/{len(runs)}] {row.run_id}', flush=True)
        try:
            q, path, status = extend_quench(
                row, checkpoint_dir=checkpoint_dir, quench_dir=quench_dir,
                options=options, device=device, progress=progress)
            entry.update(quench_path=str(path), parent_hash=q['parent_hash'], status=status,
                         steps=q['steps'], final_loss=q['final_loss'], final_grad_norm=q['final_grad_norm'],
                         final_lr=q['final_lr'], created_at=q['created_at'])
            print(f"  {status}: step={q['steps']}, |g|={q['final_grad_norm']:.3g}, lr={q['final_lr']:.3g}", flush=True)
            del q
        except Exception as exc:
            entry['error'] = f'{type(exc).__name__}: {exc}'
            print(f"  ERROR: {entry['error']}", flush=True)
            if not continue_on_error:
                raise
        finally:
            rows.append(entry)
            kept = existing[~existing.run_id.isin([r['run_id'] for r in rows])] if not existing.empty else existing
            _atomic_csv(pd.concat([kept, pd.DataFrame(rows)], ignore_index=True), index_path)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def load_extended_quench(row, *, quench_dir, options=None, require_converged=True):
    """Load the indexed extension for the exact selected parent; no old-file fallback."""
    options = options or QuenchOptions()
    get = row.get if hasattr(row, 'get') else lambda key, default=None: getattr(row, key, default)
    index = pd.read_csv(Path(quench_dir) / 'extended' / 'extended_quench_files.csv')
    match = index[index.run_id.eq(str(get('run_id')))]
    if len(match) != 1:
        raise ValueError('No unique indexed extension for this run.')
    record = match.iloc[0]
    if record.status == 'error' or pd.isna(record.quench_path):
        raise ValueError('The most recent attempted extension failed; inspect the index error column.')
    if record.options_hash != _digest(asdict(options)):
        raise ValueError('Indexed extension used different stopping settings.')
    digest = state_hash(get_model_state(torch_load(get('parent_path'))))
    if record.parent_hash != digest:
        raise ValueError('Indexed extension belongs to an older/different parent.')
    q = torch_load(record.quench_path)
    if q['parent_hash'] != digest or _digest(q['extension_identity']['options']) != _digest(asdict(options)):
        raise ValueError('Index and result identity disagree.')
    if require_converged and not q['converged']:
        raise ValueError(f"Quench stopped with status={q['status']!r}, not convergence.")
    return q
