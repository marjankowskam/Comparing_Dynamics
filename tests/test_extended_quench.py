"""Small CPU tests; no datasets, Drive access, W&B runs, or GPU required."""
import copy
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from comparing_dynamics.config import Config
from unireps import extended_quench as eq
from unireps.runs import state_hash, torch_load


def scalar(value):
    model = torch.nn.Linear(1, 1, bias=False).double()
    with torch.no_grad():
        model.weight.fill_(value)
    return model


def opts(**kwargs):
    defaults = dict(min_steps=0, max_steps=100, window_steps=2, stable_windows=2,
                    log_every=1, recovery_every=1, save_steps=())
    defaults.update(kwargs)
    return eq.QuenchOptions(**defaults)


def test_backtracking_stabilizes_sharp_quadratic():
    m = scalar(1.)
    q = eq.relax_gd(m, lambda: 50 * m.weight.square().sum(), base_lr=.1,
                    start_step=0, options=opts(), progress=False)
    assert q['status'] == 'converged'
    assert q['backtracks'] > 0
    assert q['lr'] < .1
    losses = [r['loss'] for r in q['history']]
    assert all(b <= a for a, b in zip(losses, losses[1:]))
    assert q['history'][-1]['grad_norm'] <= 1e-3


def test_small_gradient_does_not_hide_flat_direction_drift():
    m = scalar(10.)
    q = eq.relax_gd(m, lambda: .0009 * m.weight.sum(), base_lr=1., start_step=0,
                    options=opts(max_steps=60, window_steps=20), progress=False)
    assert q['history'][-1]['grad_norm'] < 1e-3
    assert q['status'] == 'max_steps'
    windows = [r for r in q['history'] if r['window_time'] == 0 and r['step'] > 0]
    assert windows and all(r['relative_drift'] > 1e-3 for r in windows)
    assert q['passes'] == 0


def test_windows_use_accumulated_lr_not_iteration_count():
    m = scalar(1.)
    q = eq.relax_gd(m, lambda: 50 * m.weight.square().sum(), base_lr=.1, start_step=0,
                    options=opts(grad_tol=1e9, drift_tol=1e9, max_steps=40), progress=False)
    assert q['status'] == 'converged'
    assert q['flow_time'] >= .4 - 1e-12  # TWO complete windows, each 2 * original lr
    assert q['step'] > 4  # shrinking the lr cannot pass the test after just four steps


@pytest.mark.parametrize('interrupt_step', [7, 9])
def test_resume_preserves_drift_anchor_clock_and_history(interrupt_step):
    settings = opts(window_steps=7, max_steps=60, grad_tol=1e-10, drift_tol=1e-10)
    a = scalar(1.)
    expected = eq.relax_gd(a, lambda: a.weight.square().sum(), base_lr=.1,
                           start_step=0, options=settings, progress=False)
    b = scalar(1.)
    saved = {}

    def interrupt(engine, record, terminal):
        if record['step'] == interrupt_step:
            saved.update(copy.deepcopy(engine))
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        eq.relax_gd(b, lambda: b.weight.square().sum(), base_lr=.1, start_step=0,
                    options=settings, callback=interrupt, progress=False)
    c = scalar(999.)
    actual = eq.relax_gd(c, lambda: c.weight.square().sum(), base_lr=.1, start_step=0,
                         options=settings, resume=saved, progress=False)
    assert torch.equal(a.weight, c.weight)
    for key in ('step', 'flow_time', 'window_time', 'passes', 'lr', 'status'):
        assert actual[key] == expected[key]
    pd.testing.assert_frame_equal(pd.DataFrame(actual['history']), pd.DataFrame(expected['history']))


def test_minimum_step_budget_and_two_windows():
    m = scalar(0.)
    q = eq.relax_gd(m, lambda: m.weight.square().sum(), base_lr=.1, start_step=4,
                    options=opts(min_steps=8, max_steps=20), progress=False)
    assert q['status'] == 'converged'
    assert q['step'] == 10  # the window ending at 6 is not eligible


def test_failed_line_search_restores_weights_and_never_claims_convergence():
    m = scalar(1.)
    q = eq.relax_gd(m, lambda: 50 * m.weight.square().sum(), base_lr=.1, start_step=0,
                    options=opts(min_lr=.09), progress=False)
    assert q['status'] == 'line_search_failed'
    assert q['step'] == 0
    assert m.weight.item() == 1.


def test_nonfinite_source_is_saved_as_failure():
    m = scalar(-1.)
    q = eq.relax_gd(m, lambda: m.weight.log().sum(), base_lr=.1, start_step=0,
                    options=opts(), progress=False)
    assert q['status'] == 'non_finite'


def test_convergence_does_not_count_just_one_good_window():
    m = scalar(0.)
    q = eq.relax_gd(m, lambda: m.weight.square().sum(), base_lr=.1, start_step=0,
                    options=opts(max_steps=3), progress=False)
    assert q['status'] == 'max_steps'
    assert q['passes'] == 1


@pytest.fixture
def saved_run(tmp_path, monkeypatch):
    # Exercise the actual wrapper, disk writes and result layout using tiny deterministic data.
    from unireps import quench

    class Task:
        def __init__(self, model):
            self.model = model

        def get_full_data(self):
            return torch.ones(6, 1), torch.zeros(6, dtype=torch.long)

        def initial_loss_weights(self):
            return {}

        def predict(self, data, model):
            return model(data[0])

        def balanced_loss_fn(self, data, y, weights):
            return self.model.weight.square().sum()

        def evaluate(self, model, device):
            return {'accuracy': 1.}

    def build(state, cfg, device):
        m = torch.nn.Linear(1, 1, bias=False).to(device)
        m.load_state_dict(state)
        return m

    monkeypatch.setattr(quench, 'build_model_from_state', build)
    monkeypatch.setattr(quench, 'build_task_for_model', lambda model, cfg, device: Task(model))
    cfg = Config(model_name='test', task_name='mnist', task_params={'weight_decay': 0.},
                 opt_name='sgd', opt_params={'lr': .1, 'batch_size': 1})
    cfg.save_to_file('run', str(tmp_path) + '/')
    parent = {'weight': torch.tensor([[1.]])}
    child = {'weight': torch.tensor([[.25]])}
    parent_path = tmp_path / 'Model_run.pt'
    source_path = tmp_path / 'old_quench.pt'
    torch.save(parent, parent_path)
    torch.save(dict(model_state_dict=child, parent_parameters=torch.tensor([1.]),
                    steps=4, quench_lr=.1, states={0: {'loss': 1., 'grad_norm': 2.},
                    4: {'loss': .0625, 'grad_norm': .5}}, cache_identity={
                    'parent_hash': state_hash(parent), 'config': quench.stable_signature(vars(cfg))}), source_path)
    row = SimpleNamespace(run_id='run', parent_path=str(parent_path), quench_path=str(source_path))
    return tmp_path, row


def test_wrapper_keeps_source_and_saves_compatible_final(saved_run):
    root, row = saved_run
    before = (root / 'old_quench.pt').read_bytes()
    settings = opts(min_steps=4, max_steps=100, save_steps=(8,), n_eval=4)
    q, path, status = eq.extend_quench(row, checkpoint_dir=root, quench_dir=root / 'quenched',
                                      options=settings, progress=False)
    assert before == (root / 'old_quench.pt').read_bytes()
    assert status == 'converged'
    assert q['steps'] > 4 and q['extension_steps'] == q['steps'] - 4
    assert q['parent_parameters'].item() == 1.
    assert q['states'][4]['loss'] == .0625
    assert q['final_loss'] == q['states'][q['steps']]['loss']
    assert set(q['states'][0]['representations']) == {'logits'}
    assert (path.parent / 'step_8.pt').is_file()
    assert (path.parent / 'recovery.pt').is_file()
    assert (path.parent / 'diagnostics.csv').is_file()
    again, again_path, _ = eq.extend_quench(row, checkpoint_dir=root, quench_dir=root / 'quenched',
                                          options=settings, progress=False)
    assert again_path == path and torch.equal(again['parameters'], q['parameters'])


def test_parent_mismatch_rejected_before_continuing(saved_run):
    root, row = saved_run
    torch.save({'weight': torch.tensor([[2.]])}, row.parent_path)
    with pytest.raises(ValueError, match='selected parent'):
        eq.extend_quench(row, checkpoint_dir=root, quench_dir=root / 'quenched',
                         options=opts(), progress=False)
    assert not (root / 'quenched').exists()


def test_objective_mismatch_rejected(saved_run):
    root, row = saved_run
    cfg = Config.load_from_file('run', str(root) + '/')
    cfg.task_params['weight_decay'] = .01
    cfg.save_to_file('run', str(root) + '/')
    with pytest.raises(ValueError, match='different objectives'):
        eq.extend_quench(row, checkpoint_dir=root, quench_dir=root / 'quenched',
                         options=opts(), progress=False)


def test_saved_endpoint_loss_mismatch_rejected(saved_run):
    root, row = saved_run
    q = torch_load(row.quench_path)
    q['final_loss'] = 123.
    torch.save(q, row.quench_path)
    with pytest.raises(ValueError, match='endpoint loss disagrees'):
        eq.extend_quench(row, checkpoint_dir=root, quench_dir=root / 'quenched',
                         options=opts(), progress=False)


def test_wrapper_recovers_without_repeating_completed_updates(saved_run, monkeypatch):
    root, row = saved_run
    settings = opts(min_steps=4, max_steps=100, save_steps=(8,), n_eval=4)
    original_save = eq._atomic_save

    def interrupt_after_recovery(obj, path):
        original_save(obj, path)
        if str(path).endswith('recovery.pt') and obj['engine']['step'] == 9:
            raise KeyboardInterrupt

    monkeypatch.setattr(eq, '_atomic_save', interrupt_after_recovery)
    with pytest.raises(KeyboardInterrupt):
        eq.extend_quench(row, checkpoint_dir=root, quench_dir=root / 'interrupted',
                         options=settings, progress=False)
    monkeypatch.setattr(eq, '_atomic_save', original_save)
    actual, _, _ = eq.extend_quench(row, checkpoint_dir=root, quench_dir=root / 'interrupted',
                                    options=settings, progress=False)
    expected, _, _ = eq.extend_quench(row, checkpoint_dir=root, quench_dir=root / 'uninterrupted',
                                      options=settings, progress=False)
    assert torch.equal(actual['parameters'], expected['parameters'])
    assert actual['steps'] == expected['steps']
    assert actual['flow_time'] == expected['flow_time']
    assert actual['status'] == expected['status']


def test_batch_index_and_strict_loader(saved_run):
    root, row = saved_run
    settings = opts(max_steps=7, n_eval=4)  # deliberately hit cap before stationarity
    runs = pd.DataFrame([vars(row)])
    result = eq.extend_quenches(runs, checkpoint_dir=root, quench_dir=root / 'quenched',
                                options=settings, progress=False)
    assert result.iloc[0].status == 'max_steps'
    with pytest.raises(ValueError, match='not convergence'):
        eq.load_extended_quench(row, quench_dir=root / 'quenched', options=settings)
    q = eq.load_extended_quench(row, quench_dir=root / 'quenched', options=settings, require_converged=False)
    assert q['steps'] == 7
    with pytest.raises(ValueError, match='different stopping settings'):
        eq.load_extended_quench(row, quench_dir=root / 'quenched', options=replace(settings, grad_tol=.1))
    torch.save({'weight': torch.tensor([[2.]])}, row.parent_path)
    with pytest.raises(ValueError, match='older/different parent'):
        eq.load_extended_quench(row, quench_dir=root / 'quenched', options=settings, require_converged=False)


def test_error_cannot_silently_fall_back_to_an_old_index_entry(saved_run):
    root, row = saved_run
    settings = opts(max_steps=7)
    runs = pd.DataFrame([vars(row)])
    eq.extend_quenches(runs, checkpoint_dir=root, quench_dir=root / 'quenched', options=settings, progress=False)
    runs.loc[0, 'quench_path'] = str(root / 'missing.pt')
    result = eq.extend_quenches(runs, checkpoint_dir=root, quench_dir=root / 'quenched',
                                options=settings, progress=False, continue_on_error=True)
    assert result.iloc[0].status == 'error'
    with pytest.raises(ValueError, match='most recent attempted extension failed'):
        eq.load_extended_quench(row, quench_dir=root / 'quenched', options=settings, require_converged=False)
