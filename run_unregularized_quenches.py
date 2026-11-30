#!/usr/bin/env python3
"""UCL runner: reuse original 40k quenches, extend to 80k, copy results to Drive.

Run from the updated Comparing_Dynamics repository in its Python environment:
    python -u run_unregularized_quenches.py
Rerun the same command/work directory to resume. No GitHub or source Drive edits.
"""
import argparse
import copy
import gc
import json
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath

COLAB_ROOT = PurePosixPath('/content/drive/MyDrive/STUDIA/PhD')
QUENCH_REL = 'unireps_memory_kill_test/quenched'
CHECKPOINT_REL = 'ICML_2026_Hessian_Eigenvectors'
OUTPUT_REL = QUENCH_REL + '/unregularized_ucl'


def rclone(*args, check=True):
    return subprocess.run(['rclone', *map(str, args)], check=check)


def atomic_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.csv.tmp')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--work-dir', type=Path,
                        default=Path('/cs/research/fca/Eigendata/quench_wd0'))
    parser.add_argument('--drive-root', default='gdrive:STUDIA/PhD')
    parser.add_argument('--inventory', type=Path,
                        help='Optional local verified_40k_runs.csv instead of downloading it')
    parser.add_argument('--prepare-only', action='store_true',
                        help='Download inventory and print selection; no checkpoints or training')
    parser.add_argument('--upload-only', action='store_true',
                        help='Retry upload of existing local results; no training')
    args = parser.parse_args()
    if not shutil.which('rclone'):
        raise RuntimeError('rclone is missing. Use the UCL environment with rclone configured.')
    import pandas as pd

    work = args.work_dir.expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    # Prevent two jobs from writing the same local index/recovery files.
    import fcntl
    lock = (work / 'runner.lock').open('w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError(f'Another runner is already using {work}') from None
    inputs, outputs = work / 'inputs', work / 'outputs'
    outputs.mkdir(exist_ok=True)
    remote = args.drive_root.rstrip('/')
    destination = remote + '/' + OUTPUT_REL
    rclone('lsd', remote.split(':', 1)[0] + ':')

    def publish():
        index = outputs / 'fixed_80k/quench_files.csv'
        if index.exists():
            frame = pd.read_csv(index)
            def colab_path(value):
                if not isinstance(value, str) or not value:
                    return value
                path = Path(value)
                for local_root, drive_relative in (
                    (outputs, OUTPUT_REL), (inputs, ''),
                ):
                    try:
                        suffix = path.relative_to(local_root)
                    except ValueError:
                        continue
                    return str(COLAB_ROOT / drive_relative / suffix.as_posix())
                return value
            for column in frame.columns:
                if 'path' in column:
                    frame[column] = frame[column].map(colab_path)
            atomic_csv(frame, outputs / 'quench_files_colab.csv')
        print(f'Copying saved outputs to {destination}', flush=True)
        rclone('copy', outputs, destination, '--exclude', '*.tmp')

    if args.upload_only:
        publish()
        return

    inventory = args.inventory
    if inventory is None:
        inventory = work / 'verified_40k_runs.csv'
        rclone('copyto', remote + '/' + QUENCH_REL +
               '/extended/verified_40k_runs.csv', inventory)
    table = pd.read_csv(inventory)
    required = {'run_id', 'weight_decay', 'parent_path', 'quench_path'}
    if required - set(table):
        raise ValueError(f'Inventory missing columns: {sorted(required - set(table))}')
    selected = table.loc[pd.to_numeric(table.weight_decay, errors='raise').eq(0)].copy()
    if 'discovery_skipped' in selected:
        selected = selected.loc[~selected.discovery_skipped.astype(str).str.lower().eq('true')]
    if selected.empty or not selected.run_id.is_unique:
        raise ValueError('Expected a nonempty inventory with unique unregularized run IDs.')
    if selected.parent_path.isna().any():
        raise ValueError('Missing parent paths for: ' + ', '.join(
            selected.loc[selected.parent_path.isna(), 'run_id']))
    atomic_csv(selected, outputs / 'selected_runs.csv')
    print(f'{len(selected)} unregularized runs; trivial runs INCLUDED.', flush=True)
    if 'experiment' in selected:
        print(selected.groupby('experiment').size().to_string(), flush=True)
    print('Fixed LR; target 80,000 total steps; reuse verified 40k where possible.', flush=True)
    print(f'Local results: {outputs}\nDrive results: {destination}', flush=True)
    if args.prepare_only:
        return

    repo = args.repo.expanduser().resolve()
    if not (repo / 'unireps/quench.py').is_file():
        raise RuntimeError('Run from Comparing_Dynamics, or supply --repo /path/to/Comparing_Dynamics')
    sys.path.insert(0, str(repo))
    import torch
    from unireps import quench as uq
    if not hasattr(uq, 'extend_quenches'):
        raise RuntimeError('This repository lacks unireps.quench.extend_quenches. Use your updated repository.')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in this Python environment; no CPU batch was started.')
    print('GPU:', torch.cuda.get_device_name(0), flush=True)

    # Only redirect dataset storage. Saved configs and cache identities stay unchanged.
    original_builder = uq.build_task_for_model
    def build_with_local_data(model, cfg, device):
        local_cfg = copy.deepcopy(cfg)
        local_cfg.task_params['data_dir'] = str(work / 'datasets')
        return original_builder(model, local_cfg, device)
    uq.build_task_for_model = build_with_local_data

    def stage(value):
        path = PurePosixPath(str(value))
        try:
            relative = path.relative_to(COLAB_ROOT)
        except ValueError:
            raise ValueError(f'Expected a Colab Drive path, got: {value}') from None
        if '..' in relative.parts:
            raise ValueError(f'Invalid input path: {value}')
        local = inputs / relative.as_posix()
        local.parent.mkdir(parents=True, exist_ok=True)
        rclone('copyto', remote + '/' + relative.as_posix(), local)
        return str(local)

    checkpoint_dir = inputs / CHECKPOINT_REL
    try:
        for number, (_, row) in enumerate(selected.iterrows(), 1):
            run_id = str(row.run_id)
            if '/' in run_id or '\\' in run_id or run_id in {'.', '..'}:
                raise ValueError(f'Invalid run ID: {run_id}')
            print(f'\n=== {number}/{len(selected)}: {run_id} ===', flush=True)
            config_path = None
            for subdir in ('', 'extended_preparation/'):
                relative = f'{CHECKPOINT_REL}/{subdir}Config_{run_id}'
                target = inputs / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                result = rclone('copyto', remote + '/' + relative, target, check=False)
                if result.returncode == 0:
                    config_path = target
                    break
            if config_path is None:
                raise RuntimeError(f'Could not download config for {run_id}')
            cfg = json.loads(config_path.read_text())
            for params in ('task_params', 'opt_params'):
                if float((cfg.get(params) or {}).get('weight_decay', 0)) != 0:
                    raise ValueError(f'{run_id}: saved {params} has nonzero weight decay.')
            if (cfg.get('task_params') or {}).get('random_baseline', False):
                raise ValueError(f'{run_id}: randomized dataset needs its original saved data.')
            row = row.copy()
            row['parent_path'] = stage(row.parent_path)
            row['quench_path'] = stage(row.quench_path) if pd.notna(row.quench_path) else None
            task_name = str(cfg['task_name']).lower().replace('-', '_')
            if task_name in {'fashion_mnist', 'fashionmnist', 'fmnist'}:
                lr = 0.003
            elif task_name == 'mnist' or ('mnist' in task_name and 'under' in task_name):
                lr = 0.01
            else:
                raise ValueError(f'Unsupported task: {task_name}')
            if pd.notna(row.get('quench_lr')) and float(row.quench_lr) != lr:
                raise ValueError(f'{run_id}: inventory quench LR differs from expected {lr}')
            row['quench_lr'] = lr
            uq.extend_quenches(
                pd.DataFrame([row]), checkpoint_dir=checkpoint_dir,
                quench_dir=outputs, device=torch.device('cuda:0'),
                eval_seed=20260930, n_eval=512, continue_on_error=False,
            )
            publish()
            gc.collect()
            torch.cuda.empty_cache()
    except BaseException:
        print('Stopped. Local saved results are retained; rerun the same command to resume.', flush=True)
        try:
            publish()
        except Exception as upload_error:
            print(f'Upload failed: {upload_error}\nRetry with --upload-only.', flush=True)
        raise
    finally:
        uq.build_task_for_model = original_builder
    print('All selected unregularized quenches completed and uploaded.', flush=True)


if __name__ == '__main__':
    main()
