"""Run the unmodified course checker in isolated copies of this module.

From the course root, with its Python environment:
    python verification/verify_training_network.py
    python verification/verify_training_network.py --tasks 8 9

The PyTorch/Jupyter/Marimo course dependencies and a python3 kernel must be
installed. Task 6 may download the dataset if its local cache is absent.
This performs local checks only; it never submits to JetBrains Academy.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', type=int, nargs='+', default=list(range(1, 10)), choices=range(1, 10))
    parser.add_argument('--output', type=Path, default=Path('verification/training-network/latest-checks.json'))
    parser.add_argument('--worker', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--scratch', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        root = args.scratch
        task = next((root / 'Training a Network').glob(f'{args.worker}.*'))
        os.chdir(task)
        sys.path.insert(0, str(root))
        from utils import checker
        try:
            result = checker.check_code_task()
            failures = [entry for entry in result if not entry['ok']]
            summary = {'task': task.name, 'checks': len(result),
                       'passed': len(result) - len(failures), 'failures': failures,
                       'ok': bool(result) and not failures}
        except Exception:
            summary = {'task': task.name, 'ok': False, 'error': traceback.format_exc()}
        args.output.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        return 0 if summary['ok'] else 1

    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    summaries = []
    with tempfile.TemporaryDirectory(prefix='training-network-check-') as directory:
        scratch = Path(directory)
        for name in ['Training a Network', 'utils']:
            shutil.copytree(root / name, scratch / name, ignore=shutil.ignore_patterns('__pycache__'))
        env = os.environ.copy()
        env['PYTHONPATH'] = str(scratch) + os.pathsep + env.get('PYTHONPATH', '')
        env['PYTHONIOENCODING'] = 'utf-8'
        env['MPLBACKEND'] = 'Agg'
        for number in args.tasks:
            print(f'Checking task {number}...', flush=True)
            report = scratch / f'result-{number}.json'
            log = output.parent / f'task-{number}.log'
            with log.open('w', encoding='utf-8') as stream:
                process = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), '--worker', str(number),
                     '--scratch', str(scratch), '--output', str(report)],
                    env=env, stdout=stream, stderr=subprocess.STDOUT)
            if report.exists():
                summary = json.loads(report.read_text(encoding='utf-8'))
            else:
                summary = {'task_number': number, 'ok': False, 'error': f'Worker exited {process.returncode}; see {log.name}'}
            task = next((root / 'Training a Network').glob(f'{number}.*'))
            answer = task / ('task.ipynb' if (task / 'task.ipynb').exists() else 'state.npz')
            summary['answer_sha256'] = hashlib.sha256(answer.read_bytes()).hexdigest()
            summaries.append(summary)
            print(f"  {'PASS' if summary['ok'] else 'FAIL'}: {summary.get('passed', 0)}/{summary.get('checks', 0)}", flush=True)
    report = {'checked_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'scope': 'Local course checks; no Academy submission', 'tasks': summaries}
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Results: {output}')
    return 0 if all(s['ok'] for s in summaries) else 1


if __name__ == '__main__':
    sys.exit(main())
