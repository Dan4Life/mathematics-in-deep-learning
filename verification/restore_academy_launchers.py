"""Restore cleared Training a Network test launchers without changing the grader.

Run from the course environment if Academy reports 'No tests have run':
    python verification/restore_academy_launchers.py
Then allow IntelliJ to refresh its files and use Academy's Check button again.
Only empty launchers are restored; unexpected nonempty contents are preserved.
"""
from pathlib import Path

LAUNCHER = '''import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import utils

# Registering the test case
class TestCase(unittest.TestCase):
    pass

# Checking the task
status = utils.checker.check_code_task()

# Registering tests from the test case
utils.checker.build_tests_from_status(TestCase, status)
'''

def main():
    root = Path(__file__).resolve().parents[1]
    lesson = root / 'Training a Network'
    paths = [next(lesson.glob(f'{number}.*')) / 'tests/test_task.py'
             for number in range(1, 10)]
    expected = LAUNCHER.encode('utf-8')
    # Validate every destination before writing any of them.
    for path in paths:
        path.resolve().relative_to(root.resolve())
        current = path.read_bytes().replace(b'\r\n', b'\n')
        if current not in (b'', expected):
            raise RuntimeError(f'Preserving unexpected nonempty launcher: {path}')
    restored = 0
    for path in paths:
        if not path.read_bytes():
            path.write_bytes(expected)
            restored += 1
    print(f'Restored {restored} official test launchers; grader logic unchanged.')

if __name__ == '__main__':
    main()
