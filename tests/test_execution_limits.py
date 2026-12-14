import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from modelwitness.execution_limits import apply_memory_limit


def test_memory_quota_rejects_invalid_budgets_without_changing_this_process():
    for size in (True, 0, -1, 1024, 3.5):
        with pytest.raises(ValueError):
            apply_memory_limit(size)


def test_real_child_process_memory_allocation_is_limited():
    # A fresh interpreter avoids changing pytest's resource limits. Import only
    # the quota module to keep its baseline small and the refusal deterministic.
    path = Path(__file__).parents[1] / 'modelwitness' / 'execution_limits.py'
    script = '''import importlib.util,json,sys
spec=importlib.util.spec_from_file_location('limits',sys.argv[1])
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
limit=module.apply_memory_limit(256*1024**2)
try:
    data=bytearray(512*1024**2)
except MemoryError:
    print(json.dumps({'allocation':'refused',**limit}));sys.exit(0)
raise RuntimeError('Allocation unexpectedly succeeded')
'''
    process = subprocess.run([sys.executable, '-S', '-c', script, str(path)],
                             check=False, capture_output=True, text=True, timeout=30,
                             env={**os.environ, 'PYTHONDONTWRITEBYTECODE':'1'})
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert result['allocation'] == 'refused'
    assert result['maximum_bytes'] <= 256 * 1024**2
