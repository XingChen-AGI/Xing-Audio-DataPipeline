"""tests/stage00_list 的路径配置。

与 scripts/run_pipeline.sh 中的
``export PYTHONPATH="${PROJECT_ROOT}:..."`` 保持一致,
确保 ``pipelines`` 作为顶层包可被导入。
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
