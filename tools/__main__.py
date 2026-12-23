"""Allow running the dashboard as `python -m tools.dashboard` or `python -m tools`."""

import sys
from pathlib import Path

# Ensure project root is on sys.path
_root = str(Path(__file__).resolve().parent.parent)
if _root not in sys.path:
    sys.path.insert(0, _root)

from tools.dashboard import main, _streamlit_main

try:
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    ctx = get_script_run_ctx()
    if ctx is not None:
        _streamlit_main()
    else:
        main()
except (ImportError, ModuleNotFoundError):
    main()
