"""macOS helper: XGBoost wheels need an OpenMP runtime (libomp), which is
normally installed with `brew install libomp`. If it is missing, we re-launch
the current script with scikit-learn's bundled copy of libomp on the dynamic
loader's fallback path. On Linux/Windows, or when libomp is present, this is a
no-op."""
from __future__ import annotations

import os
import sys


def ensure_openmp() -> None:
    if sys.platform != "darwin" or os.environ.get("KDPCE_OMP_FIXED"):
        return
    try:
        import xgboost  # noqa: F401
        return
    except Exception:  # XGBoostError when libomp.dylib cannot be loaded
        pass
    import sklearn

    omp_dir = os.path.join(os.path.dirname(sklearn.__file__), ".dylibs")
    env = dict(os.environ, KDPCE_OMP_FIXED="1")
    env["DYLD_FALLBACK_LIBRARY_PATH"] = omp_dir + ":" + env.get("DYLD_FALLBACK_LIBRARY_PATH", "")
    os.execve(sys.executable, [sys.executable, *sys.argv], env)
