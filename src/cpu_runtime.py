"""Explicit CPU-only numerical environment for this experiment."""
import os
import platform


def available_threads():
    if hasattr(os, "process_cpu_count"):
        return os.process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def configure_cpu(threads):
    if threads < 1:
        raise ValueError("--threads must be at least one")
    # Set before NumPy/torch imports. These changes affect only the current
    # process and subprocesses it starts.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "LIQUID_SURVIVAL_CPU_THREADS"):
        os.environ[var] = str(threads)
    os.environ.pop("LIQUID_SURVIVAL_INTEROP_THREADS", None)
    import numpy as np
    import scipy
    import torch

    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    return {
        "device": "cpu",
        "precision": "float32",
        "amp": False,
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "python": platform.python_version(),
        "architecture": platform.machine(),
        "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.machine()),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "mkldnn_enabled": bool(torch.backends.mkldnn.enabled),
    }


