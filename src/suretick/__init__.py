"""SureTick: calibrated order book forecasting under regime shifts."""

import warnings

__version__ = "0.5.14"

# Two known-harmless messages from the libraries we use would otherwise fill a visitor's terminal:
# numpy 2.0 on macOS (Apple's Accelerate) reports "overflow/invalid value encountered in matmul" for
# products whose results are fine (the same analysis gives identical numbers on Python 3.9 and 3.12), and
# scikit-learn 1.10 announces that the name of one setting will change in 1.14.
warnings.filterwarnings("ignore", message=r".*encountered in matmul", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=r"'C' was deprecated", category=FutureWarning)


def __getattr__(name: str):
    """``from suretick import TrustLayer`` without importing scikit-learn at start-up."""
    if name in ("TrustLayer", "TrustConfig", "Decision"):
        from . import trust

        return getattr(trust, name)
    raise AttributeError(f"module 'suretick' has no attribute {name!r}")
