"""SureTick: calibrated order book forecasting under regime shifts."""

__version__ = "0.5.11"


def __getattr__(name: str):
    """``from suretick import TrustLayer`` without importing scikit-learn at start-up."""
    if name in ("TrustLayer", "TrustConfig", "Decision"):
        from . import trust

        return getattr(trust, name)
    raise AttributeError(f"module 'suretick' has no attribute {name!r}")
