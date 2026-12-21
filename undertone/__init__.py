"""Undertone: seasonal color analysis from face photos."""
from .config import SEASONS, PALETTES


def predict_season(*args, **kwargs):
    """Lazy import so the measurement tools work without PyTorch installed."""
    from .predict import predict_season as _p
    return _p(*args, **kwargs)
