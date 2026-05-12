import json
import numpy as np
from pathlib import Path


class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray):  return obj.tolist()
        if isinstance(obj, Path):        return str(obj)
        return super().default(obj)


def export_metadata(candidate: dict, out_path) -> Path:
    """Write transition metadata to JSON, skipping any numpy array fields."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serialisable = {k: v for k, v in candidate.items() if not isinstance(v, np.ndarray)}
    with open(out_path, "w") as f:
        json.dump(serialisable, f, indent=2, cls=_NumpyEncoder)
    return out_path
