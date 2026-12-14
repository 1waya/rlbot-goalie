"""Tim Thomas's brain without torch: reads a rlgym-ppo PPO_POLICY.pt and runs it with numpy.

The policy is rlgym-ppo's DiscreteFF: Linear(72, 256) - ReLU - Linear(256, 256) - ReLU - Linear(256, 90) - Softmax.
A .pt file is a zip with a pickled state_dict and the raw float32 tensors; this reads it directly, so the RLBot
venv only needs numpy (no 2 GB torch install). Any checkpoint from training works: point POLICY_FILE at it.
"""
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

_DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
           "LongStorage": np.int64, "IntStorage": np.int32, "BFloat16Storage": None}


class _Storage:
    def __init__(self, dtype):
        self.dtype = dtype


def _rebuild_tensor_v2(storage, offset, size, stride, *args):
    arr, dtype = storage
    n = int(np.prod(size)) if size else 1
    flat = np.frombuffer(arr, dtype=dtype)[offset:offset + max(n, 1) if not size else None]
    if not size:
        return flat[0].copy()
    # contiguous tensors only (true for nn.Linear weights / biases)
    return np.lib.stride_tricks.as_strided(
        np.frombuffer(arr, dtype=dtype)[offset:], shape=tuple(size),
        strides=tuple(s * np.dtype(dtype).itemsize for s in stride)).copy()


class _Unpickler(pickle.Unpickler):
    def __init__(self, f, zf, prefix):
        super().__init__(f)
        self.zf, self.prefix = zf, prefix

    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch" and name in _DTYPES:
            return _Storage(_DTYPES[name])
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        raise pickle.UnpicklingError(f"not allowed in a policy file: {module}.{name}")

    def persistent_load(self, pid):
        # ('storage', storage_type, key, location, numel)
        _, storage_type, key, _loc, _numel = pid
        data = self.zf.read(f"{self.prefix}/data/{key}")
        dtype = storage_type.dtype if isinstance(storage_type, _Storage) else np.float32
        return data, dtype


def load_state_dict(path) -> "OrderedDict[str, np.ndarray]":
    with zipfile.ZipFile(path) as zf:
        pkl = next(n for n in zf.namelist() if n.endswith("data.pkl"))
        prefix = pkl[: -len("/data.pkl")]
        with zf.open(pkl) as f:
            return _Unpickler(f, zf, prefix).load()


class NumpyPolicy:
    def __init__(self, path):
        sd = load_state_dict(path)
        idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("model.") and k.endswith(".weight")})
        self.layers = [(sd[f"model.{i}.weight"].astype(np.float32), sd[f"model.{i}.bias"].astype(np.float32))
                       for i in idx]
        self.obs_size = self.layers[0][0].shape[1]
        self.n_actions = self.layers[-1][0].shape[0]
        self.path = Path(path)

    def probs(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:
                x = np.maximum(x, 0.0)
        x = x - x.max()
        e = np.exp(x)
        return e / e.sum()

    def act(self, obs, deterministic=True, rng=None) -> int:
        p = self.probs(obs)
        if deterministic:
            return int(p.argmax())
        rng = rng or np.random.default_rng()
        return int(rng.choice(len(p), p=p))
