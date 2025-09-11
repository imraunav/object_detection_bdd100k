from typing import Mapping

import numpy as np
from torch import Tensor


def nested_to_cpu(objects):
    """Move nested tensors in objects to CPU if they are on GPU"""
    if isinstance(objects, Tensor):
        return objects.cpu()
    elif isinstance(objects, Mapping):
        return type(objects)({k: nested_to_cpu(v) for k, v in objects.items()})  # type: ignore
    elif isinstance(objects, (list, tuple)):
        return type(objects)([nested_to_cpu(v) for v in objects])
    elif isinstance(objects, (np.ndarray, str, int, float, bool)):
        return objects
    raise ValueError(f"Unsupported type {type(objects)}")


def tensor_to_serializable(objects):
    """Recursively convert tensors in nested structures to serializable types."""
    if isinstance(objects, Tensor):
        return objects.cpu().tolist()  # convert tensor → list
    elif isinstance(objects, Mapping):
        return {
            tensor_to_serializable(k): tensor_to_serializable(v)
            for k, v in objects.items()
        }
    elif isinstance(objects, (list, tuple)):
        return type(objects)([tensor_to_serializable(v) for v in objects])
    elif isinstance(objects, (np.ndarray, str, int, float, bool)):
        return objects
    raise ValueError(f"Unsupported type {type(objects)}")
