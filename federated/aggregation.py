from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn


def module_to_flat(module: nn.Module) -> np.ndarray:
    return torch.cat([p.detach().cpu().reshape(-1) for p in module.parameters()]).numpy().astype(np.float32)


def flat_to_module(module: nn.Module, flat: np.ndarray):
    offset = 0
    with torch.no_grad():
        for p in module.parameters():
            n = p.numel()
            chunk = torch.from_numpy(np.asarray(flat[offset : offset + n], dtype=np.float32)).view_as(p)
            p.copy_(chunk)
            offset += n
    assert offset == len(flat), f"Parameter size mismatch: {offset} vs {len(flat)}"


def state_dict_numel(sd: dict) -> int:
    return sum(int(v.numel()) for v in sd.values())


def weighted_fedavg(sd_list: list[dict], counts: list[float]) -> OrderedDict:
    assert len(sd_list) == len(counts) and len(sd_list) > 0
    w = np.asarray(counts, dtype=np.float64)
    w = np.maximum(w, 1e-12)
    w = w / np.sum(w)
    out = OrderedDict()
    keys = sd_list[0].keys()
    for k in keys:
        ref = sd_list[0][k]
        if not torch.is_floating_point(ref):
            out[k] = ref.clone()
            continue
        acc = torch.zeros_like(ref, dtype=torch.float64)
        for wi, sd in zip(w, sd_list):
            acc += float(wi) * sd[k].detach().cpu().to(torch.float64)
        out[k] = acc.to(ref.dtype)
    return out
