"""Lazy framework adapters for Graphdeco 3DGS, Official 2DGS, and gsplat.

Adapters are imported lazily on attribute access so importing `splatadam`
or `splatadam.adapters` never requires any upstream framework to be installed.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "attach_3dgs": (".graphdeco_3dgs", "attach_3dgs"),
    "Graphdeco3DGSHandle": (".graphdeco_3dgs", "Graphdeco3DGSHandle"),
    "attach_2dgs": (".official_2dgs", "attach_2dgs"),
    "Official2DGSHandle": (".official_2dgs", "Official2DGSHandle"),
    "attach_gsplat": (".gsplat_adapter", "attach_gsplat"),
    "GsplatOptimizerGroup": (".gsplat_adapter", "GsplatOptimizerGroup"),
    "GsplatAdapterHandle": (".gsplat_adapter", "GsplatAdapterHandle"),
    "ResumableCameraSampler": (".gsplat_adapter", "ResumableCameraSampler"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
