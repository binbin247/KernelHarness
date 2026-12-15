"""Non-invasive vllm.general_plugins discovery inspector (FX graph + inventory)."""

from __future__ import annotations

from pathlib import Path

DISCOVERY_PLUGIN_NAME = "kh_discovery"

_PLUGIN_SOURCE = r"""
from __future__ import annotations

import json
import os
from pathlib import Path

_REGISTERED = False


def _serialize_node(node) -> dict[str, object]:
    meta = getattr(node, "meta", {}) or {}
    val = meta.get("val")
    shapes: list[object] = []
    dtypes: list[str] = []

    def _collect(item) -> None:
        if hasattr(item, "shape") and hasattr(item, "dtype"):
            shapes.append([str(d) for d in item.shape])
            dtypes.append(str(item.dtype))
        elif isinstance(item, (list, tuple)):
            for sub in item:
                _collect(sub)

    if val is not None:
        _collect(val)

    args_repr = []
    for arg in getattr(node, "args", ()):
        if hasattr(arg, "name") and hasattr(arg, "op"):
            args_repr.append(f"%{arg.name}")
        else:
            args_repr.append(repr(arg)[:80])
    return {
        "name": str(getattr(node, "name", "")),
        "op": str(getattr(node, "op", "")),
        "target": str(getattr(node, "target", "")),
        "args": args_repr[:8],
        "shapes": shapes[:4],
        "dtypes": dtypes[:4],
    }


def _install_fx_dumper() -> None:
    from vllm.compilation.passes.inductor_pass import InductorPass, get_pass_context
    from vllm.compilation.passes.pass_manager import PostGradPassManager

    if getattr(PostGradPassManager, "_kh_discovery_wrapped", False):
        return

    class _KhFxDumpPass(InductorPass):
        def uuid(self) -> str:
            return "kh_discovery_fx_dump_v1"

        def __call__(self, graph) -> None:
            out_dir = os.environ.get("KH_DISCOVERY_OUT_DIR")
            if not out_dir:
                return
            try:
                compile_range = str(get_pass_context().compile_range)
            except Exception:
                compile_range = "unknown"
            nodes = [_serialize_node(n) for n in graph.nodes]
            record = {
                "compile_range": compile_range,
                "num_nodes": len(nodes),
                "nodes": nodes,
            }
            out_path = Path(out_dir) / "fx_graphs.jsonl"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    orig_configure = PostGradPassManager.configure

    def _wrapped_configure(self, config) -> None:
        orig_configure(self, config)
        if not any(type(p).__name__ == "_KhFxDumpPass" for p in self.passes):
            self.add(_KhFxDumpPass())

    PostGradPassManager.configure = _wrapped_configure
    PostGradPassManager._kh_discovery_wrapped = True


def register() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    if os.environ.get("KH_DISCOVERY_OUT_DIR"):
        _install_fx_dumper()
"""


def write_discovery_plugin(plugin_dir: Path) -> str:
    """Create a standalone importable `vllm.general_plugins` package for discovery."""
    plugin_dir.mkdir(parents=True, exist_ok=True)
    dist_info = plugin_dir / f"{DISCOVERY_PLUGIN_NAME}-0.1.dist-info"
    dist_info.mkdir(exist_ok=True)
    (plugin_dir / f"{DISCOVERY_PLUGIN_NAME}_plugin.py").write_text(
        _PLUGIN_SOURCE, encoding="utf-8"
    )
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {DISCOVERY_PLUGIN_NAME}\nVersion: 0.1\n",
        encoding="utf-8",
    )
    (dist_info / "entry_points.txt").write_text(
        "[vllm.general_plugins]\n"
        f"{DISCOVERY_PLUGIN_NAME} = {DISCOVERY_PLUGIN_NAME}_plugin:register\n",
        encoding="utf-8",
    )
    return DISCOVERY_PLUGIN_NAME
