"""Non-invasive vLLM plugin generator (vllm.general_plugins + OOT / FX passes)."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from KernelHarness.evaluation.ast_checker import find_triton_kernels
from KernelHarness.evaluation.evaluator import (
    build_worker_pythonpath,
    resolve_python_exe,
    run_isolated,
)
from KernelHarness.llm import LlmClient
from KernelHarness.prompts import CodeExtractionError, extract_python_code
from KernelHarness.vllm_loop.extractor import read_vllm_source_snippet
from KernelHarness.vllm_loop.selector import InjectionStrategy, OptimizationCandidate

PLUGIN_DIST_NAME = "kernelharness_vllm_opt"
PLUGIN_ENTRY_NAME = "kernelharness_vllm_opt"

_PLUGIN_INIT_SOURCE = r'''
"""Auto-generated non-invasive KernelHarness vLLM optimization plugin."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path

_REGISTERED = False
_PKG_DIR = Path(__file__).resolve().parent
_STATUS: dict[str, object] = {
    "plugin": "kernelharness_vllm_opt",
    "loaded_ops": [],
    "oot_ops": [],
    "fx_passes": [],
    "fx_match_counts": {},
    "errors": [],
}


def persist_status() -> None:
    """Write live plugin registration and FX match counts to KH_PLUGIN_STATUS_FILE."""
    status_file = os.environ.get("KH_PLUGIN_STATUS_FILE")
    if not status_file:
        return
    p = Path(status_file)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_STATUS, indent=2) + "\n", encoding="utf-8")


def record_fx_match(pass_id: str, delta: int) -> None:
    counts = _STATUS.setdefault("fx_match_counts", {})
    if isinstance(counts, dict):
        counts[pass_id] = int(counts.get(pass_id, 0)) + int(delta)
    persist_status()


def register() -> None:
    """Idempotent vllm.general_plugins entry point."""
    global _REGISTERED
    if _REGISTERED:
        persist_status()
        return
    _REGISTERED = True

    manifest_path = _PKG_DIR / "manifest.json"
    if not manifest_path.is_file():
        persist_status()
        return

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest.get("ops", []):
        cid = str(entry.get("candidate_id", ""))
        if not cid:
            continue
        try:
            mod = importlib.import_module(f"kh_vllm_plugin.ops.{cid}")
            mod.register_op(_STATUS, record_fx_match)
            loaded = _STATUS.setdefault("loaded_ops", [])
            if isinstance(loaded, list) and cid not in loaded:
                loaded.append(cid)
        except Exception as exc:
            errs = _STATUS.setdefault("errors", [])
            if isinstance(errs, list):
                errs.append(f"{cid}: {exc!r}")
            raise
    persist_status()
'''


@dataclass(frozen=True, slots=True)
class PluginOpRecord:
    """Manifest metadata for one active optimized op inside the generated plugin."""

    candidate_id: str
    kind: str
    injection_strategy: InjectionStrategy
    target_class: str
    code_sha256: str
    op_speedup_vs_vllm: float | None = None
    e2e_speedup_pct: float | None = None


class PluginWorkspace:
    """Manage an incremental, rollback-safe non-invasive vLLM plugin directory."""

    def __init__(self, plugin_dir: str | Path) -> None:
        self.plugin_dir = Path(plugin_dir).resolve()
        self.pkg_dir = self.plugin_dir / "kh_vllm_plugin"
        self.ops_dir = self.pkg_dir / "ops"
        self.manifest_path = self.pkg_dir / "manifest.json"

    def ensure_scaffold(self) -> Path:
        """Create dist-info entry points and package skeleton if missing."""
        self.ops_dir.mkdir(parents=True, exist_ok=True)
        dist_info = self.plugin_dir / f"{PLUGIN_DIST_NAME}-0.1.dist-info"
        dist_info.mkdir(exist_ok=True)
        (dist_info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {PLUGIN_DIST_NAME}\nVersion: 0.1\n",
            encoding="utf-8",
        )
        (dist_info / "entry_points.txt").write_text(
            f"[vllm.general_plugins]\n{PLUGIN_ENTRY_NAME} = kh_vllm_plugin:register\n",
            encoding="utf-8",
        )
        (self.pkg_dir / "__init__.py").write_text(_PLUGIN_INIT_SOURCE, encoding="utf-8")
        (self.ops_dir / "__init__.py").write_text("", encoding="utf-8")
        if not self.manifest_path.is_file():
            self._write_manifest([])
        return self.plugin_dir

    def list_ops(self) -> list[PluginOpRecord]:
        if not self.manifest_path.is_file():
            return []
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        out: list[PluginOpRecord] = []
        for item in raw.get("ops", []):
            out.append(
                PluginOpRecord(
                    candidate_id=str(item["candidate_id"]),
                    kind=str(item.get("kind", "single_op")),
                    injection_strategy=str(  # type: ignore[arg-type]
                        item.get("injection_strategy", "custom_op_oot")
                    ),
                    target_class=str(item.get("target_class", "")),
                    code_sha256=str(item.get("code_sha256", "")),
                    op_speedup_vs_vllm=item.get("op_speedup_vs_vllm"),
                    e2e_speedup_pct=item.get("e2e_speedup_pct"),
                )
            )
        return out

    def active_fx_pass_ids(self) -> tuple[str, ...]:
        return tuple(
            op.candidate_id
            for op in self.list_ops()
            if op.injection_strategy == "fx_fusion_pass"
        )

    def _write_manifest(self, ops: list[PluginOpRecord]) -> None:
        payload = {
            "plugin": PLUGIN_ENTRY_NAME,
            "ops": [asdict(op) for op in ops],
        }
        self.manifest_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def stage_op(self, record: PluginOpRecord, module_code: str) -> Path:
        """Write an op module and activate it in manifest.json."""
        self.ensure_scaffold()
        mod_path = self.ops_dir / f"{record.candidate_id}.py"
        mod_path.write_text(module_code.rstrip() + "\n", encoding="utf-8")
        ops = [o for o in self.list_ops() if o.candidate_id != record.candidate_id]
        ops.append(record)
        self._write_manifest(ops)
        return mod_path

    def rollback_op(self, candidate_id: str) -> None:
        """Remove an op module from manifest.json and delete its source file."""
        ops = [o for o in self.list_ops() if o.candidate_id != candidate_id]
        if self.manifest_path.is_file():
            self._write_manifest(ops)
        mod_path = self.ops_dir / f"{candidate_id}.py"
        mod_path.unlink(missing_ok=True)

    def dry_run_register(
        self, vllm_python: Path, *, timeout_s: float = 90.0
    ) -> tuple[bool, str]:
        """Import and execute `kh_vllm_plugin.register()` inside target vLLM venv."""
        with tempfile.TemporaryDirectory(prefix="kh_plug_dry_") as tmp:
            status_path = Path(tmp) / "status.json"
            env = os.environ.copy()
            base_pp = build_worker_pythonpath(vllm_python)
            env["PYTHONPATH"] = os.pathsep.join(
                [str(self.plugin_dir), *(p for p in base_pp.split(os.pathsep) if p)]
            )
            env["KH_PLUGIN_STATUS_FILE"] = str(status_path)
            env["VLLM_NO_USAGE_STATS"] = "1"
            cmd = [
                resolve_python_exe(vllm_python),
                "-c",
                "import kh_vllm_plugin; kh_vllm_plugin.register()",
            ]
            rc, stdout, stderr = run_isolated(cmd, env=env, timeout_s=timeout_s)
            if rc is None:
                return (False, f"Plugin dry-run timed out after {timeout_s:.0f}s")
            if rc != 0:
                tail = (stderr or stdout).strip()[-1500:]
                return (False, f"Plugin dry-run failed (rc={rc}): {tail}")
            if not status_path.is_file():
                return (False, "Plugin register() did not write KH_PLUGIN_STATUS_FILE")
            data = json.loads(status_path.read_text(encoding="utf-8"))
            if data.get("errors"):
                return (False, f"Plugin register errors: {data['errors']}")
            return (True, "")


def _verify_patch_contains_triton_kernels(
    patch_code: str, best_kernel_code: str
) -> str | None:
    try:
        patch_tree = ast.parse(patch_code)
    except SyntaxError as exc:
        return f"SyntaxError at line {exc.lineno}: {exc.msg}"

    expected = set(find_triton_kernels(ast.parse(best_kernel_code)))
    present = set(find_triton_kernels(patch_tree))
    if expected and not (expected & present):
        return (
            f"Plugin module must include Triton kernel(s) from best_kernel.py: "
            f"expected {sorted(expected)}, found {sorted(present)}"
        )
    has_reg = any(
        isinstance(n, ast.FunctionDef) and n.name == "register_op"
        for n in patch_tree.body
    )
    if not has_reg:
        return (
            "Plugin module must define top-level "
            "`def register_op(status, record_fx_match)`"
        )
    return None


def _build_patch_prompt(
    candidate: OptimizationCandidate,
    *,
    best_kernel_code: str,
    task_source: str,
    vllm_source: str,
    code_sha256: str,
    prev_code: str = "",
    prev_error: str = "",
) -> str:
    repair_block = ""
    if prev_code and prev_error:
        repair_block = (
            "\n### Previous Plugin Module Failed Validation\n"
            f"```python\n{prev_code}\n```\n"
            f"Error:\n```\n{prev_error[-2500:]}\n```\n"
            "Fix the plugin module so `kh_vllm_plugin.register()` succeeds cleanly "
            "inside vLLM 0.34.0.\n"
        )

    strategy_guide = {
        "custom_op_oot": (
            "Use `@TargetCls.register_oot` (guarding with `if TargetCls.__name__ not "
            "in op_registry_oot:`) to subclass the target `CustomOp`, preserving exact "
            "`__init__` and weights, overriding both `forward_cuda` and "
            "`forward_native` (or setting `_enforce_enable=True`) "
            "to dispatch supported "
            "calls to `torch.ops.vllm.kh_<id>` and delegating unsupported edge cases "
            "to `super().forward_cuda(...)`. Append class name to `status['oot_ops']`."
        ),
        "pluggable_layer_oot": (
            "Use `@TargetCls.register_oot` (guarding with `if TargetCls.__name__ not "
            "in op_registry_oot:`) to subclass the `PluggableLayer`, delegating hot "
            "math to `torch.ops.vllm.kh_<id>`. Append class name to "
            "`status['oot_ops']`."
        ),
        "fx_fusion_pass": (
            "Subclass `vllm.compilation.passes.inductor_pass.InductorPass` with "
            f"`uuid()` returning `'kh_{candidate.candidate_id}_{code_sha256[:12]}'`. "
            "Deterministically match the adjacent FX nodes in `graph.nodes`, replace "
            "them with `torch.ops.vllm.kh_<id>`, call "
            f"`record_fx_match('{candidate.candidate_id}', matched)`, and append the "
            "pass by idempotently wrapping `PostGradPassManager.configure`. "
            "Append candidate_id to `status['fx_passes']`."
        ),
        "module_method_hook": (
            "Idempotently wrap the target module class's forward/helper method "
            "(guarding with an attribute flag on the class) to dispatch the hot path "
            "to `torch.ops.vllm.kh_<id>` and fall back cleanly to the original method "
            "for unsupported cases. Append class name to `status['oot_ops']`."
        ),
    }[candidate.injection_strategy]

    return (
        "Generate a self-contained vLLM plugin op module "
        f"`kh_vllm_plugin/ops/{candidate.candidate_id}.py` for vLLM 0.34.0.\n\n"
        f"### Candidate\n```json\n{json.dumps(candidate.to_dict(), indent=2)}\n```\n\n"
        f"### Verified Optimized Triton Kernel (`best_kernel.py`)\n"
        f"```python\n{best_kernel_code}\n```\n\n"
        f"### Extracted Reference Task\n```python\n{task_source}\n```\n\n"
        f"### Target vLLM Source Snippet\n```python\n{vllm_source}\n```\n"
        f"{repair_block}\n"
        "### Requirements\n"
        "1. Include the EXACT `@triton.jit` kernel(s) from `best_kernel.py`.\n"
        "2. Register a custom op via `vllm.utils.torch_utils.direct_register_custom_op`"
        f" named `kh_{candidate.candidate_id}` with an exact `fake_impl` (so Dynamo "
        "and Piecewise/Full CUDA Graph treat it cleanly as an opaque op). Guard "
        "against duplicate registration (`if not hasattr(torch.ops.vllm, ...)`).\n"
        "3. Export `def register_op(status, record_fx_match) -> None`.\n"
        f"4. Injection strategy (`{candidate.injection_strategy}`): {strategy_guide}\n"
        "5. Output ONLY one complete Python code block (```python ... ```).\n"
    )


def build_and_stage_op_patch(
    workspace: PluginWorkspace,
    *,
    candidate: OptimizationCandidate,
    best_kernel_code: str,
    task_path: Path,
    llm: LlmClient,
    vllm_python: Path,
    op_speedup_vs_vllm: float | None = None,
    max_repairs: int = 2,
) -> tuple[bool, PluginOpRecord | None, str]:
    """Generate, AST-check, stage, and dry-run an op patch inside PluginWorkspace."""
    task_source = task_path.read_text(encoding="utf-8")
    vllm_source = read_vllm_source_snippet(
        candidate.vllm_source_file,
        candidate.vllm_source_symbol,
        hints=(*candidate.kernel_names, *candidate.fusion_chain),
    )
    sha = hashlib.sha256(best_kernel_code.encode("utf-8")).hexdigest()
    record = PluginOpRecord(
        candidate_id=candidate.candidate_id,
        kind=candidate.kind,
        injection_strategy=candidate.injection_strategy,
        target_class=candidate.target_class,
        code_sha256=sha,
        op_speedup_vs_vllm=op_speedup_vs_vllm,
    )

    prev_code = ""
    prev_error = ""
    for _attempt in range(max_repairs + 1):
        prompt = _build_patch_prompt(
            candidate,
            best_kernel_code=best_kernel_code,
            task_source=task_source,
            vllm_source=vllm_source,
            code_sha256=sha,
            prev_code=prev_code,
            prev_error=prev_error,
        )
        try:
            resp = llm.complete(
                prompt,
                system_prompt=(
                    "You write clean, CUDA-Graph-safe vLLM 0.34 general_plugins "
                    "integrating verified Triton kernels."
                ),
            )
            code = extract_python_code(resp.text)
        except (CodeExtractionError, Exception) as exc:
            prev_error = str(exc)
            continue

        if ast_err := _verify_patch_contains_triton_kernels(code, best_kernel_code):
            prev_code, prev_error = code, ast_err
            continue

        workspace.stage_op(record, code)
        ok, dry_err = workspace.dry_run_register(vllm_python)
        if ok:
            return (True, record, "")
        workspace.rollback_op(candidate.candidate_id)
        prev_code, prev_error = code, dry_err

    return (False, None, prev_error or "Failed to build valid vLLM plugin op")
