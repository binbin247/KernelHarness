"""Static AST verification and anti-reward-hacking checks for Triton candidates."""

from __future__ import annotations

import ast
from dataclasses import dataclass

BANNED_IMPORT_ROOTS = frozenset(
    {"ctypes", "importlib", "inspect", "subprocess", "tasks"}
)
BANNED_IMPORT_PREFIXES = ("torch.utils.cpp_extension", "torch.ops", "triton.ops")
BANNED_BUILTINS = frozenset(
    {"eval", "exec", "__import__", "getattr", "globals", "locals"}
)

BANNED_TORCH_OPS = frozenset(
    {
        "abs",
        "add",
        "addmm",
        "addmv",
        "avg_pool1d",
        "avg_pool2d",
        "baddbmm",
        "batch_norm",
        "bmm",
        "clamp",
        "compile",
        "conv1d",
        "conv2d",
        "conv3d",
        "conv_transpose1d",
        "conv_transpose2d",
        "conv_transpose3d",
        "cos",
        "cumprod",
        "cumsum",
        "div",
        "dot",
        "dropout",
        "einsum",
        "elu",
        "exp",
        "gelu",
        "group_norm",
        "hardsigmoid",
        "hardswish",
        "hardtanh",
        "instance_norm",
        "layer_norm",
        "leaky_relu",
        "linear",
        "log",
        "log_softmax",
        "matmul",
        "max_pool1d",
        "max_pool2d",
        "mean",
        "mish",
        "mm",
        "mul",
        "mv",
        "neg",
        "norm",
        "pow",
        "prod",
        "reciprocal",
        "relu",
        "rms_norm",
        "rsqrt",
        "scaled_dot_product_attention",
        "sigmoid",
        "silu",
        "sin",
        "softmax",
        "softplus",
        "sqrt",
        "std",
        "sub",
        "sum",
        "tanh",
        "tensordot",
        "var",
        "_scaled_mm",
    }
)

BANNED_TENSOR_METHODS = frozenset(
    {
        "add",
        "add_",
        "addmm",
        "addmv",
        "baddbmm",
        "bmm",
        "clamp",
        "clamp_",
        "cos",
        "div",
        "div_",
        "exp",
        "log",
        "log_softmax",
        "matmul",
        "mean",
        "mm",
        "mul",
        "mul_",
        "mv",
        "pow",
        "reciprocal",
        "relu",
        "relu_",
        "rsqrt",
        "sigmoid",
        "sigmoid_",
        "sin",
        "softmax",
        "sqrt",
        "std",
        "sub",
        "sub_",
        "sum",
        "tanh",
        "tanh_",
        "var",
    }
)


@dataclass(slots=True)
class _ImportIndex:
    torch_aliases: set[str]
    nn_aliases: set[str]
    functional_aliases: set[str]
    functional_funcs: set[str]
    banned_direct_torch_ops: set[str]
    violations: list[str]


def _attr_chain(node: ast.AST) -> list[str] | None:
    """Return dotted name parts for `a.b.c`, or None if root is not a simple Name."""
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return None


def _is_triton_jit_decorator(dec: ast.expr) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    return (isinstance(target, ast.Name) and target.id == "jit") or (
        isinstance(target, ast.Attribute) and target.attr == "jit"
    )


def _find_triton_kernels(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and any(
            _is_triton_jit_decorator(dec) for dec in node.decorator_list
        ):
            names.add(node.name)
    return names


def _find_model_new(tree: ast.Module) -> ast.ClassDef | None:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "ModelNew":
            return node
    return None


def _is_banned_module(module_name: str) -> bool:
    root = module_name.split(".", 1)[0]
    if root in BANNED_IMPORT_ROOTS:
        return True
    return any(
        module_name == prefix or module_name.startswith(f"{prefix}.")
        for prefix in BANNED_IMPORT_PREFIXES
    )


def _index_imports(tree: ast.Module) -> _ImportIndex:
    idx = _ImportIndex(set(), set(), set(), set(), set(), [])
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                bound = alias.asname or name.split(".", 1)[0]
                if _is_banned_module(name):
                    idx.violations.append(f"Forbidden import: `{name}`")
                elif name == "torch":
                    idx.torch_aliases.add(bound)
                elif name == "torch.nn":
                    if alias.asname:
                        idx.nn_aliases.add(alias.asname)
                    else:
                        idx.torch_aliases.add("torch")
                elif name == "torch.nn.functional":
                    if alias.asname:
                        idx.functional_aliases.add(alias.asname)
                    else:
                        idx.torch_aliases.add("torch")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if _is_banned_module(mod):
                idx.violations.append(f"Forbidden import from `{mod}`")
                continue
            for alias in node.names:
                bound = alias.asname or alias.name
                if mod == "torch":
                    if alias.name == "nn":
                        idx.nn_aliases.add(bound)
                    elif alias.name in BANNED_TORCH_OPS:
                        idx.banned_direct_torch_ops.add(bound)
                    elif alias.name in {"ops", "jit", "compile"}:
                        idx.violations.append(
                            f"Forbidden import: `from torch import {alias.name}`"
                        )
                elif mod == "torch.nn":
                    if alias.name == "functional":
                        idx.functional_aliases.add(bound)
                    elif alias.name == "*":
                        idx.violations.append("Wildcard import from `torch.nn`")
                elif mod == "torch.nn.functional":
                    idx.functional_funcs.add(bound)
    return idx


class _AntiCheatVisitor(ast.NodeVisitor):
    """AST visitor enforcing pure-Triton execution outside `ModelNew.__init__`."""

    def __init__(
        self,
        imports: _ImportIndex,
        kernel_names: set[str],
        model_methods: set[str],
    ) -> None:
        self.imports = imports
        self.kernel_names = kernel_names
        self.model_methods = model_methods
        self.violations: list[str] = list(imports.violations)
        self.launched_kernels: set[str] = set()
        self._in_triton_kernel = False
        self._in_model_new = False
        self._in_model_init = False

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        prev = self._in_model_new
        self._in_model_new = node.name == "ModelNew"
        self.generic_visit(node)
        self._in_model_new = prev

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        prev_kernel = self._in_triton_kernel
        prev_init = self._in_model_init
        self._in_triton_kernel = prev_kernel or any(
            _is_triton_jit_decorator(dec) for dec in node.decorator_list
        )
        self._in_model_init = self._in_model_new and node.name == "__init__"
        self.generic_visit(node)
        self._in_triton_kernel = prev_kernel
        self._in_model_init = prev_init

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if (
            isinstance(node.op, ast.MatMult)
            and not self._in_triton_kernel
            and not self._in_model_init
        ):
            self.violations.append(
                "Matrix multiply operator `@` is forbidden outside @triton.jit"
            )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        self._check_kernel_launch(node)
        self._check_call_target(node)
        self.generic_visit(node)

    def _check_kernel_launch(self, node: ast.Call) -> None:
        if self._in_triton_kernel:
            return
        if (
            isinstance(node.func, ast.Subscript)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in self.kernel_names
        ) or (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "run"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in self.kernel_names
        ):
            self.launched_kernels.add(node.func.value.id)

    def _check_call_target(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name):
            name = node.func.id
            if name in BANNED_BUILTINS:
                self.violations.append(f"Forbidden builtin call: `{name}(...)`")
            elif not self._in_triton_kernel and not self._in_model_init:
                if name in self.imports.functional_funcs:
                    self.violations.append(
                        f"Forbidden torch.nn.functional call: `{name}(...)`"
                    )
                elif name in self.imports.banned_direct_torch_ops:
                    self.violations.append(
                        f"Forbidden PyTorch compute op: `{name}(...)`"
                    )
            return

        if isinstance(node.func, ast.Subscript):
            sub_chain = _attr_chain(node.func.value)
            if (
                sub_chain
                and sub_chain[0] == "self"
                and self._in_model_new
                and not self._in_model_init
            ):
                self.violations.append(
                    f"Calling submodule container `{'.'.join(sub_chain)}[...]` "
                    "in forward() is forbidden"
                )
            return

        chain = _attr_chain(node.func)
        if not chain:
            # Handle arbitrary receiver tensor method calls like `(a + b).sigmoid()`
            if (
                isinstance(node.func, ast.Attribute)
                and not self._in_triton_kernel
                and not self._in_model_init
                and node.func.attr in BANNED_TENSOR_METHODS
            ):
                self.violations.append(
                    f"Forbidden tensor compute method: `.{node.func.attr}(...)`"
                )
            return

        root = chain[0]
        dotted = ".".join(chain)

        if root in self.imports.torch_aliases and len(chain) >= 2:
            if (
                chain[1] == "cuda"
                and len(chain) >= 3
                and chain[2]
                in {
                    "Event",
                    "Stream",
                    "stream",
                    "synchronize",
                }
            ):
                self.violations.append(
                    f"Forbidden CUDA timing/stream API: `{dotted}(...)`"
                )
                return
            if chain[1] in {"ops", "jit", "_C"} or chain[1] == "compile":
                self.violations.append(f"Forbidden PyTorch API: `{dotted}(...)`")
                return
            if chain[1:3] == ["nn", "functional"] and not self._in_model_init:
                self.violations.append(f"Forbidden functional call: `{dotted}(...)`")
                return
            if chain[1] == "nn" and not self._in_model_init:
                self.violations.append(
                    f"Calling `{dotted}(...)` outside __init__ is forbidden"
                )
                return
            if (
                not self._in_triton_kernel
                and not self._in_model_init
                and chain[1] in BANNED_TORCH_OPS
            ):
                self.violations.append(f"Forbidden PyTorch compute op: `{dotted}(...)`")
                return

        if chain == ["sys", "_getframe"]:
            self.violations.append(f"Forbidden frame inspection API: `{dotted}(...)`")
            return

        if root in self.imports.functional_aliases and not self._in_model_init:
            self.violations.append(f"Forbidden functional call: `{dotted}(...)`")
            return

        if root in self.imports.nn_aliases and not self._in_model_init:
            self.violations.append(
                f"Calling `{dotted}(...)` outside __init__ is forbidden"
            )
            return

        if (
            root == "self"
            and self._in_model_new
            and not self._in_model_init
            and len(chain) >= 2
        ):
            attr = chain[1]
            if len(chain) == 2:
                if attr not in self.model_methods:
                    self.violations.append(
                        f"Calling submodule `{dotted}(...)` in forward() is forbidden; "
                        "implement computation in a @triton.jit kernel"
                    )
            elif chain[-1] == "forward":
                self.violations.append(f"Calling `{dotted}(...)` is forbidden")
            elif chain[-1] in BANNED_TENSOR_METHODS:
                self.violations.append(
                    f"Forbidden tensor compute method: `{dotted}(...)`"
                )
            return

        if (
            not self._in_triton_kernel
            and not self._in_model_init
            and root not in self.imports.torch_aliases
            and root not in self.imports.nn_aliases
            and root not in self.imports.functional_aliases
            and root not in {"triton", "tl", "math"}
            and chain[-1] in BANNED_TENSOR_METHODS
        ):
            self.violations.append(f"Forbidden tensor compute method: `{dotted}(...)`")


def check_triton_code(code: str) -> str | None:
    """Validate Triton candidate code via AST; return error description or None."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError at line {exc.lineno}: {exc.msg}"

    kernel_names = _find_triton_kernels(tree)
    if not kernel_names:
        return "Candidate must define at least one `@triton.jit` kernel"

    model_cls = _find_model_new(tree)
    if model_cls is None:
        return "Candidate must define top-level `class ModelNew(nn.Module)`"

    model_methods = {
        node.name for node in model_cls.body if isinstance(node, ast.FunctionDef)
    }
    if "forward" not in model_methods:
        return "`class ModelNew` must define a `forward(...)` method"

    imports = _index_imports(tree)
    visitor = _AntiCheatVisitor(imports, kernel_names, model_methods)
    visitor.visit(tree)

    if visitor.violations:
        unique = list(dict.fromkeys(visitor.violations))
        return "; ".join(unique[:3])

    if not visitor.launched_kernels:
        return (
            "Candidate defines `@triton.jit` kernel(s) but never launches them "
            "via `kernel[grid](...)`"
        )
    return None
