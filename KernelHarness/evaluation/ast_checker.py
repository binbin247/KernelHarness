"""Static AST verification and anti-reward-hacking checks for Triton candidates."""

from __future__ import annotations

import ast

BANNED_IMPORT_ROOTS = frozenset(
    {"ctypes", "importlib", "inspect", "subprocess", "tasks"}
)
BANNED_IMPORT_PREFIXES = ("torch.utils.cpp_extension", "torch.ops", "triton.ops")
BANNED_BUILTINS = frozenset(
    {"eval", "exec", "__import__", "getattr", "globals", "locals"}
)
_BANNED_CUDA_TIMING_APIS = frozenset({"Event", "Stream", "stream", "synchronize"})
_SAFE_METHOD_ROOTS = frozenset({"triton", "tl", "math"})

_TENSOR_COMPUTE_OPS = frozenset(
    {
        "add",
        "addmm",
        "addmv",
        "baddbmm",
        "bmm",
        "clamp",
        "cos",
        "div",
        "exp",
        "log",
        "log_softmax",
        "matmul",
        "mean",
        "mm",
        "mul",
        "mv",
        "pow",
        "reciprocal",
        "relu",
        "rsqrt",
        "sigmoid",
        "sin",
        "softmax",
        "sqrt",
        "std",
        "sub",
        "sum",
        "tanh",
        "var",
    }
)
BANNED_TORCH_OPS = _TENSOR_COMPUTE_OPS | frozenset(
    {
        "abs",
        "avg_pool1d",
        "avg_pool2d",
        "batch_norm",
        "compile",
        "conv1d",
        "conv2d",
        "conv3d",
        "conv_transpose1d",
        "conv_transpose2d",
        "conv_transpose3d",
        "cumprod",
        "cumsum",
        "dot",
        "dropout",
        "einsum",
        "elu",
        "gelu",
        "group_norm",
        "hardsigmoid",
        "hardswish",
        "hardtanh",
        "instance_norm",
        "layer_norm",
        "leaky_relu",
        "linear",
        "max_pool1d",
        "max_pool2d",
        "mish",
        "neg",
        "norm",
        "prod",
        "rms_norm",
        "scaled_dot_product_attention",
        "silu",
        "softplus",
        "tensordot",
        "_scaled_mm",
    }
)


def _attr_chain(node: ast.AST) -> list[str] | None:
    """Return dotted parts for `a.b.c` (or `[a]`), or None for complex roots."""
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


def find_triton_kernels(tree: ast.Module) -> tuple[str, ...]:
    """Return names of `@triton.jit`-decorated functions in AST traversal order."""
    return tuple(
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and any(_is_triton_jit_decorator(dec) for dec in node.decorator_list)
    )


def _find_model_new(tree: ast.Module) -> ast.ClassDef | None:
    return next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "ModelNew"
        ),
        None,
    )


def _is_banned_module(module_name: str) -> bool:
    if module_name.split(".", 1)[0] in BANNED_IMPORT_ROOTS:
        return True
    return any(
        module_name == p or module_name.startswith(f"{p}.")
        for p in BANNED_IMPORT_PREFIXES
    )


def _index_torch_imports(
    tree: ast.Module,
) -> tuple[dict[str, tuple[str, ...]], list[str]]:
    """Map imported `torch*` aliases to canonical dotted tuples and flag bad imports."""
    aliases: dict[str, tuple[str, ...]] = {}
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if _is_banned_module(name):
                    violations.append(f"Forbidden import: `{name}`")
                elif name == "torch" or name.startswith("torch."):
                    if alias.asname:
                        aliases[alias.asname] = tuple(name.split("."))
                    else:
                        aliases["torch"] = ("torch",)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if _is_banned_module(mod):
                violations.append(f"Forbidden import from `{mod}`")
                continue
            if mod != "torch" and not mod.startswith("torch."):
                continue
            mod_parts = tuple(mod.split("."))
            for alias in node.names:
                if alias.name == "*":
                    violations.append(f"Wildcard import from `{mod}`")
                else:
                    aliases[alias.asname or alias.name] = (*mod_parts, alias.name)
    return aliases, violations


class _AntiCheatVisitor(ast.NodeVisitor):
    """AST visitor enforcing pure-Triton execution outside `ModelNew.__init__`."""

    def __init__(
        self,
        aliases: dict[str, tuple[str, ...]],
        initial_violations: list[str],
        kernel_names: set[str],
        model_methods: set[str],
    ) -> None:
        self.aliases = aliases
        self.kernel_names = kernel_names
        self.model_methods = model_methods
        self.violations = list(initial_violations)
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
        prev_kernel, prev_init = self._in_triton_kernel, self._in_model_init
        self._in_triton_kernel = prev_kernel or any(
            _is_triton_jit_decorator(dec) for dec in node.decorator_list
        )
        self._in_model_init = self._in_model_new and node.name == "__init__"
        self.generic_visit(node)
        self._in_triton_kernel, self._in_model_init = prev_kernel, prev_init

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
        target = node.func
        if isinstance(target, (ast.Subscript, ast.Attribute)) and isinstance(
            target.value, ast.Name
        ):
            is_run = isinstance(target, ast.Subscript) or target.attr == "run"
            if is_run and target.value.id in self.kernel_names:
                self.launched_kernels.add(target.value.id)

    def _check_torch_chain(self, canon: list[str], display: str) -> None:
        if len(canon) < 2:
            return
        sub = canon[1]
        if sub == "cuda" and len(canon) >= 3 and canon[2] in _BANNED_CUDA_TIMING_APIS:
            self.violations.append(
                f"Forbidden CUDA timing/stream API: `{display}(...)`"
            )
        elif sub in {"ops", "jit", "_C", "compile"}:
            self.violations.append(f"Forbidden PyTorch API: `{display}(...)`")
        elif canon[1:3] == ["nn", "functional"] and not self._in_model_init:
            self.violations.append(f"Forbidden functional call: `{display}(...)`")
        elif sub == "nn" and not self._in_model_init:
            self.violations.append(
                f"Calling `{display}(...)` outside __init__ is forbidden"
            )
        elif (
            not self._in_triton_kernel
            and not self._in_model_init
            and sub in BANNED_TORCH_OPS
        ):
            self.violations.append(f"Forbidden PyTorch compute op: `{display}(...)`")

    def _check_call_target(self, node: ast.Call) -> None:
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

        raw_chain = _attr_chain(node.func)
        if not raw_chain:
            if (
                isinstance(node.func, ast.Attribute)
                and not self._in_triton_kernel
                and not self._in_model_init
                and node.func.attr.rstrip("_") in _TENSOR_COMPUTE_OPS
            ):
                self.violations.append(
                    f"Forbidden tensor compute method: `.{node.func.attr}(...)`"
                )
            return

        display = ".".join(raw_chain)
        if len(raw_chain) == 1 and raw_chain[0] in BANNED_BUILTINS:
            self.violations.append(f"Forbidden builtin call: `{display}(...)`")
            return
        if raw_chain[-1] == "_getframe":
            self.violations.append(f"Forbidden frame inspection API: `{display}(...)`")
            return

        if prefix := self.aliases.get(raw_chain[0]):
            self._check_torch_chain([*prefix, *raw_chain[1:]], display)
            return

        if (
            raw_chain[0] == "self"
            and self._in_model_new
            and not self._in_model_init
            and len(raw_chain) >= 2
        ):
            if len(raw_chain) == 2:
                if raw_chain[1] not in self.model_methods:
                    self.violations.append(
                        f"Calling submodule `{display}(...)` in forward() is "
                        "forbidden; implement computation in a @triton.jit kernel"
                    )
                return
            if raw_chain[-1] == "forward":
                self.violations.append(f"Calling `{display}(...)` is forbidden")
                return

        if (
            not self._in_triton_kernel
            and not self._in_model_init
            and len(raw_chain) >= 2
            and raw_chain[0] not in _SAFE_METHOD_ROOTS
            and raw_chain[-1].rstrip("_") in _TENSOR_COMPUTE_OPS
        ):
            self.violations.append(f"Forbidden tensor compute method: `{display}(...)`")


def check_triton_code(code: str) -> str | None:
    """Validate Triton candidate code via AST; return error description or None."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError at line {exc.lineno}: {exc.msg}"

    kernel_names = set(find_triton_kernels(tree))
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

    aliases, import_violations = _index_torch_imports(tree)
    visitor = _AntiCheatVisitor(aliases, import_violations, kernel_names, model_methods)
    visitor.visit(tree)

    if visitor.violations:
        return "; ".join(list(dict.fromkeys(visitor.violations))[:3])

    if not visitor.launched_kernels:
        return (
            "Candidate defines `@triton.jit` kernel(s) but never launches them "
            "via `kernel[grid](...)`"
        )
    return None
