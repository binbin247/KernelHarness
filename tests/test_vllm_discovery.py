"""Offline unit tests for KernelHarness.vllm_loop target and discovery profiler."""

from __future__ import annotations

import ast
import sqlite3
from pathlib import Path

import pytest

from KernelHarness.vllm_loop import profiler as vllm_profiler
from KernelHarness.vllm_loop.e2e import (
    E2EResult,
    PromptOutput,
    StageTiming,
    TargetSpec,
    build_target_env,
    load_target_spec,
)
from KernelHarness.vllm_loop.profiler import (
    DISCOVERY_PLUGIN_NAME,
    DiscoveryReport,
    categorize_kernel,
    format_discovery_markdown,
    is_triton_optimizable,
    parse_nsys_sqlite,
    write_discovery_plugin,
)


def _make_sample_nsys_db(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        conn.execute(
            """
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                start INTEGER, end INTEGER, shortName INTEGER, demangledName INTEGER,
                gridX INTEGER, gridY INTEGER, gridZ INTEGER,
                blockX INTEGER, blockY INTEGER, blockZ INTEGER
            )
            """
        )
        conn.execute(
            "CREATE TABLE NVTX_EVENTS "
            "(start INTEGER, end INTEGER, text TEXT, textId INTEGER)"
        )
        strings = [
            (1, "nvjet_fp8_gemm_256x128"),
            (2, "vllm::rms_norm_kernel"),
            (3, "triton_poi_fused_fp8_quant_0"),
            (4, "flash_fwd_splitkv_kernel"),
            (5, "kh_vllm_prefill"),
            (6, "kh_vllm_decode_b1"),
        ]
        conn.executemany("INSERT INTO StringIds VALUES (?, ?)", strings)
        # Prefill window: [0, 2_000_000] ns
        conn.execute("INSERT INTO NVTX_EVENTS VALUES (0, 2000000, NULL, 5)")
        # Decode window: [3_000_000, 6_000_000] ns
        conn.execute(
            "INSERT INTO NVTX_EVENTS VALUES "
            "(3000000, 6000000, 'kh_vllm_decode_b1', NULL)"
        )

        kernels: list[tuple[int, ...]] = [
            (100_000, 900_000, 1, 1, 128, 1, 1, 256, 1, 1),  # 800 us GEMM in prefill
            (950_000, 1_350_000, 4, 4, 32, 1, 1, 128, 1, 1),  # 400 us FlashAttn
        ]
        t = 3_100_000
        for _ in range(5):
            # Repeated chain in decode: rms_norm (60 us) -> triton fp8 quant (40 us)
            kernels.append((t, t + 60_000, 2, 2, 64, 1, 1, 256, 1, 1))
            kernels.append((t + 70_000, t + 110_000, 3, 3, 64, 1, 1, 256, 1, 1))
            t += 300_000
        conn.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            kernels,
        )


def test_categorize_kernel_and_optimizable_filter() -> None:
    assert categorize_kernel("nvjet_tst_128x128_fp8") == "gemm"
    assert not is_triton_optimizable("gemm")
    assert categorize_kernel("flash_fwd_kernel") == "attention"
    assert not is_triton_optimizable("attention")
    assert categorize_kernel("ncclDevKernel_AllReduce") == "nccl"
    assert categorize_kernel("triton_poi_fused_silu_mul_0") == "triton"
    assert is_triton_optimizable("triton")
    assert categorize_kernel("vllm::rms_norm_kernel<bf16>") == "vllm_cuda"
    assert categorize_kernel("vllm::gemma_rms_norm_kernel<bf16>") == "vllm_cuda"
    assert is_triton_optimizable("vllm_cuda")
    assert categorize_kernel("at::native::vectorized_elementwise_kernel") == "torch_op"


def test_parse_nsys_sqlite_aggregates_stages_and_chains(tmp_path: Path) -> None:
    db = tmp_path / "sample.sqlite"
    _make_sample_nsys_db(db)
    rep = parse_nsys_sqlite(db)

    assert rep.total_kernel_calls == 12
    assert rep.total_gpu_ms == pytest.approx(1.7, rel=1e-3)
    assert set(rep.stage_totals_ms.keys()) == {"prefill", "decode_b1"}
    assert rep.stage_totals_ms["prefill"] == pytest.approx(1.2, rel=1e-3)
    assert rep.stage_totals_ms["decode_b1"] == pytest.approx(0.5, rel=1e-3)

    assert len(rep.chains) == 1
    ch = rep.chains[0]
    assert ch.kernels == ("vllm::rms_norm_kernel", "triton_poi_fused_fp8_quant_0")
    assert ch.occurrences == 5
    assert ch.total_ms == pytest.approx(0.5, rel=1e-3)

    disc = DiscoveryReport(
        target_name="demo",
        target_path="/tmp/t.py",
        vllm_python="/tmp/py",
        nsys=rep,
        inventory=[
            {
                "class_name": "GemmaRMSNorm",
                "registered_name": "gemma_rms_norm",
                "count": 128,
                "uses_triton_hint": False,
                "sample_path": "model.layers.0.input_layernorm",
                "is_custom_op": True,
                "is_pluggable_layer": False,
            }
        ],
    )
    md = format_discovery_markdown(disc)
    assert "vllm::rms_norm_kernel" in md
    assert "GemmaRMSNorm" in md
    assert "Fusion Candidates" in md


def test_write_discovery_plugin_and_target_spec(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "disc_plugin"
    name = write_discovery_plugin(plugin_dir)
    assert name == DISCOVERY_PLUGIN_NAME
    ep = plugin_dir / f"{name}-0.1.dist-info" / "entry_points.txt"
    assert "[vllm.general_plugins]" in ep.read_text(encoding="utf-8")
    ast.parse((plugin_dir / f"{name}_plugin.py").read_text(encoding="utf-8"))

    fake_py = tmp_path / ".venv" / "bin" / "python"
    fake_py.parent.mkdir(parents=True)
    fake_py.write_text("", encoding="utf-8")
    target = tmp_path / "offline_target.py"
    target.write_text('TARGET_NAME = "my_vllm_model"\n', encoding="utf-8")

    spec = load_target_spec(target)
    assert spec.name == "my_vllm_model"
    assert spec.vllm_python == fake_py.resolve()

    env = build_target_env(
        spec,
        plugin_dir=plugin_dir,
        plugin_name=name,
        single_process=True,
    )
    assert env["VLLM_PLUGINS"] == name
    assert env["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
    assert str(plugin_dir.resolve()) in env["PYTHONPATH"]


def test_e2e_result_roundtrip() -> None:
    res = E2EResult(
        ok=True,
        prefill=StageTiming(120.5, (120.5,), 2048, 16995.8),
        decode_b1=StageTiming(800.0, (800.0,), 96, 120.0),
        decode_b4=StageTiming(950.0, (950.0,), 384, 404.2),
        outputs=(PromptOutput("decode_b1", 0, 48, (1, 2, 3), ({1: -0.1, 2: -2.4},)),),
        plugin_loaded=True,
        plugin_manifest={"ops": ["rms"]},
        cudagraph_enabled=True,
        wall_s=45.2,
    )
    rt = E2EResult.from_dict(res.to_dict())
    assert rt == res


def test_profiler_cli_argparse_and_main(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ns = vllm_profiler._parse_args(["--target", "t.py", "--out", "out_dir"])
    assert ns.target == Path("t.py")
    assert ns.out == Path("out_dir")
    assert ns.vllm_python is None
    assert ns.nsys_bin is None
    assert ns.timeout_s == 900.0
    assert ns.skip_trace is False

    target = tmp_path / "target.py"
    py_exe = tmp_path / "python"
    out_dir = tmp_path / "disc"
    spec = TargetSpec(name="demo", target_path=target, vllm_python=py_exe)
    calls: list[dict[str, object]] = []

    loaded: list[tuple[Path, Path | None]] = []

    def _fake_load(t: Path, py: Path | None) -> TargetSpec:
        loaded.append((t, py))
        return spec

    monkeypatch.setattr(vllm_profiler, "load_target_spec", _fake_load)

    def _fake_ok(s: TargetSpec, **kwargs: object) -> DiscoveryReport:
        calls.append({"spec": s, **kwargs})
        return DiscoveryReport(
            target_name=s.name,
            target_path=str(s.target_path),
            vllm_python=str(s.vllm_python),
            nsys=vllm_profiler.NsysReport(
                total_gpu_ms=10.0,
                total_kernel_calls=2,
                category_ms={"triton": 10.0},
                kernels=(),
                stage_totals_ms={},
                stage_kernels={},
                chains=(),
            ),
            trace_error="minor trace warn",
        )

    monkeypatch.setattr(vllm_profiler, "run_discovery", _fake_ok)
    rc = vllm_profiler.main(
        [
            "--target",
            str(target),
            "--vllm-python",
            str(py_exe),
            "--out",
            str(out_dir),
            "--nsys-bin",
            "/opt/nsys",
            "--timeout-s",
            "120",
            "--skip-trace",
        ]
    )
    assert rc == 0
    assert loaded == [(target, py_exe)]
    assert calls == [
        {
            "spec": spec,
            "output_dir": out_dir,
            "nsys_bin": "/opt/nsys",
            "timeout_s": 120.0,
            "run_trace": False,
        }
    ]
    captured = capsys.readouterr()
    assert "# vLLM Discovery Report" in captured.out
    assert "trace warning: minor trace warn" in captured.err

    monkeypatch.setattr(
        vllm_profiler,
        "run_discovery",
        lambda s, **_kw: DiscoveryReport(
            target_name=s.name,
            target_path=str(s.target_path),
            vllm_python=str(s.vllm_python),
            nsys=None,
            nsys_error="nsys missing",
        ),
    )
    rc_fail = vllm_profiler.main(["--target", str(target), "--out", str(out_dir)])
    assert rc_fail == 1
    assert "nsys error: nsys missing" in capsys.readouterr().err
