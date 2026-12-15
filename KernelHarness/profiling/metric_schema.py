"""Single source of truth for NCU profiling metrics and Roofline thresholds."""

from __future__ import annotations

from dataclasses import dataclass

UNDERUTILIZED_THRESHOLD = 60.0
ROOFLINE_THRESHOLD = 92.0
TENSOR_CORE_THRESHOLD = 5.0


@dataclass(frozen=True, slots=True)
class MetricSpec:
    """Definition of one NCU metric and its prompt display format."""

    key: str
    label: str
    unit: str = ""


COMPUTE_SOL = MetricSpec(
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "Compute SOL",
    "%",
)
MEMORY_SOL = MetricSpec(
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "Memory SOL",
    "%",
)
TENSOR_CORE = MetricSpec(
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "Tensor Cores",
    "%",
)
SM_CYCLES = MetricSpec(
    "sm__cycles_active.avg",
    "SM cycles",
    "cycles",
)

NCU_CORE_METRICS: tuple[MetricSpec, ...] = (
    COMPUTE_SOL,
    MEMORY_SOL,
    TENSOR_CORE,
    SM_CYCLES,
)

# Non-SOL detail sections rendered below the Roofline summary; base units enforced via
# `ncu --print-units base` so MiB/KB formatting scales raw bytes deterministically.
NCU_DETAIL_GROUPS: tuple[tuple[str, tuple[MetricSpec, ...]], ...] = (
    (
        "Memory & Cache",
        (
            MetricSpec(
                "dram__throughput.avg.pct_of_peak_sustained_elapsed",
                "DRAM SOL",
                "%",
            ),
            MetricSpec(
                "dram__bytes_read.sum",
                "DRAM Read",
                "MiB",
            ),
            MetricSpec(
                "dram__bytes_write.sum",
                "DRAM Write",
                "MiB",
            ),
            MetricSpec(
                "l1tex__t_sector_hit_rate.pct",
                "L1 Hit",
                "%",
            ),
            MetricSpec(
                "lts__t_sector_hit_rate.pct",
                "L2 Hit",
                "%",
            ),
            MetricSpec(
                "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct",
                "Global Load Coalescing",
                "%",
            ),
        ),
    ),
    (
        "Occupancy & Launch Limits",
        (
            MetricSpec(
                "sm__warps_active.avg.pct_of_peak_sustained_active",
                "Active Warps",
                "%",
            ),
            MetricSpec(
                "launch__registers_per_thread",
                "Regs/Thread",
                "",
            ),
            MetricSpec(
                "launch__shared_mem_per_block_allocated",
                "SMEM/Block",
                "KB",
            ),
            MetricSpec(
                "launch__occupancy_limit_registers",
                "Reg Limit",
                "blocks/SM",
            ),
            MetricSpec(
                "launch__occupancy_limit_shared_mem",
                "SMEM Limit",
                "blocks/SM",
            ),
        ),
    ),
    (
        "Warp Stalls",
        (
            MetricSpec(
                "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
                "Long Scoreboard (DRAM)",
                "%",
            ),
            MetricSpec(
                "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
                "Short Scoreboard (SMEM/L1)",
                "%",
            ),
            MetricSpec(
                "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
                "Barrier",
                "%",
            ),
        ),
    ),
)

NCU_ALL_METRICS: tuple[MetricSpec, ...] = (
    *NCU_CORE_METRICS,
    *(spec for _, specs in NCU_DETAIL_GROUPS for spec in specs),
)

NCU_METRIC_KEYS: tuple[str, ...] = tuple(spec.key for spec in NCU_ALL_METRICS)
