"""Offline vllm.LLM target definition for Qwen3.8-27B-FP8 on L40S."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGET_NAME = "qwen3_8_27b_fp8"
VLLM_PYTHON = ROOT / ".venv" / "bin" / "python"
MODEL_DIR = ROOT / "models" / "Qwen3.8-27B-FP8"

LLM_KWARGS: dict[str, object] = {
    "model": str(MODEL_DIR),
    "tensor_parallel_size": 1,
    "gpu_memory_utilization": 0.90,
    "max_model_len": 16384,
    "max_num_seqs": 4,
    "max_num_batched_tokens": 4096,
    "enable_prefix_caching": False,
    "limit_mm_per_prompt": {"image": 4, "video": 1},
}

_TOPICS = (
    "GPU kernel fusion, memory hierarchy, L2 cache reuse, and warp occupancy",
    "Transformer KV cache paging, chunked prefill scheduling, and CUDA Graph replay",
    "Gated DeltaNet linear attention state updates, causal conv1d, and RMSNorm",
    "FP8 blockwise quantization scaling, tensor core MMA throughput, and epilogues",
)


def _make_prompt(topic: str, repeats: int, seed_tag: str) -> str:
    """Build a deterministic prompt of configurable approximate token length."""
    body = " ".join(
        f"[{seed_tag}#{i}] Explain {topic} in concrete systems engineering detail, "
        f"focusing on hardware counters, arithmetic intensity, and latency bottlenecks."
        for i in range(repeats)
    )
    return (
        "<|im_start|>system\nYou are a concise GPU systems engineer.<|im_end|>\n"
        f"<|im_start|>user\n{body}\nSummarize the key insight in three bullet points."
        "<|im_end|>\n<|im_start|>assistant\n"
    )


def get_prefill_prompts() -> list[str]:
    """Fixed prompts spanning ~256, ~512, ~1024, and ~2048 tokens for prefill."""
    return [
        _make_prompt(_TOPICS[0], 10, "pf256"),
        _make_prompt(_TOPICS[1], 22, "pf512"),
        _make_prompt(_TOPICS[2], 45, "pf1024"),
        _make_prompt(_TOPICS[3], 90, "pf2048"),
    ]


def get_decode_prompts() -> list[str]:
    """Fixed short prompts (~48 tokens each) for decode b1 and b4 throughput."""
    return [_make_prompt(_TOPICS[i], 2, f"dec{i}") for i in range(4)]


def get_sampling_params(stage: str) -> dict[str, object]:
    """Return deterministic SamplingParams kwargs for each measurement stage."""
    if stage == "prefill":
        return {"temperature": 0.0, "max_tokens": 1, "logprobs": 5, "ignore_eos": True}
    if stage in {"decode_b1", "decode_b4"}:
        return {"temperature": 0.0, "max_tokens": 96, "logprobs": 5, "ignore_eos": True}
    if stage == "trace":
        return {"temperature": 0.0, "max_tokens": 6, "ignore_eos": True}
    raise ValueError(f"Unknown stage: {stage}")


if __name__ == "__main__":
    from vllm import LLM, SamplingParams

    llm = LLM(**LLM_KWARGS)
    out = llm.generate(
        get_decode_prompts()[:1],
        SamplingParams(**get_sampling_params("decode_b1")),
    )
    print(f"Generated {len(out[0].outputs[0].token_ids)} tokens")
