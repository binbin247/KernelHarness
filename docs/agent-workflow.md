# Agent Workflow for nano-KernelAgent

Practical environment setup, runtime constraints, and verification commands. The design principles in `AGENTS.md` take priority over everything here.

## Environment Setup

Always use `uv` and `.venv/bin/` tools; never system `python3` or bare `pip`.

```bash
uv venv --python 3.12 .venv
UV_LINK_MODE=copy uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/pre-commit install
```

## Runtime Rules

- **GPUs:** Always run with `CUDA_VISIBLE_DEVICES=6,7` (use `CUDA_VISIBLE_DEVICES=7` when running on a single GPU). Never occupy other GPUs on this shared L40S server.
- **NCU (`ncu`):** Use `/usr/local/cuda-12.9/bin/ncu` when `ncu` is not on the default `PATH`.
- **Outputs:** Write experiment artifacts and traces to `runs/`; never commit `runs/` or `.env`.

## Verification & Linting

```bash
# Environment sanity check:
CUDA_VISIBLE_DEVICES=6,7 .venv/bin/python -c "import torch, triton, openai, pydantic; print(torch.__version__, triton.__version__, torch.cuda.device_count())"

# Offline unit tests (skips `@pytest.mark.gpu` by default):
.venv/bin/pytest -q

# Live GPU / NCU smoke tests:
CUDA_VISIBLE_DEVICES=7 .venv/bin/pytest -m gpu -v -s

# Lint & format (Python 88-char limit, configured in ruff.toml):
.venv/bin/pre-commit run
# Or directly on changed files:
.venv/bin/ruff check --fix <files>
.venv/bin/ruff format <files>
```

## Commits

- Keep commits small and focused; run `.venv/bin/pre-commit run` before committing.
- Never commit `runs/`, `.env`, or generated profiler/build artifacts.
