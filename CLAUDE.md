# CLAUDE.md

## Project Overview

Educational Docker-based development environment for AI/ML and robotics courses. Supports PyTorch with GPU acceleration and ROS 2 (Jazzy) for robotics development.

## Development Workflow

**CRITICAL**: This is a **container-first development environment**. All development workflows and make commands are designed to run **inside the devcontainer**, not on the host machine.

### Starting Development
1. Open the project in VS Code with the Dev Containers extension
2. Use "Dev Containers: Reopen in Container" command
3. To switch services, edit `.devcontainer/devcontainer.json` and change the `"service"` field:
   - `"torch.dev.gpu"` for PyTorch development (default)
   - `"ros.dev.gpu"` for ROS 2 development
   - Then rebuild the container using "Dev Containers: Rebuild Container"
4. Once inside the container, run `make start` to initialize the environment

### Key Constraints
- **Python environment setup** (`make start`, `make venv-recreate`) must run inside the container
- The Makefile uses `uv` package manager which is only available in the container
- The make targets install the versions in `uv.lock` into `.venv-container` (`.venv` outside a container)

### Host vs. Container Operations
- **Inside Container**: All make commands, Python development, package management
- **On Host**: Git operations, editing `.devcontainer/devcontainer.json` to switch services

## Development Commands

**Note**: All commands below must be executed from within the devcontainer.

### Initial Setup (Inside Container)
```bash
make start                    # Create venv, sync deps, install package (MUST run in container)
source .venv/bin/activate     # Activate environment
```

### Code Quality
```bash
make format                   # Format with ruff
make lint                     # Lint with auto-fix
make lint-check               # Lint without modifications
make type-check               # MyPy strict type checking
make quality                  # All quality checks (lint-check + type-check)
make style                    # Format + lint combined
make fixup                    # Fix only modified files
```

### Testing
```bash
make test                     # Run pytest
make test-cov                 # Pytest with coverage (HTML + terminal)
```

### Dependencies
```bash
make deps-sync                # Install the core and dev dependencies from uv.lock
make deps-update              # Move uv.lock to the newest allowed versions
make venv-recreate            # Clean and recreate venv (MUST run in container)
```

### Build
```bash
make build                    # Build wheel
make clean                    # Remove build artifacts
```

## Architecture

### Container Services (docker-compose.yml)
- **torch.dev.gpu**: PyTorch development with CUDA 13.0 (default). The host needs NVIDIA driver 580 or newer
- **torch.dev.cpu**: PyTorch development, CPU-only (no GPU required)
- **ros.dev.gpu**: ROS 2 Jazzy with TurtleBot3, slam-toolbox, foxglove-bridge

Switch services by editing the `"service"` field in `.devcontainer/devcontainer.json` and rebuilding the container.

### Directory Structure
- `notebooks/` - executed course notebooks, one subdirectory per topic, tracked in `notebooks/notebook-database.yml`. Written by the eaia publishing pipeline, see below
- `scripts/` - helper scripts including notebook execution
- `assignments/` - Jupyter notebooks for course assignments
- `project/` - Student project source code
- `docs/` - Quarto documentation (qmd + ipynb)
- `ros_ws/` - ROS 2 workspace with colcon build system
- `docker/` - Dockerfile variants (torch/ros, gpu/cpu, dev/prod)
- `.aeos/` - cards that describe ClawGrab to Aegean AI OS. Nothing here reads them, see `.aeos/README.md`

### Relationship to the eaia site repo

This repo is `github.com/pantelis/eng-ai-agents` and is the target of `ENG_AI_AGENTS_PATH` in
the eaia site repo. Notebooks under `notebooks/` are published here by eaia's
`manage_notebooks.py`, executed, and copied back.

- **Do not hand-edit published notebooks here.** Fix the source in eaia's `aiml-common`
  submodule and republish, or your change is overwritten on the next copyback.
- **Never commit or push a notebook whose source has not landed on the site.** The Colab badge
  points at `eng-ai-agents/blob/main/...`, so the aiml-common and eaia changes must be merged
  first.
- **Never add `*_solutions.ipynb` files** or registry rows for them. Solutions notebooks are
  instructor-only and stay in eaia.

### Package Management
Dependencies are declared in `pyproject.toml` and pinned in `uv.lock`. Every install target
runs `uv sync --frozen --inexact`, so each container gets the locked versions, and packages you
installed yourself stay in place. After changing `pyproject.toml`, run `uv lock` inside the
container and commit `uv.lock` with it.

Some versions are held on purpose, each with a comment in `pyproject.toml`:

- torch, torchvision and torchaudio match the build in the `torch.dev.gpu` base image (CUDA 13.0).
  gpu-node-1 and gpu-node-2 run driver 580; newer torch wheels are built for CUDA 13.2.
- `ray` matches the version of the Ray cluster, because a client of another version cannot connect.
- newton stays at 1.6.0, with the warp-lang it was tested with. Newton 1.7 to 1.9 change physics
  defaults and remove APIs that the kinematics and VLA notebooks use.

## Code Style

- **Formatter/Linter**: Ruff (line length: 119)
- **Type Checker**: MyPy strict mode
- **Python**: 3.12 or newer

Key ruff rules enabled: E, W, F, I, C, N, UP, B, A, S, T20, SIM, ARG, PTH, PL, RUF

## ROS 2 Development

```bash
# Build ROS workspace
cd ros_ws && colcon build

# Source workspace
source ros_ws/install/setup.bash

# Launch Foxglove bridge
ros2 launch foxglove_bridge foxglove_bridge_launch.xml
```

Useful aliases in ROS container: `cbuild` (colcon build), `ssetup` (source setup), `rosdi` (rosdep install), `cyclone`/`fastdds` (RMW selection).

## Notebook Execution

**CRITICAL**: Notebooks MUST always be executed inside their corresponding Docker container, never on the host. Each notebook's execution environment is specified in `notebooks/notebook-database.yml`.

### Execution Environments
- **`torch.dev.gpu`**: PyTorch notebooks with CUDA (most notebooks)
- **`torch.dev.cpu`**: PyTorch notebooks, CPU-only fallback
- **`ros.dev.gpu`**: ROS 2 robotics notebooks
- **`colab`**: Google Colab only (cannot run locally, skipped automatically)

### Running Notebooks (from host)
The `make execute-notebook` target automatically looks up the environment from the registry and runs via `docker compose run`:
```bash
# Single notebook: auto-detects Docker service from registry
make execute-notebook NOTEBOOK=reinforcement-learning/value-based-algorithms/prediction/td-vs-mc-mrp/td-vs-mc-mrp.ipynb

# All registered notebooks (uses torch.dev.gpu by default, colab notebooks are skipped)
make execute-all-notebooks

# All registered notebooks in CPU container
make execute-all-notebooks ENV=torch.dev.cpu
```

These make targets:
1. Look up the notebook's environment in `notebooks/notebook-database.yml`
2. Launch the appropriate Docker container via `docker compose run`
3. Install notebook dependencies (`make install-notebooks`) inside the container
4. Execute with papermill and extract output artifacts (images, Plotly HTML, tables)

### Artifact Extraction
After execution, artifacts are automatically extracted from notebook cell outputs into `notebooks/<topic>/output/`:
- `output/images/*.png`: Matplotlib plots (base64-decoded from cell outputs)
- `output/images/*.html`: Plotly interactive charts (self-contained HTML)
- `output/text/*.html`: HTML tables (DataFrames, styled tables)

All output dirs are gitignored via `notebooks/**/output/`.

### Prerequisites (Inside Container)
```bash
make start                    # Initial environment setup
make install-notebooks        # Install the notebooks extra from uv.lock and register the kernel
```

### Adding Notebook Dependencies
Notebook-specific packages (matplotlib, seaborn, scikit-learn, etc.) live in `pyproject.toml` under `[project.optional-dependencies] notebooks`. Add new packages there, run `uv lock`, and re-run `make install-notebooks`.

## Port Mappings (configurable via .env)

| Service | Jupyter | Quarto | Dev Server | ROS Master | Foxglove |
|---------|---------|--------|------------|------------|----------|
| torch.dev.gpu | 8888 | 4100 | 8000 | - | - |
| torch.dev.cpu | 8889 | 4101 | 8001 | - | - |
| ros.dev.gpu | 8880 | 4180 | 8078 | 11311 | 8765 |
