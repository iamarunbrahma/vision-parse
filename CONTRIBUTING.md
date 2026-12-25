# Contributing to Vision Parse

## Code of conduct

- Treat contributors and reviewers with respect.
- Give direct, constructive feedback on code and documentation.
- Keep pull requests focused on one clear change.

## Development setup

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/vision-parse.git
   cd vision-parse
   ```

2. Install [uv](https://docs.astral.sh/uv/):

   macOS / Linux:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   Windows:
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

3. Sync dependencies and activate the virtual environment:
   ```bash
   uv sync --extra dev --extra all && source .venv/bin/activate
   ```
   Add `--extra paddle` if you are working on `paddleocr-vl` (Python 3.9 to 3.13, about 400 MB extra).

## Workflow

1. Create a branch from `main`:
   ```bash
   git checkout -b fix/short-description
   # or
   git checkout -b feat/short-description
   ```

2. Make your changes and add tests covering the new behavior or bug fix. Update docs when changing public options or supported models.

3. Run checks before committing:
   ```bash
   make lint    # ruff check . --fix
   make format  # black .
   make test    # pytest -v --capture=no
   ```

4. Commit, push your branch, and open a pull request against `main` describing what changed and linking any related issue.
