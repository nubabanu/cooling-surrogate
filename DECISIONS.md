# Decisions

Each entry: what was chosen, why, and what was rejected.

## Solver, Surrogate, and Gate Architecture

### 1D enthalpy finite-volume solver with Rannacher startup and chord capacity (`physics.py`)

Semi-crystalline polymer cooling releases latent heat over a narrow temperature band around `T_CRYST`. Evaluating `dH/dT` only at the old or new temperature lets a step jump across the crystallisation peak without removing the latent heat; using the Picard-iterated chord `(H(T_new) - H(T_old)) / (T_new - T_old)` conserves enthalpy to `< 1e-6` of removable heat on every step. Four initial backward-Euler steps (`STARTUP_STEPS = 4`, Rannacher damping) suppress Crank-Nicolson's spurious oscillations caused by the discontinuous step change at the mould boundary while preserving second-order convergence (`O(dx^2 + dt^2)` verified against the exact Robin Fourier series at zero latent heat). Rejected: explicit forward Euler (prohibitive `dt ~ dx^2` stiffness) and un-damped Crank-Nicolson (oscillations near `x = s/2` at early Fourier times).

### Dimensionless target scaling (`model.py`)

The MLP predicts standardised `log(t_cool)`, dimensionless temperature `theta = (T - T_mould) / (T_melt - T_mould)`, and removed heat divided by `removable_heat(case)`, then maps back to physical units analytically from the request inputs. Scaling removes orders-of-magnitude loss imbalance across wall thicknesses (`t_cool ~ s^2`) without hard-clamping outputs inside the network, so the physics checks remain genuine out-of-sample tests rather than tautologies. Rejected: predicting raw Kelvin and Joules directly, and hard-wiring boundary clamps that hide extrapolation failure.

### Upper-confidence-bound promotion gate and content-hashed lineage (`gate.py`, `data.py`)

A registered candidate is promoted to `production` only if the 95 % percentile-bootstrap upper bound of every error criterion and the 95 % Wilson upper bound of every physics-check violation rate fall within policy thresholds, and `meta.dataset_version` matches the SHA-256-verified test manifest (`data.code_hash()` hashes `physics.py` and `data.py` into the dataset recipe). Gating on upper confidence bounds prevents small test sets from promoting noisy models by chance. Rejected: gating on point estimates alone.

### Two-guard solver fallback and decoupled serving dependencies (`service.py`)

Every `/v1/cooling-time` request checks whether inputs lie inside `[box_lo, box_hi]` and whether the surrogate's prediction satisfies all five physics invariants (`within_bounds`, `cools_monotonically`, `coolest_at_face`, `energy_balance`, `ejects_at_cooling_time`); if either fails, `physics.solve` computes the exact finite-volume answer and logs both values so `monitor.py` can quantify the error avoided by fallback. `requirements-serve.txt` omits MLflow, enforced statically by an `import-linter` contract forbidding `cooling_surrogate.service` from importing `registry`, `train`, `gate`, or `pipeline`.

### The thread count is set in the thread that answers (`service.py`)

`create_app` reads `COOLING_TORCH_THREADS` (default 1) and calls `torch.set_num_threads` with it, and the `/v1/cooling-time` handler calls it again before the model runs. torch passes the count to MKL only for the calling thread, and FastAPI answers a sync handler in a worker thread, where MKL used every core: with `torch.backends.mkl.verbose` on, the four GEMMs of one request ran on 16 threads of a 16-thread AMD CPU, and on 1 after this change. A GEMM split over threads can round differently. On GitHub's Intel Xeon Platinum 8370C runners the heat removed that the service returned differed from a direct `model.predict` call by less than 1e-7 relative; the exact comparison in sim-tools-mcp found it (CI run 46644135541, 1 Dec 2026). With the count set in the answering thread, the service computes as configured and returns the library's bits on any CPU. The call costs about 0.2 µs per request. The call in `create_app` stays, so that a bad value stops the start instead of the first request. No result file changes: on the CPU of the published run (`results/run.json`), the service returned the same bits as a direct call before and after this change, in 299 of 299 surrogate answers to test-set inputs. `tests/test_service.py` checks that the thread that runs the model was given the configured count, which does not depend on the CPU.

Rejected: setting `MKL_NUM_THREADS` in the service module before torch loads, which works only if nothing imported torch earlier and changes MKL for everything else in the same process; setting it in the Dockerfile only, which leaves a service started any other way, and the tests, computing differently; a single inference thread, which queues every request behind it and adds a thread hop to fix what a 0.2 µs call fixes; an `async` handler on the event-loop thread, which would block every other request during a 0.3 s solver fallback.

## Checks and CI

### pre-commit runs the checks

One file, `.pre-commit-config.yaml`, lists every check with a pinned version. The same hooks run locally before each commit and in CI on every push (job `pre-commit` in `.github/workflows/ci.yml`), so a check cannot pass in one place and fail in the other. Rejected: a Makefile or a script, which runs only when someone remembers it, and pre-commit.ci, which needs a GitHub App with write access to the repository.

### Basic file checks (pre-commit-hooks)

`check-yaml` and `check-toml` stop config files that would not parse, `check-merge-conflict` stops leftover conflict markers, `check-added-large-files` stops a file over 500 kB from being committed by accident, and two fixers remove trailing spaces and add the final newline, so diffs show only real changes. No hook touches `results/`: those files are written by code and must stay byte for byte as it wrote them.

### ruff check and ruff format

One fast tool for lint, import order and formatting. It used to run as a step of the test job; now it runs once, in the pre-commit job, at the same version (0.17.6) as in `requirements-dev.txt`. Rejected: flake8, isort and black, three tools for what ruff does alone.

### mypy --strict, vulture and import-linter

`mypy --strict`, `vulture` and `import-linter` run in the `test` job of `.github/workflows/ci.yml`, where the full environment (`requirements-dev.txt`) is installed. `physics.py` and `data.py` stay byte-for-byte untouched so `data.code_hash()` continues to match `results/dataset.json` (`recipe.code_sha256`), verified by a unit test. `import-linter` enforces both the seven-layer package hierarchy and the boundary keeping `cooling_surrogate.service` free of MLflow/training imports so the slim `requirements-serve.txt` Docker image cannot break.

### typos

Finds misspelled words in code, comments and the README. It knows a list of common misspellings and flags nothing else, so most names and units pass. It only reports: a German word or a name that looks like a misspelling would otherwise be "corrected" in place. `pyproject.toml` lets through the German summary of the README, the Fourier number `fo` and content hashes such as `ds-b17ba686b995`. Rejected: codespell, which does the same with a longer list of exceptions to keep.

### actionlint

Checks the workflow files before they are pushed: syntax, `${{ }}` expressions, the inputs of known actions, and every `run:` script through ShellCheck where ShellCheck is installed (as on GitHub's runners). Rejected: finding these errors only when a run fails.

### zizmor

Security checks for the workflows: actions not pinned to a commit, the checkout token left in the workspace, permissions wider than needed, values from outside pasted into shell commands. Rejected: reviewing workflows by eye only; zizmor knows the attacks that have hit real projects and runs on every change.

### gitleaks

Stops a commit that contains a key, a token or a password. Before a commit it reads what is staged; in CI, where nothing is staged, the step "No secret in any commit" reads the whole history (hence `fetch-depth: 0`). GitHub's secret scanning and push protection are on as well, but they act only when a commit reaches GitHub; gitleaks stops it before it leaves the machine. Rejected: the gitleaks GitHub Action, a second copy of the same tool with a version of its own to keep up to date.

### hadolint

Checks the Dockerfile: base images without a tag, a container that runs as root, shell-form commands, and the shell in `RUN` lines through ShellCheck. Two findings were fixed: the image runs as user 10001 instead of the name `app` (Kubernetes can check `runAsNonRoot` only for a numeric user), and the health check runs Python directly instead of through a shell. It comes from `hadolint-py`, which ships the hadolint binary as a Python package. Rejected: hadolint's own hook, which needs Docker or a system install.

### Coverage in the run summary

The tests run under coverage.py (`coverage run -m pytest`, with branch coverage), and `coverage report --format=markdown` writes the table into the run summary, so every run shows what the tests reach. Coverage counts the package `cooling_surrogate/`; the pipeline as a whole runs in the smoke job. The floor `fail_under = 65` in `pyproject.toml` fails the run when coverage drops: 70.4 % on 29 Nov 2026, rounded down to the multiple of 5 at least one point below, so that a small difference between Linux and Windows runs cannot fail it. Rejected: Codecov, a third-party app with a token; coverage comments on pull requests, which need a bot with write access; pytest-cov, a plugin for what one more command does.

### pip-audit

`.github/workflows/pip-audit.yml` installs the packages the way CI installs them for the tests and checks every installed package, the dependencies of the dependencies included, against the Python advisory database: on pull requests, on pushes to `main` and every Monday, because new advisories appear without any change here. Packages it cannot check are listed as skipped: the CPU build of PyTorch, whose version ends in `+cpu`. Rejected: Dependabot alerts alone, which see only the packages named in the requirement files, and `pypa/gh-action-pip-audit`, a wrapper around the same tool whose last release is from August 2024.

### Actions pinned to commit SHAs

A tag such as `v7` can be moved to other code; a commit SHA cannot. The version stays as a comment, and Dependabot updates both. Every checkout sets `persist-credentials: false`, because no job pushes, and the token of every job may only read the repository (`contents: read`); only the CodeQL job may also write its findings (`security-events: write`). Rejected: tags, which trust the action's owner and everyone who can push to it.

### Dependabot

Once a week, one grouped pull request per ecosystem: GitHub Actions, the pre-commit hooks and pip (`requirements*.txt`). A release is proposed only when it is seven days old, so a broken or hijacked release is usually withdrawn before it gets here. `requirements.txt` holds the versions the published results were made with. Its pull requests are never merged automatically: a bump to one of these pins needs a new run of the pipeline first, and is merged together with that run's results or closed. Rejected: Renovate, which needs an app, and updating by hand, which does not happen.

### CodeQL

GitHub's code scanning for the Python code: injection, path traversal, unsafe deserialisation, weak cryptography. It runs on pushes to `main` and on pull requests, and its findings appear under Security > Code scanning. Rejected: Bandit, which looks at one statement at a time, while CodeQL follows a value from where it enters to where it is used.

### CONTRIBUTING.md

The contributor guide (setup, checks, layout, rules for every change) is `CONTRIBUTING.md`, the file GitHub links when someone opens an issue or a pull request. Rejected: rules spread over the README, where nobody looks for them before a change.
