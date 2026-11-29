# Working on this repository

How to set it up, run the checks and make a change. Why each tool and setting is
there: [DECISIONS.md](DECISIONS.md).

## Set up, test, lint

```bash
python -m venv .venv && . .venv/bin/activate         # Python 3.12
pip install -r requirements-dev.txt
pip install pre-commit==4.7.0 && pre-commit install  # hooks run before every commit
pytest -q
coverage run -m pytest -q && coverage report         # with coverage, as in CI
python scripts/make_tables.py --check                # the README tables match results/
python -m cooling_surrogate.pipeline --config configs/smoke.json --results smoke-results  # tiny run
pre-commit run --all-files                           # every hook, as CI runs them
```

## Layout

- `cooling_surrogate/`: the package, one module per part (`physics`, `data`, `model`, `checks`, `metrics`, `gate`, `registry`, `monitor`, `speed`, `service`). `pipeline.py` runs a whole config.
- `configs/`: `full.json`, the published run, whose thresholds were set before its first run, and `smoke.json`, a tiny one.
- `results/`: the files of the full run. Every README table is written from them.
- `scripts/make_tables.py`: writes the README tables; `--check` only compares.
- `tests/`: the tests. `Dockerfile`: the image of the HTTP service.

## Rules for every change

- Every number in the README comes from a file in `results/`. `scripts/make_tables.py` writes the tables, and CI checks that they match; never type a number by hand.
- Result files are written by the code. Never edit one by hand; run the code again.
- No dead code: no unused functions, arguments, settings or commented-out code.
- Comments say why, not what: no section banners, no emoji, no docstrings that repeat the signature, no marketing words.
- A new dependency, tool, limit or threshold gets a short entry in DECISIONS.md: why, and which alternative was rejected.
- Commits are authored as `Zuhal Karadavut <94466074+zuhalsicim@users.noreply.github.com>`; a message says what changed and why, with no trailers.
