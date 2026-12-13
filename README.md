# FixiHouse Roofing Case

Synthetic analysis backing a take-home product case. All data is synthetic.

## Mac setup

```bash
# if python3 --version is below 3.10:  brew install python@3.12
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

## What it does

`python run_all.py` regenerates all synthetic data, runs validation checks,
executes every notebook, writes figures to `figures/`, and produces
`outputs/summary.md`.

All figures and outputs carry the footer: **SYNTHETIC DATA. Not FixiHouse data.**
