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
executes every notebook, writes figures to `figures/`.

All figures and outputs carry the footer: **SYNTHETIC DATA. Not FixiHouse data.**


roofing-case/
  run_all.py                      One command: generate, validate, simulate, run notebooks, figures, summary
  requirements.txt                pandas, numpy, scipy, statsmodels, matplotlib, jupyter, nbconvert

  src/
    config.py                     Every planted parameter, date and the seed. The answer key in code form.
    generate.py                   Builds the seven synthetic tables
    simulate_experiment.py        Simulates the A/B test and writes experiment_*.csv
    metrics.py                    All analysis logic: funnels, decomposition, tests, power, CIs, stop rule
    plotting.py                   save_fig(): every chart goes through here and gets the synthetic footer
    make_figures.py               The five slide figures
    write_summary.py              Writes outputs/summary.md from computed results

  checks/
    validate_planted.py           12 checks that the data contains the planted pattern
    validate_experiment.py        4 checks on the simulated experiment
    validate_outputs.py           5 checks on figures, notebook hygiene and blind-analysis rules (This wont be needed with real data)

  notebooks/
    01_confirm_the_drop           Is the drop real or a tracking problem?
    02_diagnose_by_layer          What caused it? Mix vs rate, step drop-off, answers, red herrings
    03_trace_complaints           Where do contractor complaints come from?
    04_north_star                 North Star over time and by channel; cost per accepted lead
    05_experiment_design_and_simulation   Power, randomization, SRM, stop rule, results, decision

  data/synthetic/                 All generated CSVs (about 490k rows in total)
  figures/                        fig01 to fig05 for slides, plus notebook working charts

The data

sessions.csv : 62,243 rows. One row per session: date, visitor, channel, campaign, creative, ad promise, device, state, site version, bot flag

form_events.csv : 233,252 rows. One row per form step reached, with the answer. Steps 10 to 12 hold placeholders (<address>, <name_email>, <phone_consent>), never personal data

leads.csv : 4,723 rows. Submitted leads: phone validity, TrustedForm certificate, duplicate flag, in contractor area, contractor, sale price

contractor_outcomes.csv : 4,723 rows. Contacted, appointment, accepted, return requested and reason, days to outcome

contractors.csv : 30 rows. 27 mid-tier and 3 enterprise contractors with the states they serve

ad_spend.csv : 538 	Daily spend, clicks and impressions by channel, campaign and creative

crm_leads_daily.csv, analytics_submits_daily.csv: 42 each The two lead counts to reconcile

experiment_*.csv : 4 files. Assignments, form events, leads and matured outcomes for the simulated test



