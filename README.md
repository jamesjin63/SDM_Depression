# SDM_Depression

A system dynamics model of depressive symptoms and mental health service capacity among adults aged 45 years and older in China. Six CHARLS survey waves inform transitions between never-positive, symptomatic and remitted states. The outcome is a CES-D-10 score of 10 or higher. The monthly service model distinguishes unrecognised symptoms, waiting, acute treatment and post-remission care.

## Run the analysis

Use Python 3.11 and the survey files described in [the input guide](data/README.md). From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --data-dir data/charls
```

The default run rebuilds the person-wave panel and fits the full, through-2018 holdout and period-independent transition models. To repeat a simulation with the same survey files and existing local fits, add `--reuse-fits`. Use `--output-dir` to select a separate directory for another run.

## Analyses and outputs

The national population follows UN World Population Prospects 2024. Interventions begin in 2027 and include screening, capacity expansion, their combination, relapse prevention, upstream prevention and a national-target scenario. The analysis compares outcomes over 2027–2041 using 1,000 paired probabilistic draws, evaluates 35 equal-budget allocations, and projects baseline demand through 2050. Costs are expressed in US dollars at 7.1875 CNY per dollar. The incremental cost-effectiveness ratio divides mean incremental cost by mean symptomatic person-years averted.

| Directory under `results/` | Contents |
| --- | --- |
| `figures/`, `supplementary_figures/` | Figures 1–8 and supplementary figures 1–9 as PDF and PNG |
| `source_data/` | CSV and Excel data by figure panel |
| `tables/`, `supplementary_tables/` | Three main tables, eleven supplementary tables and a combined workbook |
| `work/` | Local survey panel, fitted models and intermediate simulations; keep private |

The last wave spans 2021–2023. Historical holdout predictions use transition rates estimated through 2018. Treatment is self-reported for emotional, nervous or psychiatric problems. Scenario results depend on assumed capacity, referral completion and intervention effects.

## Supplementary output numbering

The main figure and table numbers match the manuscript. Use this crosswalk for the supplement; figure source-data filenames use the same identifier as the generated figure.

| Manuscript number | Figure file prefix | Table file prefix |
| --- | --- | --- |
| 1 | SuppFig1 | SuppTable1 |
| 2 | SuppFig6 | SuppTable2 |
| 3 | SuppFig5 | SuppTable4 |
| 4 | SuppFig2 | SuppTable3 |
| 5 | SuppFig3 | SuppTable9 |
| 6 | SuppFig4 | SuppTable5 |
| 7 | SuppFig9 | SuppTable10 |
| 8 | SuppFig7 | SuppTable7 |
| 9 | SuppFig8 | SuppTable8 |
| 10 | — | SuppTable6 |
| 11 | — | SuppTable6b |
