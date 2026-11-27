# Analysis inputs

## CHARLS

Obtain the China Health and Retirement Longitudinal Study wave files through the [CHARLS data portal](https://charls.pku.edu.cn/en/) and Harmonized CHARLS version D through the [Gateway to Global Aging Data](https://g2aging.org/). Access is subject to the providers' terms. Place the Stata modules below under the directory passed to `--data-dir`. Preserve case in filenames. The label `CHARLS2026` denotes the directory for the sixth-wave release, which contains interviews from 2021–2023.

| Directory under the input root | Required .dta files |
| --- | --- |
| CHARLS_harmonized | H_CHARLS_D_Data.dta |
| CHARLS2011/raw_dta | health_status_and_functioning.dta |
| CHARLS2013/raw_dta and CHARLS2015/raw_dta | Health_Status_and_Functioning.dta in each |
| CHARLS2018/raw_dta | Cognition.dta |
| CHARLS2020/raw_dta | Health_Status_and_Functioning.dta, Demographic_Background.dta, Weights.dta, Sample_Infor.dta |
| CHARLS2026/raw_dta/2021, /2022 and /2023 | Cognition_Depression.dta, Demographics.dta and Health_Status_and_Functioning.dta in each year |
| CHARLS2026/raw_dta/2023 | Also Sample_Infor.dta and Weights.dta |

The entry point reads the Stata modules and constructs one row per respondent ID and wave. It selects the sixth-wave interview year using `res_wave`. CES-D items are `dc009–dc018` in waves 1–4, `dc016–dc025` in wave 5 and `dc051–dc060` in wave 6. Items range from 1 to 4. Items 5 and 8 are reverse-scored and the sum is scaled to ten items when at least eight are observed. The resulting score ranges from 0 to 30. The analysis includes respondents aged 45 or older with recorded sex and score. Cross-sectional weights are `r{wave}wtresp`, `INDV_weight_ad2` and `INDV_weight_post2` for waves 1–4, 5 and 6, respectively. Exact field selections, coding of diagnoses, interview times and mortality are in [lib_panel.py](../src/lib_panel.py).

## Population

The included `wpp2024/china_YYYY.csv` files contain China's population by age and sex for 2011–2050 from [United Nations World Population Prospects 2024](https://population.un.org/wpp/), using the medium projection. The annual CSVs were obtained via [PopulationPyramid.net](https://www.populationpyramid.net/china/). Each annual file has one row per five-year age group and an open-ended 100+ group. Columns are `Age`, `M` and `F`; counts are persons. The model uses ages 40–44 for entrants and combines ages 85 and older. These files are read from the repository independently of the survey input directory.
