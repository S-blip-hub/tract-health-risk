# Health risk score for US census tracts

Which neighbourhoods face the highest health risk, and what sets them apart? This project scores **72,411 census tracts, home to 323 million people**, from public social and healthcare data. It then checks the score against something the score was not built to flatter: how long people in each tract really live.

## Result

If a health programme can visit only the riskiest 20% of tracts, this score takes it to **68% of the shortest-lived areas**. CDC's own Social Vulnerability Index takes it to 46%.

![Share of the shortest-lived tracts reached, by share of tracts visited](figures/reach.png)

People in the highest-risk tenth of tracts live 72.2 years on average, against 83.0 years in the lowest-risk tenth.

![Life expectancy falls steadily as the risk score rises](figures/life_by_risk.png)

## Where it comes from

The theme is the one set in IIT Kharagpur's General Championship Data Analytics event in 2023-24: score risk from census-tract data on health and social conditions. This is my own work on that theme, done in December 2026 with public CDC files. It does not use the event's dataset or any hall's submission.

## How it was tested

Tracts in the same county resemble each other, so a random split would let the model peek. Each of the five test rounds holds out whole counties instead. 67,148 tracts in 3,108 counties have a life expectancy to test against.

| Method | R² | Average error | Rank correlation |
|---|---|---|---|
| Same guess for everyone | 0.00 | 3.16 years | |
| CDC vulnerability index alone | 0.28 | 2.62 years | 0.54 |
| Linear model | 0.56 | 2.02 years | 0.75 |
| Gradient boosting, social data only | 0.58 | 1.98 years | 0.76 |
| **Gradient boosting, social and care data** | **0.61** | **1.91 years** | **0.78** |

The life expectancy figures have a typical error of 1.7 years themselves, so an average miss of 1.9 years leaves limited room to improve.

## What drives the score

Smoking matters most by a wide margin. Income, disability and short sleep follow. Areas where many people speak limited English live longer than their poverty suggests, a pattern health researchers have also reported.

![Smoking is the measure the model relies on most](figures/drivers.png)

## Five kinds of neighbourhood

K-means on seven principal components, which keep 80% of the variation. The names are mine.

| Group | Tracts | People | Average risk | Life expectancy | What stands out |
|---|---|---|---|---|---|
| Deep poverty | 7,977 | 27 m | 90 | 73.1 | Short sleep, poverty, unemployment, little exercise |
| Small-town and rural | 25,398 | 111 m | 64 | 77.2 | Mobile homes, disability, smoking, fewer mammograms |
| Group housing | 1,578 | 7 m | 61 | 77.4 | Dormitories, barracks and prisons, few children |
| Crowded, limited English | 8,077 | 40 m | 57 | 77.9 | Crowded homes, less schooling, fewer cancer screenings |
| Better off | 29,381 | 138 m | 25 | 80.9 | Dental visits, exercise, higher income, little smoking |

Three groups separate slightly better by silhouette score (0.26 against 0.22), but five were kept because they lead to different actions. DBSCAN marks 0.9% of tracts as unusual.

## Limits

- The score describes places, not people. It must not be used to judge an individual.
- CDC's healthcare figures are model estimates, not counts. Part of what they add may come from the population data CDC used to make them.
- Life expectancy covers 2010-2015 and the social data 2014-2018, so the score describes the late 2010s.
- The links are associations. The model does not show that changing one measure would lengthen lives.

## Run it

```bash
pip install -r requirements.txt
python risk_score.py      # downloads the CDC files, about 5 minutes
python plot.py
python -m pytest -q       # 4 tests on made-up data, no download
```

Or [open it in Colab](https://colab.research.google.com/github/S-blip-hub/tract-health-risk/blob/main/run_on_colab.ipynb). Every number above is in [`results/results.json`](results/results.json).

## Data

[CDC/ATSDR Social Vulnerability Index 2018](https://www.atsdr.cdc.gov/place-health/php/svi/), [CDC PLACES 2022 release](https://www.cdc.gov/places/) and [USALEEP life expectancy 2010-2015](https://www.cdc.gov/nchs/nvss/usaleep/usaleep.html).
