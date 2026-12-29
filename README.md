# موعد | Mawid

لوحة عربية وإنجليزية ترتب مواعيد العيادة حسب احتمال غياب المريض، عشان يعرف الفريق بمين يبدأ في التذكير.

A bilingual Streamlit dashboard that ranks clinic appointments by no-show risk, so staff know whom to remind first.

**[جرّب التطبيق | Open the live demo](https://mawid-clinic.streamlit.app/)**

> **نموذج تجريبي ببيانات غير حقيقية، ولا يمثل إحصاءات فعلية عن السعودية.**
> **Demo with synthetic data. It does not represent real statistics about Saudi Arabia.**

![لوحة موعد | Mawid dashboard](docs/screenshot.jpg)

## Features

- Year calendar showing the no-show rate of every working day, with Ramadan outlined
- Sunday to Thursday calendar, Ramadan hours and approximate 2025 public holidays
- No-show rates by month, weekday and waiting time
- Daily reminder list with the main reasons behind each risk score
- Precision and recall based on how many patients the team can contact

## Run it

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

Tests:

```powershell
.venv\Scripts\python -m pip install pytest
.venv\Scripts\python -m pytest
```

## How it works

| File | Purpose |
|---|---|
| `data.py` | Generates the synthetic appointments |
| `model.py` | Features, time-based split, logistic regression, explanations |
| `app.py` | The dashboard |
| `test_project.py` | Tests for the data, model and app |

- The model trains on earlier dates and is tested on later ones.
- Patient history only uses visits that took place before the booking date, which avoids leakage.
- City is a filter only and is not used in the prediction.

## Limits

- The model learns patterns that were written into the generator. Its scores say nothing about real clinics.
- Age and distance affect the score and need a fairness review before real use.
- It supports scheduling only. It must not be used to cancel visits, refuse patients or make medical decisions.
- Real use needs the clinic's own data and approval, suitable hosting and a review of Saudi data protection (PDPL) requirements.
