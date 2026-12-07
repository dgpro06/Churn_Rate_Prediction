# CSE440 · Customer Churn Prediction

Predicts which e-commerce customers are likely to churn (stop buying) using supervised classification,
and serves the predictions through a small FastAPI demo with a web form.

> Work in progress. The full README, with screenshots, comes in Phase 7 (see [PLAN.md](PLAN.md)).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

Download **`E Commerce Dataset.xlsx`** from Kaggle
([Ecommerce Customer Churn Analysis and Prediction](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction))
and put it at `data/raw/E Commerce Dataset.xlsx`. It isn't committed to Git because of its licence.

Check that it loads:

```bash
python -m src.data
```
