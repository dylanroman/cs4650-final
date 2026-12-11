# House Prices: Advanced Regression Techniques

CS 4650 Final Project · Dylan Roman, Michelle Lee, Janine Bokingkito

We predict the sale prices of homes in Ames, Iowa for Kaggle's
[House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
competition, using XGBoost regression models built on a scikit-learn preprocessing pipeline.

## Results

| Model | Kaggle score (log RMSE) | Validation log RMSE | Validation MAE | Validation R² |
|---|---|---|---|---|
| Baseline XGBoost | 0.14779 | 0.1478 | $16,905 | 0.906 |
| Improved XGBoost | **0.13363** | **0.1303** | **$15,183** | **0.911** |

Lower is better for every column except R². The improved model lowered the Kaggle score by about **9.6%**.

The biggest improvement came from training on `log1p(SalePrice)` instead of raw prices. Kaggle scores submissions on log prices, so this lines the model up with how it is graded.

## Approach

**Preprocessing** (shared by both models)
- Dropped `Alley`, `PoolQC` and `MasVnrType`, which have a large share of missing values
- Numeric columns: missing values filled with the median, then standardized with `StandardScaler`
- Categorical columns: missing values filled with the most frequent value, then one-hot encoded
- All steps are combined in a scikit-learn `Pipeline`, so training, validation and test data are transformed the same way
- 80/20 train/validation split with `random_state=42`

**Baseline model:** `XGBRegressor` with 100 trees, learning rate 0.1 and max depth 6, trained on raw sale prices.

**Improved model:** `XGBRegressor` with 1,500 trees, learning rate 0.03, max depth 3, `subsample=0.8` and `colsample_bytree=0.8`. It is trained on `log1p(SalePrice)`, and its predictions are converted back to dollars with `expm1`.

## Visualizations

All figures are in [`figures/`](figures) and are generated at the end of the notebook.

| Figure | What it shows |
|---|---|
| ![](figures/fig1_target_distribution.png) | **Sale prices before and after the log transform.** Skew drops from 1.88 to 0.12. |
| ![](figures/fig2_model_comparison.png) | **Baseline vs. improved validation error.** Log RMSE improves 11.8% and MAE improves 10.2%. |
| ![](figures/fig3_predicted_vs_actual.png) | **Predicted vs. actual prices.** Both models have R² above 0.90 and struggle most with very cheap and very expensive homes. |
| ![](figures/fig4_residuals.png) | **Errors of the improved model.** 73% of validation homes are predicted within ±10% of their actual price. |
| ![](figures/fig5_feature_importance.png) | **Top 15 features.** `OverallQual` (38.7%) and `GrLivArea` (18.1%) make up more than half of the total gain. |
| ![](figures/fig6_learning_curve.png) | **Learning curve.** Validation error is lowest at about 520 trees (0.1287) and stays flat after that. |

## Repository structure

```
cs4650-final/
├── notebooks/
│   └── 01-submission.ipynb      # full pipeline: preprocessing, both models, submissions, figures
├── figures/                     # generated figures + model_comparison_table.csv
├── submission.csv               # baseline model predictions (Kaggle 0.14779)
├── improved_submission.csv      # improved model predictions (Kaggle 0.13363)
├── requirements.txt
├── environment.yml
└── data/                        # Kaggle data goes here (not committed, see below)
```

## How to run

### 1. Get the code

```bash
git clone https://github.com/dylanroman/cs4650-final.git
cd cs4650-final
```

### 2. Set up the environment

Use **either** conda:

```bash
conda env create -f environment.yml
conda activate cs4650-final
```

**or** a regular Python virtual environment:

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt matplotlib
```

### 3. Get the data

The Kaggle data isn't committed to the repo. Download it one of these two ways:

- **Manually:** download `train.csv` and `test.csv` from the
  [competition's Data page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)
  and put them in a `data/` folder in the project root.
- **With kagglehub:** set `download = True` in the second cell of the notebook. This requires a Kaggle API token and accepting the competition rules.

### 4. Run the notebook

Open `notebooks/01-submission.ipynb` in VS Code or Jupyter, select the environment from step 2 as the kernel, and click **Run All**. The notebook:

1. Trains the baseline and improved models and prints their validation scores
2. Writes `submission.csv` and `improved_submission.csv` to the project root
3. Generates all figures in `figures/`

The improved model uses random subsampling, so its predictions can vary slightly between machines and library versions, even with a fixed seed.

## Limitations and future work

- Only XGBoost models were tested. Other models (e.g. LightGBM, ridge regression) and ensembles could do better.
- Columns with many missing values were dropped instead of checking whether "missing" carries meaning (for example, "no pool").
- Little feature engineering was done, such as total square footage or house age at the time of sale.
- The learning curve shows that validation error stops improving after about 500 trees, so early stopping could cut training time without hurting accuracy.
- Both models have the largest errors on very cheap and very expensive homes, which are rare in the training data.
