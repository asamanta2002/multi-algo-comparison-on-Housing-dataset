# California Housing Price Prediction

A regression project that predicts **median house value** for California census districts using the classic California Housing dataset. It compares three models with 10-fold cross-validation on a stratified train/test split.

## What the notebook does

1. Loads `housing.csv`
2. Creates an income category and makes a **stratified 80/20 train/test split** (`StratifiedShuffleSplit`, `random_state=42`)
3. Separates features and target (`median_house_value`)
4. Builds a preprocessing pipeline
   - Numerical columns: median imputation, then `StandardScaler`
   - Categorical column (`ocean_proximity`): `OneHotEncoder`
5. Compares **Linear Regression**, **Decision Tree** and **Random Forest** using 10-fold cross-validation (RMSE, MAE, R², fit time, and an overfitting-gap check)
6. Plots the comparison

## Results (10-fold CV on the training set)

| Model | CV RMSE | CV MAE | CV R² |
|---|---|---|---|
| Random Forest | ~49,432 | ~32,189 | 0.817 |
| Decision Tree | ~69,081 | ~43,668 | 0.643 |
| Linear Regression | ~69,204 | ~49,966 | 0.641 |

Random Forest performs best. The Decision Tree fits the training data perfectly (train RMSE ≈ 0) but generalises much worse, which is clear overfitting. The held-out test set has not been used yet.

## Project structure

```
.
├── project_housing.ipynb
├── requirements.txt
├── LICENSE
└── README.md
```

## Getting started

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/housing-price-prediction.git
cd housing-price-prediction

# 2. (Optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the dataset into the project folder
curl -L -o housing.csv https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv

# 5. Run the notebook
jupyter notebook project_housing.ipynb
```

## Dataset

California Housing (1990 US census), as distributed with Aurélien Géron's *Hands-On Machine Learning* repository. It has 20,640 rows and 10 columns: location, housing age, rooms, bedrooms, population, households, median income, median house value (target) and `ocean_proximity`.

## Possible next steps

- Hyperparameter tuning (`GridSearchCV` / `RandomizedSearchCV`)
- Evaluate the final model on the held-out test set
- Feature engineering (rooms per household, bedrooms per room, etc.)
- Save the trained pipeline with `joblib`

## License

MIT, see [LICENSE](LICENSE).
