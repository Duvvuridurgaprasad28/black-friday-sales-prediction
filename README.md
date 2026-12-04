# Black Friday Sales Prediction

Predicting customer purchase amounts across product categories using statistical hypothesis testing and gradient-boosted decision trees to enable personalized retail offers.

---

## 📌 Problem Statement
ABC Private Limited wants to understand customer purchasing behavior against various high-volume products. Given customer demographics (age, gender, occupation, city tier, marital status, residency duration) and product details, the objective is to build a regression model that accurately predicts the **`Purchase`** amount for specific user-product combinations.

---

## 📊 Dataset Overview
* **Train Set:** `550,068` rows × `12` columns (no duplicate records).
* **Test Set:** `233,599` rows × `11` columns (excludes the target variable `Purchase`).
* **Target Variable:** `Purchase` — monetary transaction value ranging from `12` to `23,961` (Mean: `9,263.97`, Median: `8,047.00`, Std: `5,023.07`).
* **Missing Values:** Present only in secondary/tertiary product classifications (`Product_Category_2`: ~31.5% missing; `Product_Category_3`: ~69.7% missing), representing items without sub-categories.

---

## 🔍 Exploratory Data Analysis & Statistical Findings

### 1. Demographic & Product Insights
* **Gender Split:** Male shoppers (`1`) account for ~**75%** of transactions, while female shoppers (`0`) make up ~**25%** across both train and test splits.
* **Age Distribution:** The **26–35** age bracket (`3`) dominates transaction volume (~**37.4%**), followed by **36–45** (~**20.0%**) and **18–25** (~**18.1%**).
* **Top Revenue Drivers (`Product_Category_1`):**
  * **Category 1** generates the highest total revenue (`~1.91B`) with a high average spend (`13,606.22`).
  * **Category 5** records the highest transaction volume (`150,933` orders) at a moderate average price (`6,240.09`).
  * **Category 10** commands the highest average purchase value (`19,675.57`).

### 2. Hypothesis Testing
* **Occupation vs. Purchase (One-Way ANOVA):** Statistically significant variance across professions ($F = 98.47, p < 0.001$), confirming `Occupation` carries strong predictive signal.
* **Residency Duration vs. Purchase (ANOVA & Spearman):** Despite statistical significance driven by large sample size ($F = 9.38, p < 0.001$), the near-zero Spearman correlation ($\rho = 0.0059$) indicates negligible practical impact on purchase amount.
* **Occupation vs. Marital Status (Chi-Square):** Strong dependency ($\chi^2 = 18710.02, p < 0.001$), showing marital distribution varies substantially across professions.

---

## 🤖 Modeling & Evaluation Results

Models were evaluated using **RMSE** (primary metric), **MAE**, and **$R^2$ Score**.

| Model | MAE | RMSE | $R^2$ Score | Key Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **Linear / Ridge / Lasso** | 3,575.52 | 4,674.39 | 0.1304 | High bias; fails to capture non-linear patterns |
| **Decision Tree** | 2345.67 | 3,307.64 | 0.5646 | Captures non-linear splits; prone to variance |
| **Random Forest** | 2,221.28 | 3,051.65 | 0.6294 | Bagging reduces variance over single tree |
| **Gradient Boosting** | 2,269.28 | 2,996.98 | 0.6425 | Sequential boosting outperforms bagging |
| **XGBoost (Baseline)** | 2,166.42 | 2,899.23 | 0.6655 | Best baseline across all metrics |
| **XGBoost (Tuned/Final)** | — | **2,878.62** | **0.6702** | **Best overall model** |

### Key Modeling Takeaways
* **Non-Linearity Dominates:** Tree-based models ($R^2$: `0.56–0.67`) vastly outperformed linear models ($R^2$: `0.13`), proving that customer spend depends on complex feature interactions rather than linear relationships.
* **Identical Regularized Linear Scores:** Linear, Ridge, and Lasso regression produced identical metrics (`RMSE: 4674.39`), confirming underfitting (high bias) rather than multicollinearity.
* **Boosting Beats Bagging:** Sequential error correction (XGBoost, Gradient Boosting) consistently outperformed parallel tree averaging (Random Forest).

---

## 🛠️ Tech Stack & Setup
* **Language:** Python 3.x
* **Libraries:** `pandas`, `numpy`, `scipy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`, `plotly`

```bash
# Clone the repository and run the notebook
git clone https://github.com
cd black-friday-sales-prediction
jupyter notebook
```
