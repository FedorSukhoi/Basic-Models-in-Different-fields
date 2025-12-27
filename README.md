# Basic Models in Different Fields: an All-Round Dive into Regression and Classification Problems

## Predicting House prices using different Regression models

This subproject started from an article by Codedex on building a Linear Regression Model.
https://www.codedex.io/projects/predict-home-prices-with-python-and-linear-regression

### Model 1: Linear Regression

This model was build based on a guide from Codedex. Very simple, and the results are okay given the small dataset.

![alt text](<House Price Predictor/LinearRegression.png>)

Here, the prices in the dataset are aligned with the predicted price, and there is a clear correlation between Home Price and its size. 

For all the next models I have used a different, larger dataset found on Kaggle, based on real data.

### Model 2: Multiple Linear Regression

All the other models were built using a dataset from Kaggle https://www.kaggle.com/datasets/yasserh/housing-prices-dataset?utm_source=chatgpt.com.

When there are more data available, and different features affect the target metric, you must take into account them all, and that is the benefit of making a Multiple Linear Regression model. In the dataset, there were a lot of features like 'area', 'bedrooms', 'bathrooms', 'stories', 'parking'. They could have been implemented into the model with ease.

![alt text](<House Price Predictor/MultLinRegr.png>)

The mean absolute error for this model came out to be 903273.5. Not great, but given the fact that the price of the houses are mostly in millions of dollars in the dataset, this was not a bad place to start.

Next thing I decided to do is to change yes/no features to 1/0, and get dummies for "furnishingstatus", as there were three options there. I also took the log of prive as y so all houses' prices matter more equally during training. After that, I used Scaler, so that all features are equal. These changes improved the result.

![alt text](<House Price Predictor/MultiLinRegr2.png>)

Pipeline's performance is better by 10%, which is a solid result. However, using Standart Scaler does not take into account the importance of every metric individually.

*OLD MODEL*

**MAE**: 903273.4896051531

**R2**: 0.5244045044601513

*PIPELINE (LOG TARGET)*

**MAE**: 812965.5533151022

**R2**: 0.624371510135953

Features should be scaled, however, for example, the area of the property affects the price more, compared to air conditioning, so next model to build is Ridge Regression.

### Model 3: Ridge Regression

Building a Ridge model is similar to building the previous one. However, alpha needs to be optimized for the best performance of the model.

*PIPELINE (LOG TARGET)*

**MAE**: 798803.193964513

**R2**: 0.6456280493922993

All in all, Ridge finds the balance between fitting the data and staying stable. In this case, the small improvement is achieved, when adjusted well. At this point more math won’t help — better features or better models will, so from that point I'll be moving on from linear models, so the next one is Elastic Net.

### Model 4: Elastic Net Model

Elastic Net combines Ridge and Lasso. It helps answer the question: *“Which features matter, and how strongly — without becoming unstable?”*

Ridge (L2): shrinks coefficients, keeps all features, stabilizes correlated predictors

Lasso (L1): can shrink coefficients to exactly zero, performs feature selection

The best added feature of an Elastic Net is to be able to delete the unwanted columns, so that the model can focus on what really matters.

However, on my case, Lasso added no value, leading to a similar result to Ridge, even with optimized model__alpha and model__l1_ratio.

*Elastic Net*

**MAE**: 799324.7683915405

**R2**: 0.6443277377472452


### Model 5: Random Forest Regressor

Moving on to the first non-linear model. Random Forest can model non-linear relationships, capture interactions automatically, (e.g. area matters more when bathrooms ≥ 2), it handles outliers better, and works well even when relationships are complex. This is exactly what housing prices need, and in this case no scaling is involved too.

The only thing I did which lead to a significant improvement in predictions is optimized all the parameters for the model, and the result was:

*Random Forest Optimized*

**MAE**: 729086.973687262

**R2**: 0.6440842641941138

Random Forest outperformed linear models by capturing non-linear relationships and feature interactions without requiring manual feature engineering. All in all, as the first model's MAE was 900000, through different methods, the result can be improved by up to 20%.

### Model 6: Gradient Boosting

At this point, when building a new model I was expecting an imporvement and got it. However, this wasn't the case with Gradient boosting. At first I had the result of:

GRADIENT BOOSTING (BASELINE)

**MAE**: 791411.4485469675, **R2**: 0.6032421110962038

I was confident that after optimizing the parameters of it, the results would become better, but that was not the case:

GRADIENT BOOSTING (OPTIMIZED)

MAE: 781423.2592470862, R2 : 0.630384552616269

It is evident that Gradient Boosting performs worse, compared to Random Forest. Not by much, but still, the difference is noticeable. The dominant structure in the data is captured by averaging many trees, not by sequential error correction.

*noise > subtle patterns*

*interactions are not very deep*

*variance reduction matters more than bias reduction*

### What models' performance tells me about data

Based on the models up to Random Forests, it becomes evident that linear models, even optimized, perform worse, compared to the simplest non-linear models. Hence, the right thing to do is to compare the performance of Random Forests and Gradient Boosting. 

Gradient Boosting showed worse performance compared to Random Forests, and I wanted to get to the cause. 

First, I have found RF MAE variance: 50970.5261

Then, GB MAE variance: 45406.8066

*Gradient Boosting often produces more consistent global error, even if its average error is worse. RF hits the center of the distribution better*

Although Gradient Boosting showed slightly lower variability in MAE across resampled splits, Random Forest got a lower overall MAE. This shows that Gradient Boosting is consistently wrong, while Random Forest is better at point predictions by better capturing dominant patterns in the data. This reflects a bias–variance tradeoff where Random Forest prioritizes accuracy over stability.

After that, I wanted to calculate noise sensitivity of the models:

- RF importance std: 0.12351162473288214
- GB importance std: 0.11712395033418307

*The difference is not what is learned, but how strongly*

Finally, I plotted the residual behaviour of the two models:
![alt text](<House Price Predictor/ResidualBehaviour.png>)

- RF captures strong signals + noise
- GB smooths aggressively

Smooth ≠ accurate

#### All in all:

**Random Forest**

- Strongly adapts to training data
- Captures dominant patterns very well
- Sensitive to which extreme houses appear in test set
- Can have slightly larger split-to-split MAE swings

But:

- When evaluated on the actual test split
- It predicts closer to true prices on average

**Lower bias, slightly higher sampling sensitivity**

Gradient Boosting

- Learns more cautiously
- Residual correction smooths predictions
- Slightly underfits strong patterns
- More consistent MAE across splits

But:

- Doesn’t hit the true values as closely
- Higher overall MAE

**Lower variance, higher bias**

Final Graph for the models' Permormance:

![alt text](<House Price Predictor/House Prediction Models, Ranked.png>)



## Credit Risk Assessment using Classification Models

### Dummy Predictor

First step in the classifier problem is to establish a baseline with a random predictor. This predictor will have an ROC AUC of 0.5, meaning that it's completely random. It doesn't learn any patterns as well, so if further models perform worse, they are useless. Dummy's results are:

Accuracy: 0.8190885376707073

ROC AUC: 0.5

We established a baseline using a Dummy Classifier that always predicts the majority class. Despite high accuracy, it had zero discriminatory power (ROC AUC = 0.5). All subsequent models will be evaluated relative to this baseline.

### Logistic Regression

Next step in the model development is building simple Logistic Regressions, with and without scaling. Scaling helps take into account binary metrics that could have been left out compared to the big numbers of loan amount or person's age.

Without scaling

- Recall (default): 0.83
- Precision (default): 0.48

With scaling

- Recall (default): 0.97
- Precision (default): 0.51

This shows that scaling helps detect defaulters.

Accuracy:
- 0.80 → 0.82

This is expected because:
- dataset is imbalanced
- accuracy is dominated by non-defaulters
- improvements show up better in ROC AUC & recall

It's also important to look at the importance of different metrics, affecting the predictions:

| Feature                       | Interpretation                     |
| ----------------------------- | ---------------------------------- |
| `loan_grade` (-2.49)          | **Strongest predictor** of default |
| `loan_status` (-0.26)         | Strong signal                      |
| `loan_amnt` (-0.25)           | Large loans increase risk          |
| `loan_percent_income` (+0.14) | Debt burden matters                |
| `loan_int_rate` (+0.07)       | Higher rates → higher risk         |

### Regularized Model

Regularization helps by:

- preventing overconfident coefficients
- improving generalization
- stabilizing predictions
- reducing noise-driven importance

I wanted to train Ridge, Lasso, and Elastic Net (Ridge and Lasso combined)

RIDGE LOGISTIC REGRESSION

ROC AUC: 0.8928954022736467

LASSO LOGISTIC REGRESSION

ROC AUC: 0.8929243209901259

ELASTIC NET LOGISTIC REGRESSION

ROC AUC: 0.892908431585467

The difference were close to unnoticeable, so the next thing to do was to tune parameters using GridSearch:

Best params: {'model__C': 0.01, 'model__l1_ratio': 1}
BEST ELASTIC NET
ROC AUC: 0.8938438408377403

The final Elastic Net model does not achieve a huge improvement, compared to scaled logistic regression. Interestingly, Lasso completely dominates Ridge, indicating that the credit-risk signal is concentrated in a small number of strong features. Many features are redundant or noisy. 

The baseline logistic model was already near-optimal in terms of ROC AUC. However, there is one more important insight. The recall increased from 0.97 to 0.99. Hence, the model is not overfitting, and it also would approve almost no risky loans. It is very conservative. Not bad, but not ideal.

The model is good at separating risk, but the default threshold is aggressive.

### Random Forests

- captures non-linear interactions
- insensitive to feature scaling
- robust to outliers

RANDOM FOREST — BASELINE

ROC AUC: 0.8939080340325626

Baseline performance matches Best Elastic Net's perforamnce, indicating that it is important to capture non-linear interactions. After optimizing with GridSearch, the perforamance improves again by a little bit:

BEST RANDOM FOREST

ROC AUC: 0.8955986666882763

| Model             | ROC AUC    | Recall   |
| ----------------- | ---------- | -------- |
| Logistic (scaled) | 0.8929     | 0.97     |
| Elastic Net       | 0.8938     | 0.99     |
| Random Forest     | **0.8956** | **1.00** |

There is also clear two dominating indicators for the predictions:

| Parameter         | Importance |
| ----------------- | ---------- |
| loan_grade        |**0.575011**|
| loan_int_rate     |**0.323547**|
| loan_status       | 0.021515   |


### Gradient Boosting

Compared to RF:

- builds trees sequentially
- learns on mistakes of previous trees
- usually better calibrated

GRADIENT BOOSTING — BASELINE

ROC AUC: 0.8961829995446097

BEST GRADIENT BOOSTING

ROC AUC: 0.8965299446953381

Performance changes slightly with optimized parameters, while being realistic, and a little better, compared to RF

- loan_grade: 0.991306
- person_income: 0.002869
- loan_percent_income: 0.001459

For the model loan_grade is almost a sole decision-maker. Gradient Boosting is smart enough to say: “Why split on 10 noisy features when one feature already encodes everything?”. This aggressive bet on one feature was not seen in Regression and RF models. 

**GB focuses on the strongest signal**

The ROC AUC when loan_grade is dropped from X stays nearly the same at 0.8883946489569718, proving that there is no data leakage. In this case, GB finds a new strong signal in loan_int_rate:

- loan_int_rate: 0.957212
- person_income: 0.008034
- loan_amnt: 0.007466


### SHAP

Evaluatong model's features. When building GB models, Loan Grade was a strong proxy. Without it, will the performance of the model drop? How drastically? Which parameters will then affect the results?

The performance of the model is not hugely affected by excluding loan_grade from X

ROC AUC: 0.893100525435842

![alt text](<Credit Risk Assessment/feature_importance.png>)

It is clear, however, that if loan_grade is excluded, loan_int_rate becomes a great proxy.

![alt text](<Credit Risk Assessment/loan_int_rate_dependence_plot.png>)

For every individual customer, the interest rate is the main thing affecting the decision. For example, for number 31:

![alt text](<Credit Risk Assessment/n31.png>)

### Conclusion

In conclusion, using this dataset, different models achieve close to identical results in terms of ROC AUC differently. Logistic Regression works fine when scaled, just as optimized GB does. It means that there is a cap for relatively simple models, and all of them get close to it, achieving a high result of ~0.89