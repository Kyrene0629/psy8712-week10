# Script Settings and Resources
setwd(dirname(rstudioapi::getActiveDocumentContext()$path))
# install.packages("haven")
library(haven)
library(tidyverse)
library(caret)
library(xgboost)

# Data Import and Cleaning
# Since the GSS file is an SPSS .sav file, I use haven::read_sav() to read the SPSS file, keep the labels, and assign the result to gss_tbl.
# I then use as_tibble() to show a more organized and clean tibble output.
# I then convert all labelled variables into factors, preparing these variables for modeling.
# I only keep the rows where there is a outcome variable. Remove the ones that have outcome variable missing.
# I remove the other variables referencing hours per week (HRS1 and HRS2), following the assignment instruction
# I retain only variables with less than 75% missingness, so there would be less noise and a more stable model fitting.
# Lastly, I use where() so the selection is based on a rule applied across all columns rather than naming columns one by one.
gss_tbl <- haven::read_sav("../data/GSS2016.sav") %>%
  as_tibble() %>%
  mutate(across(
      .cols = where(haven::is.labelled),
      .fns = ~ haven::as_factor(.)
    )
  ) %>%
  mutate(mosthrs = as.numeric(as.character(mosthrs))
  ) %>%
  filter(!is.na(mosthrs)) %>%
  select(-hrs1, -hrs2) %>%
  select(where(~ mean(is.na(.)) < .75)
  )


# Visualization
# I use ggplot() to create a histogram of mosthrs with 30 bins to make a pretty graph. 
# The histogram can show the univariate distribution of the work hours more straightforward.
# I then add labels and titles to increase readability.
# save it to the figs subfolder
ggplot(gss_tbl, aes(x = mosthrs)) +
  geom_histogram(bins = 30) +
  labs(
    title = "The Univariate Distribution of Work Hours",
    x = "Work Hours",
    y = "Count"
  )

ggsave("../figs/mosthrs_histogram.png", width = 8, height = 6, dpi = 300)

# Analysis
# I set the seed to 12 so other people can yield the same results for reproducibility.
# I use createDataPartition() to split the data into train and test rows based on the outcome distirbution to make sure both sets have similar outcome structure, keep 75% of the data for training.
# Then, I use the training indices to subset rows, and keep the rest 25% for test. Then, we can check the out-of-sample performance later.
# I use 10 fold cross validation, so it creates a more stable estimate of the model performance
# I create tune grid for elastic net, random forest, and eXtreme Gradient Boosting separately.
# I fit the OLS model, elastic net model, random forest model, and eXtreme Gradient Boosting model, with missing predictors can be handled with median imputation
set.seed(12)
train_index <- createDataPartition(gss_tbl$mosthrs, p = .75, list = FALSE)
train_tbl <- gss_tbl[train_index, ]
test_tbl <- gss_tbl[-train_index, ]

cv_control <- trainControl(
  method = "cv",
  number = 10,
  verboseIter = TRUE # show the training log when the model is running
)

tune_grid_elasticnet <- expand.grid(
  alpha = c(0, 0.5, 1), # compare ridge and lasso
  lambda = seq(.001, .1, length.out = 10) # put the penality values and use lambda to control penalty strength
)

tune_grid_random_forest <- expand.grid( 
  mtry = c(23, 50, 100), # set the number of predictors that need to be sampled at each split.
  splitrule = "variance", # this is the regression split rule for ranger
  min.node.size = c(5, 10) # set the minimum node sizes.
)

tune_grid_eXtreme_Gradient_Boosting <- expand.grid(
  nrounds = c(50, 150, 300), # number of boosting rounds
  max_depth = c(3, 6), # set minimum and maximum depth tree depth
  eta = c(0.01, 0.05, 0.30), # set small and large learning rate
  gamma = c(0, 1), # regularization, set the minimum loss reduction for splittting
  colsample_bytree = 0.8, # use 80% of columns per tree
  min_child_weight = c(1, 5), # control minimum weight in child nodes
  subsample = 0.8 # use 80% of rows per boosting iteration
)

ols_model <- train(
  mosthrs ~ ., # outcome variable
  data = train_tbl, # training set
  method = "lm", # specify it is OSL
  trControl = cv_control, # use 10-fold cross-validation
  preProcess = c("zv", "medianImpute", "center", "scale"), # use "zv" to remove zero-variance predictors, use median imputation to impute any remaining missing values, use center and scale to standardize predictors
  na.action = na.pass # na.pass returns the object unchanged, allowing NA values to be passed through to the next stage of a calculation or model fitting
)

elasticnet_model <- train(
  mosthrs ~ ., # outcome variable
  data = train_tbl, # training set
  method = "glmnet", # glmnet is appropriate for regularized linear models and can reduce overfitting
  trControl = cv_control, # use 10-fold cross-validation
  preProcess = c("zv", "medianImpute", "center", "scale"), # use "zv" to remove zero-variance predictors, use median imputation to impute any remaining missing values, use center and scale to standardize predictors
  tuneGrid = tune_grid_elasticnet,
  na.action = na.pass # na.pass returns the object unchanged, allowing NA values to be passed through to the next stage of a calculation or model fitting
)

random_forest_model <- train(
  mosthrs ~ ., # outcome variable
  data = train_tbl, # training set
  method = "ranger", # random forest via ranger
  trControl = cv_control, # use 10-fold cross-validation
  preProcess = c("zv", "medianImpute", "center", "scale"), # use "zv" to remove zero-variance predictors, use median imputation to impute any remaining missing values, use center and scale to standardize predictors
  tuneGrid = tune_grid_random_forest, # use the random forest hyperparameter
  na.action = na.pass # na.pass returns the object unchanged, allowing NA values to be passed through to the next stage of a calculation or model fitting
)

eXtreme_Gradient_Boosting_model <- train(
  mosthrs ~ ., # outcome variable
  data = train_tbl, # training set
  method = "xgbTree", # Extreme Gradient Boosting in caret
  trControl = cv_control, # use 10-fold cross-validation
  tuneGrid = tune_grid_eXtreme_Gradient_Boosting, # use the Extreme Gradient Boosting hyperparameter
  preProcess = c("zv", "medianImpute", "center", "scale"), # use "zv" to remove zero-variance predictors, use median imputation to impute any remaining missing values, use center and scale to standardize predictors
  na.action = na.pass # na.pass returns the object unchanged, allowing NA values to be passed through to the next stage of a calculation or model fitting
)

# I put all resampling results into one object, so it will be easier to compare cross-validated performance across models.
# Then, show summary statistics from the cross-validation results
resamples <- resamples(list(ols_model, 
                            elasticnet_model, 
                            random_forest_model, 
                            eXtreme_Gradient_Boosting_model))
summary(resamples)

# I create predictions on the holdout test set for each model, so I can see the out-of-sample performance
ols_pred <- predict(ols_model, newdata = test_tbl, na.action = na.pass)
elasticnet_pred <- predict(elasticnet_model, newdata = test_tbl, na.action = na.pass)
random_forest_pred <- predict(random_forest_model, newdata = test_tbl, na.action = na.pass)
eXtreme_Gradient_Boosting_pred <- predict(eXtreme_Gradient_Boosting_model, newdata = test_tbl, na.action = na.pass)

# Then, I compute holdout R-squared for each model by only use the complete cases
ols_holdout_rsq <- cor(ols_pred, test_tbl$mosthrs, use = "complete.obs")^2
elasticnet_holdout_rsq <- cor(elasticnet_pred, test_tbl$mosthrs, use = "complete.obs")^2
random_forest_holdout_rsq <- cor(random_forest_pred, test_tbl$mosthrs, use = "complete.obs")^2
eXtreme_Gradient_Boosting_holdout_rsq <- cor(eXtreme_Gradient_Boosting_pred, test_tbl$mosthrs, use = "complete.obs")^2


# Publication
# I put the models into a list, so it will be easier later to build the result table later.
# I build a summary table that uses the actual model names as the labels and has each model's cross-validated and holdout R-squared
# I extract the summary from the train models and get the cross validated statistics from caret
# For the actual publication output, I round the numbers to two decimals, remove leading zeros
# Print the output in console to double check
# save it in the out folder for better organization
model_list <- list(
  "OLS regression" = ols_model,
  "Elastic net" = elasticnet_model,
  "Random forest" = random_forest_model,
  "eXtreme Gradient Boosting" = eXtreme_Gradient_Boosting_model
)

table1_tbl <- tibble(
  algo = names(model_list),
  cv_rsq = sapply(
    model_list,
    function(model_i) {
      getTrainPerf(model_i)$TrainRsquared
    }
  ),
  ho_rsq = c(
    ols_holdout_rsq,
    elasticnet_holdout_rsq,
    random_forest_holdout_rsq,
    eXtreme_Gradient_Boosting_holdout_rsq
  )
) %>%
  mutate(
    cv_rsq = round(cv_rsq, 2),
    ho_rsq = round(ho_rsq, 2),
    cv_rsq = format(cv_rsq, nsmall = 2),
    ho_rsq = format(ho_rsq, nsmall = 2),
    cv_rsq = sub("^0", "", cv_rsq),
    ho_rsq = sub("^0", "", ho_rsq)
  )

table1_tbl

write_csv(table1_tbl, "../out/table1.csv")

# How did your results change between models? Why do you think this happened, specifically?
# Important: I use xgbTree instead of xgbLinear because the dataset is more complicated and has nonlinear effects and potential interactions among predictors. Therefore, linear model with regularization might not capture the data structure well.
# The eXtreme Gradient Boosting model performs the best, followed by the elastic net model, then the random forest model, but OLS regression performs the worst. 
# This pattern suggests that a simple linear model is not able to capture the structure in the data well. 
# Additionally, the large improvement from OLS to elastic net suggests that regularization helps by reducing overfitting and handling potential multicollinearity more effectively. 
# Since the eXtreme Gradient Boosting model outperforms all other models, the results also show that the relationship between the predictors and work hours is likely not to be linear and may have more complex nonlinear patterns or interactions. 
# Also, it uses more tuned hyperparameters, which explains more in-sample variance.

# How did you results change between k-fold CV and holdout CV? Why do you think this happened, specifically?
# For all models, k-fold CV R-squared is slightly higher than holdout R-squared. This is expected because k-fold CV averages model performance across multiple training-validation splits, producing a more stable estimate. 
# On the other hand, holdout CV depends on one specific test split, so it is more sensitive to sampling variability. 
# The slightly lower holdout values reflects that model performance can change depending on the specific cases in the test dataset.
# eXtreme Gradient Boosting has the highest crposs-validated and holdout CV R-squared, and the increase is by 0.07, which reflects some optimism in its CV performance.

# Among the four models, which would you choose for a real-life prediction problem, and why? Are there tradeoffs? Write up to a paragraph.
# I would choose the eXtreme Gradient Boosting model because it has the highest holdout R-squared, so it is the best model to choose for predicting outcomes in new data. 
# In a real-world prediction problem, out-of-sample performance is especially important because practitioners usually care most about prediction accuracy on new data. 
# However, the tradeoff is that eXtreme Gradient Boosting is the most complex and least interpretable compared to the rest three models. 
# If interpretability is more important than maximizing predictive accuracy, elastic net would also be reasonable to choose as well because it has the second strong holdout CV and is easier to interpret than eXtreme Gradient Boosting. 
# The best choice depends on whether the priority is prediction accuracy or model interpretability. If practitioners care about prediction accuracy, they should choose eXtreme Gradient Boosting. If they care about model interpretability, they should choose elastic net. 