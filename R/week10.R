# Script Settings and Resources
setwd(dirname(rstudioapi::getActiveDocumentContext()$path))
# install.packages("haven")
library(haven)
library(tidyverse)
library(caret)
library(xgboost)

# Data Import and Cleaning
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
ggplot(gss_tbl, aes(x = mosthrs)) +
  geom_histogram(bins = 30) +
  labs(
    title = "The Univariate Distribution of Work Hours",
    x = "Work Hours",
    y = "Count"
  )

# Analysis
set.seed(12)
train_index <- createDataPartition(gss_tbl$mosthrs, p = .75, list = FALSE)
train_tbl <- gss_tbl[train_index, ]
test_tbl <- gss_tbl[-train_index, ]

cv_control <- trainControl(
  method = "cv",
  number = 10,
  verboseIter = TRUE
)

tune_grid_elasticnet <- expand.grid(
  alpha = c(0, 1),
  lambda = seq(.001, .1, length.out = 10)
)

tune_grid_random_forest <- expand.grid(
  mtry = c(5, 10, 15),
  splitrule = "variance",
  min.node.size = c(5, 10)
)

tune_grid_eXtreme_Gradient_Boosting <- expand.grid(
  nrounds = c(50, 150),
  max_depth = c(3, 6),
  eta = c(0.05, 0.30),
  gamma = c(0, 1),
  colsample_bytree = 0.8,
  min_child_weight = c(1, 5),
  subsample = 0.8
)

ols_model <- train(
  mosthrs ~ .,
  data = train_tbl,
  method = "lm",
  trControl = cv_control,
  preProcess = c("zv", "medianImpute", "center", "scale"),
  na.action = na.pass
)

elasticnet_model <- train(
  mosthrs ~ .,
  data = train_tbl,
  method = "glmnet",
  trControl = cv_control,
  preProcess = c("zv", "medianImpute", "center", "scale"),
  tuneGrid = tune_grid_elasticnet,
  na.action = na.pass
)

random_forest_model <- train(
  mosthrs ~ .,
  data = train_tbl,
  method = "ranger",
  trControl = cv_control,
  preProcess = c("zv", "medianImpute", "center", "scale"),
  tuneGrid = tune_grid_random_forest,
  na.action = na.pass
)

eXtreme_Gradient_Boosting_model <- train(
  mosthrs ~ .,
  data = train_tbl,
  method = "xgbTree",
  trControl = cv_control,
  tuneGrid = tune_grid_eXtreme_Gradient_Boosting,
  preProcess = c("zv", "medianImpute", "center", "scale"),
  na.action = na.pass
)

resamples <- resamples(list(ols_model, 
                            elasticnet_model, 
                            random_forest_model, 
                            eXtreme_Gradient_Boosting_model))
summary(resamples)

ols_pred <- predict(ols_model, newdata = test_tbl, na.action = na.pass)
elasticnet_pred <- predict(elasticnet_model, newdata = test_tbl, na.action = na.pass)
random_forest_pred <- predict(random_forest_model, newdata = test_tbl, na.action = na.pass)
eXtreme_Gradient_Boosting_pred <- predict(eXtreme_Gradient_Boosting_model, newdata = test_tbl, na.action = na.pass)

ols_holdout_rsq <- cor(ols_pred, test_tbl$mosthrs, use = "complete.obs")^2
elasticnet_holdout_rsq <- cor(elasticnet_pred, test_tbl$mosthrs, use = "complete.obs")^2
random_forest_holdout_rsq <- cor(random_forest_pred, test_tbl$mosthrs, use = "complete.obs")^2
eXtreme_Gradient_Boosting_holdout_rsq <- cor(eXtreme_Gradient_Boosting_pred, test_tbl$mosthrs, use = "complete.obs")^2


# Publication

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
# How did you results change between k-fold CV and holdout CV? Why do you think this happened, specifically?
# Among the four models, which would you choose for a real-life prediction problem, and why? Are there tradeoffs? Write up to a paragraph.