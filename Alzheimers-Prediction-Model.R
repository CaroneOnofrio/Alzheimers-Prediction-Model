# Load necessary libraries
library(caret)
library(class)
library(neuralnet)
require('Metrics')
library(ggplot2)
library(randomForest)
library(C50)
library(pROC)
library(forcats)

# Load dataset
data <- read.csv("alzheimers_prediction_dataset.csv", stringsAsFactors = FALSE)
data <- data[,-1] # Remove index column

# Preprocessing: Encoding categorical variables
data$Alzheimer.s.Diagnosis <- ifelse(data$Alzheimer.s.Diagnosis == "Yes", 1, 0)
data$Gender <- ifelse(data$Gender == "Male", 1, 0)
data$Diabetes <- ifelse(data$Diabetes == "Yes", 1, 0)
data$Hypertension <- ifelse(data$Hypertension == "Yes", 1, 0)
data$Cholesterol.Level <- ifelse(data$Cholesterol.Level == "Normal", 1, 0)
data$Family.History.of.Alzheimer.s <- ifelse(data$Family.History.of.Alzheimer.s == "Yes", 1, 0)
data$Genetic.Risk.Factor..APOE.ε4.allele. <- ifelse(data$Genetic.Risk.Factor..APOE.ε4.allele. == "Yes", 1, 0)
data$Urban.vs.Rural.Living <- ifelse(data$Urban.vs.Rural.Living == "Urban", 1, 0)
data$Physical.Activity.Level <- ifelse(data$Physical.Activity.Level == "Medium", 1, ifelse(data$Physical.Activity.Level == "Low", 0, 2))
data$Smoking.Status <- ifelse(data$Smoking.Status == "Never", 1, ifelse(data$Smoking.Status == "Former", 0, 2))
data$Alcohol.Consumption <- ifelse(data$Alcohol.Consumption == "Never", 1, ifelse(data$Alcohol.Consumption == "Regularly", 0, 2))
data$Depression.Level <- ifelse(data$Depression.Level == "Low", 1, ifelse(data$Depression.Level == "Medium", 0, 2))
data$Sleep.Quality <- ifelse(data$Sleep.Quality == "Poor", 1, ifelse(data$Sleep.Quality == "Good", 0, 2))
data$Dietary.Habits <- ifelse(data$Dietary.Habits == "Healthy", 1, ifelse(data$Dietary.Habits == "Average", 0, 2))
data$Air.Pollution.Exposure <- ifelse(data$Air.Pollution.Exposure == "Low", 1, ifelse(data$Air.Pollution.Exposure == "Medium", 0, 2))
data$Employment.Status <- ifelse(data$Employment.Status == "Retired", 1, ifelse(data$Marital.Status == "Employed", 0, 2))
data$Marital.Status <- ifelse(data$Marital.Status == "Single", 1, ifelse(data$Employment.Status == "Married", 0, 2))
data$Social.Engagement.Level <- ifelse(data$Social.Engagement.Level == "Low", 1, ifelse(data$Social.Engagement.Level == "Medium", 0, 2))
data$Income.Level <- ifelse(data$Income.Level == "Low", 1, ifelse(data$Income.Level == "Medium", 0, 2))
data$Stress.Levels <- ifelse(data$Stress.Levels == "Low", 1, ifelse(data$Stress.Levels == "Medium", 0, 2))

# Normalization function
normalize <- function(x) {
  return ((x - min(x)) / (max(x) - min(x)))
}

normalized_data <- as.data.frame(lapply(data, normalize))
normalized_data <- normalized_data[251:1000,]
n_samples <- dim(normalized_data)[1]

# Pie chart: Diagnosis distribution
table(normalized_data$Alzheimer.s.Diagnosis)
values <- c(rep(1, 429), rep(1, 321))
labels <- c(rep("Diseased", 429), rep("Healthy", 321))
pie_chart_df <- data.frame(values, labels)
ggplot(pie_chart_df, aes(x=" ", y=values, fill=labels)) +
  geom_bar(stat="identity", width=100) +
  coord_polar("y", start=0) +
  theme_void() + 
  scale_fill_brewer(palette="Paired")

# 5-Fold Cross Validation: Artificial Neural Network (ANN)
Accuracy_ANN <- matrix(nrow = 1, ncol = 50)
Sensitivity_ANN <- matrix(nrow = 1, ncol = 50)
Specificity_ANN <- matrix(nrow = 1, ncol = 50)

for(i in 1:10){
  set.seed(i)
  indices_matrix <- matrix(sample(n_samples, replace = F), nrow = n_samples)
  for(j in 1:5){
    test_indices <- indices_matrix[((j-1)*n_samples/5 + 1):(j*n_samples/5), ]
    training_indices <- indices_matrix[-( ((j-1)*n_samples/5 + 1):(j*n_samples/5) ), ]
    
    test_data <- normalized_data[test_indices,]
    train_data <- normalized_data[training_indices,]
    
    nn <- neuralnet(Alzheimer.s.Diagnosis ~ ., data = train_data, hidden=c(2,1), act.fct='logistic', 
                    linear.output=FALSE, learningrate = 0.01, stepmax = 1e8, algorithm = "backprop", threshold=0.05)
    nn_results <- compute(nn, test_data)
    predictions <- ifelse(nn_results$net.result > 0.65, 1, 0)
    
    s <- 5*(i-1) + j
    Accuracy_ANN[,s] <- accuracy(test_data$Alzheimer.s.Diagnosis, predictions)
    Sensitivity_ANN[,s] <- sensitivity(as.factor(test_data$Alzheimer.s.Diagnosis), as.factor(predictions))
    Specificity_ANN[,s] <- specificity(as.factor(test_data$Alzheimer.s.Diagnosis), as.factor(predictions))
  }
}

# Boxplot ANN
data_plot <- data.frame(
  Metric = c(rep("ANN Accuracy", 50), rep("ANN Sensitivity", 50), rep("ANN Specificity", 50)),
  Values = c(Accuracy_ANN, Sensitivity_ANN, Specificity_ANN)
)
ggplot(data_plot, aes(x=Metric, y=Values)) +
  geom_boxplot(varwidth = TRUE, alpha=0.8, color="black", fill="red")


# 5-Fold Cross Validation: Random Forest (RF)
normalized_data$Alzheimer.s.Diagnosis <- factor(normalized_data$Alzheimer.s.Diagnosis, levels = c("1","0"), labels=c("Healthy","Diseased"))
Accuracy_RF <- matrix(nrow = 1, ncol = 500)
Sensitivity_RF <- matrix(nrow = 1, ncol = 500)
Specificity_RF <- matrix(nrow = 1, ncol = 500)
Importance_matrix <- matrix(nrow = 23, ncol = 500)

for(i in 1:100){
  set.seed(i)
  indices_matrix <- matrix(sample(n_samples, replace = F), nrow = n_samples)
  for(j in 1:5){
    j=1
    test_indices <- indices_matrix[((j-1)*n_samples/5 + 1):(j*n_samples/5), ]
    training_indices <- indices_matrix[-( ((j-1)*n_samples/5 + 1):(j*n_samples/5) ), ]
    
    train_set <- cbind(normalized_data[training_indices, 1:23], normalized_data$Alzheimer.s.Diagnosis[training_indices])
    colnames(train_set)[24] <- "label"
    
    rf_model <- randomForest(train_set$label ~ ., data = train_set, ntree = 500, importance=TRUE)
    predictions <- predict(rf_model, normalized_data[test_indices, 1:23])
    
    s <- 5*(i-1) + j
    Accuracy_RF[,s] <- accuracy(predictions, normalized_data$Alzheimer.s.Diagnosis[test_indices])
    Sensitivity_RF[,s] <- sensitivity(as.factor(predictions), as.factor(normalized_data$Alzheimer.s.Diagnosis[test_indices]))
    Specificity_RF[,s] <- specificity(as.factor(predictions), as.factor(normalized_data$Alzheimer.s.Diagnosis[test_indices]))
    Importance_matrix[,s] <- sort(rf_model$importance[(colnames(normalized_data[,1:23])), 4])
  }
}

# Boxplot Random Forest
library(forcats)
metric_labels <- c(rep("RF Accuracy", 500), rep("RF Sensitivity", 500), rep("RF Specificity", 500))
values <- c(Accuracy_RF, Sensitivity_RF, Specificity_RF)
data_rf <- data.frame(Metric = metric_labels, Values = values)

ggplot(data_rf, aes(x=Metric, y=Values)) +
  geom_boxplot(varwidth = TRUE, alpha=0.8, color="black", fill="blue") + 
  theme_minimal()

# Feature Importance
feature_labels <- c(rep("Age", 500), rep("BMI", 500), rep("Cognitive Test Score", 500), 
                    rep("Education Level", 500), rep("Genetic Risk", 500), 
                    rep("Social Engagement", 500), rep("Physical Activity", 500), 
                    rep("Alcohol Consumption", 500), rep("Smoking Frequency", 500), 
                    rep("Stress Levels", 500))

importance_values <- c(0)
for(i in 23:14){
  importance_values <- append(importance_values, (Importance_matrix[i,]))
}
importance_values <- importance_values[-1]
data_feat <- data.frame(Feature = feature_labels, Values = importance_values)
ordered_feat <- fct_reorder(data_feat$Feature, data_feat$Values, .fun = "median")
data_feat <- cbind(data_feat, ordered_feat)

ggplot(data_feat, aes(x=reorder(ordered_feat, Values), y=Values, fill=ordered_feat)) +
  geom_boxplot(varwidth = TRUE, alpha=0.8) +
  theme(legend.position="none") +
  xlab("Features") + ylab("Importance Score")

# 5-fold Decision Tree
library(C50)
Accuracy_DT <- matrix(nrow = 1, ncol = 500)
Sensitivity_DT <- matrix(nrow = 1, ncol = 500)
Specificity_DT <- matrix(nrow = 1, ncol = 500)

for(i in 1:100){
  set.seed(i)
  index_matrix <- matrix(sample(n_samples, replace = F), nrow = n_samples)
  for(j in 1:5){
    test_idx <- index_matrix[((j-1)*n_samples/5 + 1):(j*n_samples/5), ]
    train_idx <- index_matrix[-(((j-1)*n_samples/5 + 1):(j*n_samples/5)), ]
    
    test_data <- normalized_data[test_idx, 1:23]
    train_data <- normalized_data[train_idx, 1:23]
    test_label <- normalized_data$Alzheimer.s.Diagnosis[test_idx]
    train_label <- normalized_data$Alzheimer.s.Diagnosis[train_idx]
    
    dt_model <- C5.0(train_data, as.factor(train_label))
    predictions <- predict(dt_model, test_data)
    
    s <- 5*(i-1) + j
    Accuracy_DT[,s] <- accuracy(predictions, test_label)
    Sensitivity_DT[,s] <- sensitivity(as.factor(predictions), as.factor(test_label))
    Specificity_DT[,s] <- specificity(as.factor(predictions), as.factor(test_label))
  }
}

# Boxplot Decision Tree
data_dt <- data.frame(
  Metric = c(rep("DT Accuracy", 500), rep("DT Sensitivity", 500), rep("DT Specificity", 500)),
  Values = c(Accuracy_DT, Sensitivity_DT, Specificity_DT)
)
ggplot(data_dt, aes(x=Metric, y=Values)) +
  geom_boxplot(varwidth = TRUE, alpha=0.8, color="black", fill="green") + theme_minimal()

# Comparison Plot
all_data <- data.frame(
  Metric = c(rep("ANN Accuracy", 50), rep("ANN Sensitivity", 50), rep("ANN Specificity", 50),
             rep("DT Accuracy", 500), rep("DT Sensitivity", 500), rep("DT Specificity", 500),
             rep("RF Accuracy", 500), rep("RF Sensitivity", 500), rep("RF Specificity", 500)),
  Values = c(Accuracy_ANN, Sensitivity_ANN, Specificity_ANN, Accuracy_DT, Sensitivity_DT, Specificity_DT, Accuracy_RF, Sensitivity_RF, Specificity_RF),
  Algorithm = c(rep("ANN", 150), rep("Decision Tree", 1500), rep("Random Forest", 1500))
)

ggplot(all_data, aes(x=Metric, y=Values, fill=Algorithm)) + 
  geom_boxplot() +
  facet_wrap(~Algorithm, scale="free") + ylim(0.4, 1) +
  theme(legend.position="none")