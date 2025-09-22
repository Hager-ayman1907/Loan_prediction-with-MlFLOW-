## main.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os, argparse
from imblearn.over_sampling import SMOTE
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn_features.transformers import DataFrameSelector
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score, roc_curve, auc
from sklearn.utils.class_weight import compute_class_weight
import warnings
warnings.filterwarnings('ignore')

## --------------------- Data Preparation ---------------------------- ##

# Read the Dataset
TRAIN_PATH = os.path.join(os.getcwd(), 'credit_train.csv')
df = pd.read_csv(TRAIN_PATH)

# Drop unused columns
df.drop(columns=['Loan ID', 'Customer ID', 'Number of Credit Problems',
                 'Months since last delinquent', 'Bankruptcies', 'Tax Liens'], axis=1, inplace=True)
df.drop_duplicates(inplace=True)
df.rename(columns={"Loan Status": "Loan_Status"}, inplace=True)


# Handle missing values
numerical_cols = df.select_dtypes(include=[np.float64]).columns.tolist()
for col in numerical_cols:
    df[col] = df[col].fillna(df[col].median())

categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Handle outliers
def cap_outliers_iqr(df, feature):
    Q1 = df[feature].quantile(0.25)
    Q3 = df[feature].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df[feature] = np.where(df[feature] < lower_bound, lower_bound,
                     np.where(df[feature] > upper_bound, upper_bound, df[feature]))
    return df
for col in numerical_cols:
    df = cap_outliers_iqr(df, col)


# Features + Target
X = df.drop(columns=['Loan_Status'], axis=1)
y = df['Loan_Status'].map({'Charged Off': 0, 'Fully Paid': 1})


# Train / Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=45, stratify=y)


## --------------------- Data Processing ---------------------------- ##

numerical_cols = X.select_dtypes(include=[np.float64]).columns.tolist()
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
#ready_cols = list(set(X_train.columns.tolist()) - set(numerical_cols) - set(categorical_cols))

# Numerical pipeline
num_pipeline = Pipeline(steps=[
    ('selector', DataFrameSelector(numerical_cols)),
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Categorical pipeline
categorical_pipeline = Pipeline(steps=[
    ('selector', DataFrameSelector(categorical_cols)),
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ohe', OneHotEncoder(drop='first', sparse_output=False))
])

# Combine all
all_pipeline = FeatureUnion(transformer_list=[
    ('numerical', num_pipeline),
    ('categorical', categorical_pipeline)
])

# Apply transformations
X_train_final = all_pipeline.fit_transform(X_train)
X_test_final = all_pipeline.transform(X_test)


## --------------------- Impalancing ---------------------------- ##

# 1. use algorithm without taking the effect of imbalancing

## 2. prepare scale_pos_weight in xgboost
scale = np.bincount(y_train)[0]/np.bincount(y_train)[1]

## 3. Using SMOTE for over sampling
over = SMOTE(sampling_strategy=0.7)
X_train_resmapled, y_train_resampled = over.fit_resample(X_train_final, y_train)


## --------------------- Modeling ---------------------------- ##

def train_model(X_train, y_train, plot_name, n_estimators: int, learning_rate: float, max_depth: int, scale=None):

    mlflow.set_experiment(f'churn-detection_v2')
    with mlflow.start_run() as run:
        mlflow.set_tag('clf', 'xgboost')

        # Try xgboost
        clf = xgb.XGBClassifier(objective='binary:logistic', n_estimators=n_estimators, 
                                learning_rate=learning_rate,
                                max_depth=max_depth, scale_pos_weight=scale)
        clf.fit(X_train, y_train)
        y_pred_test = clf.predict(X_test_final)
        
        ## metrics
        f1_test = f1_score(y_test, y_pred_test)
        acc_test = accuracy_score(y_test, y_pred_test)

        # Log params, metrics, and model 
        mlflow.log_params({'n_estimators': n_estimators, 'learning_rate': learning_rate, 'max_depth': max_depth})
        mlflow.log_metrics({'accuracy': acc_test, 'f1-score': f1_test})
        mlflow.xgboost.log_model(clf, f'{clf.__class__.__name__}-{plot_name}')

        ## Plot the confusion matrix and save it to mlflow
        plt.figure(figsize=(10, 6))
        sns.heatmap(confusion_matrix(y_test, y_pred_test), annot=True, cbar=False, fmt='.2f', cmap='Blues')
        plt.title(f'{plot_name}')
        plt.xticks(ticks=np.arange(2) + 0.5, labels=[False, True])
        plt.yticks(ticks=np.arange(2) + 0.5, labels=[False, True])

        # Save the plot to MLflow
        conf_matrix_fig = plt.gcf()
        mlflow.log_figure(figure=conf_matrix_fig, artifact_file=f'{plot_name}_conf_matrix.png')
        plt.close()


        # Compute ROC curve and AUC
        fpr, tpr, _ = roc_curve(y_test, y_pred_test)
        roc_auc = auc(fpr, tpr)

        # Plot ROC curve and save it to mlflow
        plt.figure()
        plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")

        # Save the plot to MLflow
        roc_fig = plt.gcf()
        mlflow.log_figure(figure=roc_fig, artifact_file=f'{plot_name}_roc_curve.png')
        plt.close()



def main(n_estimators: int, learning_rate: float, max_depth: int):

    # ---------------- Calling the above function -------------------- ##

    ## 1. without considering the imabalancing data
    train_model(X_train=X_train_final, y_train=y_train, plot_name='without-imbalance', 
                n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth, scale=None)

    ## 2. with considering the imabalancing data using class_weights
    train_model(X_train=X_train_final, y_train=y_train, plot_name='with-class-weights', 
                n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth, scale=scale)

    ## 3. with considering the imabalancing data using oversampled data (SMOTE)
    train_model(X_train=X_train_resmapled, y_train=y_train_resampled, plot_name=f'with-SMOTE', 
                n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth, scale=None)



if __name__ == '__main__':
    ## Take input from user via CLI using argparser library
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_estimators', '-n', type=int, default=350)
    parser.add_argument('--learning_rate', '-lr', type=float, default=0.1)
    parser.add_argument('--max_depth', '-d', type=int, default=15)
    args = parser.parse_args()

    ## Call the main function
    main(n_estimators=args.n_estimators, learning_rate=args.learning_rate, max_depth=args.max_depth)

    ## python xgboost_scr.py -n 300 -lr 0.2 -d 10