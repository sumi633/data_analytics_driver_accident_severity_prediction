# -------------------------------------------
# Imports
# -------------------------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
#import shap
import joblib
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score,GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier,AdaBoostClassifier
from xgboost import XGBClassifier
from imblearn.combine import SMOTEENN
from imblearn.pipeline import Pipeline

# -------------------------------------------
# Load & Preprocess Data
# -------------------------------------------
data = pd.read_csv("Road.csv")

# Fill missing values
categorical_cols = data.select_dtypes(include='object').columns
data[categorical_cols] = data[categorical_cols].fillna('Unknown')

numerical_cols = data.select_dtypes(include='number').columns
data[numerical_cols] = data[numerical_cols].fillna(data[numerical_cols].median())

# Time processing
data['Time'] = pd.to_datetime(data['Time'], errors='coerce')
data['Hour'] = data['Time'].dt.hour
data.drop(columns=['Time'], inplace=True)

# Label Encoding
encoder = LabelEncoder()
for col in categorical_cols:
    if col in data.columns:
        data[col] = encoder.fit_transform(data[col].astype(str))

print("✅ Data Preprocessing Completed")

# -------------------------------------------
# Feature Selection and Resampling
# -------------------------------------------
X = data.drop(columns=["Accident_severity"])
y = data["Accident_severity"]

# Feature selection
selector = SelectKBest(score_func=f_classif, k=20)
X_selected = selector.fit_transform(X, y)
selected_features = X.columns[selector.get_support()]
print("Selected Features:", list(selected_features))

# Scaling and resampling pipeline
resampling_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("smoteenn", SMOTEENN(random_state=42))
])
X_resampled, y_resampled = resampling_pipeline.fit_resample(X[selected_features], y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, 
    test_size=0.2, 
    stratify=y_resampled, 
    random_state=42
)

X_train_df = pd.DataFrame(X_train, columns=selected_features)
X_test_df = pd.DataFrame(X_test, columns=selected_features)

# -------------------------------------------
# Model Training - XGBoost with Early Stopping
# -------------------------------------------
xgb_with_stopping = XGBClassifier(
    random_state=42,
    objective='multi:softprob',
    num_class=3,
    eval_metric='mlogloss',
    use_label_encoder=False,
    learning_rate=0.03,
    n_estimators=500,
    max_depth=12,
    subsample=0.9,
    colsample_bytree=0.9,
    early_stopping_rounds=15
)

xgb_with_stopping.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=True
)

# -------------------------------------------
# Define Models for Ensemble
# -------------------------------------------
xgb = XGBClassifier(
    random_state=42, 
    objective='multi:softprob', 
    num_class=3, 
    eval_metric='mlogloss', 
    use_label_encoder=False
)
rf = AdaBoostClassifier(random_state=42)
gb = GradientBoostingClassifier(random_state=42)

# -------------------------------------------
# Hyperparameter Tuning
# -------------------------------------------
xgb_params = {
    'n_estimators': [200, 300, 400],
    'max_depth': [8, 10, 12],
    'learning_rate': [0.01, 0.03, 0.05],
    'subsample': [0.7, 0.9, 1.0],
    'colsample_bytree': [0.7, 0.9, 1.0],
    'gamma': [0, 1, 3]
}

rf_params = {
   'n_estimators' : [50, 70, 90, 120, 180, 200],
    'learning_rate' : [0.001, 0.01, 0.1, 1, 10]
}
gb_params = {
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.01, 0.1, 0.2],
    'max_depth': [3, 5, 7],
}
xgb_search = RandomizedSearchCV(
    xgb, xgb_params, 
    n_iter=15, 
    scoring='accuracy', 
    cv=3, 
    verbose=1, 
    random_state=42, 
    n_jobs=-1
)
rf_search = GridSearchCV(
    rf, rf_params, 
    scoring='accuracy', 
    cv=3, 
    verbose=1, 
    n_jobs=-1
)
gb_search = GridSearchCV(estimator=gb, param_grid=gb_params, cv=3, scoring='accuracy', n_jobs=-1)
print("✅ Hyperparameter Tuning Started")

xgb_search.fit(X_train, y_train)
print("✅ Hyperparameter Tuning Completed XGB")
rf_search.fit(X_train, y_train)
print("✅ Hyperparameter Tuning Completed ADA")
gb_search.fit(X_train, y_train)

best_xgb = xgb_search.best_estimator_

best_rf = rf_search.best_estimator_

best_gb = gb_search.best_estimator_


print("✅ Hyperparameter Tuning Completed")

df_classifier = pd.DataFrame(columns = ['Algorithm', 'Accuracy']) 
#from sklearn.pipeline import Pipeline

#classifiers = [xgb_search,rf_search,gb_search()]
classifier_name=['XGB','AdaBoostClassifier','GradientBoostingClassifier']
i=0
for classifier in classifier_name:
    if i==0:
        y_pred = best_xgb.predict(X_test)
        df_classifier.loc[i] = [classifier_name[i],accuracy_score(y_test, y_pred)]
    elif i==1:
        y_pred1 = best_rf.predict(X_test)
        df_classifier.loc[i] = [classifier_name[i],accuracy_score(y_test, y_pred1)]
    else:
        y_pred2 = best_gb.predict(X_test)
        df_classifier.loc[i] = [classifier_name[i],accuracy_score(y_test, y_pred2)]
   
    
    i=i+1
print(df_classifier)
print('--------------------------')
fobj=plt.figure(figsize=(6,4),facecolor='#00FF00')
spobj=fobj.add_subplot(1,1,1)
alg = df_classifier['Algorithm'].tolist()
accuracy1 = df_classifier['Accuracy'].tolist()

x_val=np.arange(len(alg))
spobj.bar(x_val,accuracy1)
spobj.set_xticks(x_val)
spobj.set_xticklabels(alg)
spobj.set_xlabel('Algorithm')
spobj.set_title('Algorithm Comaparision')
#spobj.set_xticks(accuracy1)
plt.show()


# print("Best XGBoost Parameters:", xgb_search.best_params_)
# print("Best Random Forest Parameters:", rf_search.best_params_)

# -------------------------------------------
# Ensemble Model
# -------------------------------------------
# ensemble_model = VotingClassifier(
#     estimators=[('xgb', best_xgb), ('rf', best_rf), ('gb', gb)],
#     voting='soft'
# )

# ensemble_model.fit(X_train, y_train)

# # Predict
# y_pred = ensemble_model.predict(X_test)
# y_score = ensemble_model.predict_proba(X_test)

# print("📊 Tuned Ensemble Accuracy:", accuracy_score(y_test, y_pred))
# print("Classification Report:\n", classification_report(y_test, y_pred))

# # -------------------------------------------
# # Visualizations
# # -------------------------------------------
# plt.figure(figsize=(6, 4))
# sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
# plt.title("Confusion Matrix - Ensemble Model")
# plt.xlabel("Predicted")
# plt.ylabel("Actual")
# plt.show()

# fpr, tpr, roc_auc = {}, {}, {}
# for i in range(3):
#     fpr[i], tpr[i], _ = roc_curve(y_test == i, y_score[:, i])
#     roc_auc[i] = auc(fpr[i], tpr[i])

# plt.figure(figsize=(7, 5))
# for i in range(3):
#     plt.plot(fpr[i], tpr[i], label=f'Class {i} (AUC = {roc_auc[i]:.2f})')
# plt.plot([0, 1], [0, 1], linestyle="--", color="grey")
# plt.xlabel("False Positive Rate")
# plt.ylabel("True Positive Rate")
# plt.title("ROC Curve - Multi-class Ensemble Model")
# plt.legend()
# plt.show()

# # -------------------------------------------
# # SHAP Analysis
# # -------------------------------------------
# # model = xgb_with_stopping
# # background = shap.utils.sample(X_train_df, 100)
# # explainer = shap.TreeExplainer(model, data=background, model_output='probability')
# # sample_data = X_test_df.sample(n=min(1000, len(X_test_df)), random_state=42)
# # shap_values = explainer.shap_values(sample_data)

# # if isinstance(shap_values, list):
# #     for i, sv in enumerate(shap_values):
# #         print(f"SHAP Summary Plot for Class {i}")
# #         shap.summary_plot(sv, sample_data, plot_type='dot')
# # else:
# #     shap.summary_plot(shap_values, sample_data, plot_type='dot')

# # -------------------------------------------
# # Training Metrics (Early Stopping Model)
# # -------------------------------------------
# results = xgb_with_stopping.evals_result()
# plt.figure(figsize=(7, 5))
# plt.plot(results['validation_0']['mlogloss'], label='Training Loss')
# plt.plot(results['validation_1']['mlogloss'], label='Validation Loss')
# plt.xlabel('Epochs')
# plt.ylabel('Log Loss')
# plt.title('XGBoost Training Loss')
# plt.legend()
# plt.show()

# epochs = np.arange(1, len(results['validation_0']['mlogloss']) + 1)
# training_acc = np.exp(-np.array(results['validation_0']['mlogloss']))
# validation_acc = np.exp(-np.array(results['validation_1']['mlogloss']))

# plt.figure(figsize=(7, 5))
# plt.plot(epochs, training_acc, label='Training Accuracy')
# plt.plot(epochs, validation_acc, label='Validation Accuracy')
# plt.xlabel('Epochs')
# plt.ylabel('Accuracy')
# plt.title('XGBoost Training Accuracy')
# plt.legend()
# plt.show()

# # -------------------------------------------
# # Save Models
# # -------------------------------------------
# joblib.dump(ensemble_model, "tuned_ensemble_model.pkl")
# joblib.dump(xgb_with_stopping, "xgb_with_stopping.pkl")
# joblib.dump(selector, "feature_selector.pkl")
# joblib.dump(encoder, "label_encoder.pkl")
# print("📂 Models and artifacts saved")

# # -------------------------------------------
# # Cross-Validation
# # -------------------------------------------
# scores = cross_val_score(ensemble_model, X_resampled, y_resampled, cv=5, scoring='accuracy')
# print("📈 Cross-Validation Accuracy Scores:", scores)
# print("Mean CV Accuracy:", scores.mean())
# print("Standard Deviation:", scores.std())
