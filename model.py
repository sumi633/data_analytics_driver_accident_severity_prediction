import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import pickle
from sklearn.linear_model import LinearRegression

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier,AdaBoostClassifier,GradientBoostingClassifier
#from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import cross_val_score

from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
from sklearn.metrics import recall_score
from sklearn.metrics import precision_score
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score


df = pd.read_csv('Road.csv')
print(df.head())
df.isna()
print(pd.unique(df['Accident_Severity']))
df.dropna(inplace = True)
df.columns[df.isna().any()]
print(pd.unique(df['Accident_Severity']))

df.Sex_Of_Driver = df.Sex_Of_Driver.fillna(df.Sex_Of_Driver.mean())
df.Vehicle_Type = df.Vehicle_Type.fillna(df.Vehicle_Type.mean())
df.Speed_limit = df.Speed_limit.fillna(df.Speed_limit.mean())
df.Road_Type = df.Road_Type.fillna(df.Road_Type.mean())
df.Number_of_Pasengers = df.Number_of_Pasengers.fillna(df.Speed_limit.mean())


c = LabelEncoder()
df['Day'] = c.fit_transform(df['Day_of_Week'])
df.drop('Day_of_Week', axis=1, inplace=True)
l = LabelEncoder()
df['Light'] = l.fit_transform(df['Light_Conditions'])
df.drop('Light_Conditions', axis=1, inplace=True)
s = LabelEncoder()
df['Severity'] = s.fit_transform(df['Accident_Severity'])
df.drop('Accident_Severity', axis=1, inplace=True)
print(df.head())

x = df.drop(['Pedestrian_Crossing', 'Special_Conditions_at_Site', 'Severity'], axis=1)
y = df['Severity']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25)

df_classifier = pd.DataFrame(columns = ['Algorithm', 'Accuracy']) 
from sklearn.pipeline import Pipeline

classifiers = [DecisionTreeClassifier(),KNeighborsClassifier(4),GaussianNB(),RandomForestClassifier(),SVC(),AdaBoostClassifier(),GradientBoostingClassifier()]
classifier_name=['DecisionTree','KNN','NavieBayes','RandomForestClassifier','SVM','AdaBoostClassifier','GradientBoostingClassifier']
i=0
for classifier in classifiers:
    pipe = Pipeline(steps=[('classifier', classifier)])
    pipe.fit(x_train, y_train)   
    #print("The accuracy score of {0} is: {1:.2f}%".format(classifier,(pipe.score(x_test, y_test)*100)))
    #print("The accuracy score of {0} is: {1:.2f}%".format(classifier,(pipe.score(x_train, y_train)*100)))
    print('--------------------------')

    df_classifier.loc[i] = [classifier_name[i],pipe.score(x_train, y_train)*100]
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
