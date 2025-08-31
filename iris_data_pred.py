import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

#Reading the dataset
data=pd.read_csv('C:/Users/mridu/OneDrive/Desktop/practice/CodeAlpha/IRIS.csv')

#Seprate features and targets
data=data.values
x=data[:,:4]
y=data[:,4]

#splitting the data into training and testing
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)

#Support vector machine algo
from sklearn.svm import SVC
model_svc=SVC()
model_svc.fit(x_train,y_train)
prediction1=model_svc.predict(x_test)
print("SVC score :- ",accuracy_score(y_test,prediction1)*100,"%")

#Logistic Regresiion
from sklearn.linear_model import LogisticRegression
model_lg=LogisticRegression()
model_lg.fit(x_train,y_train)
prediction2=model_lg.predict(x_test)
print("Logistic regression score:- ",accuracy_score(y_test,prediction2)*100,"%")

#Decision treee classifier
from sklearn.tree import DecisionTreeClassifier
model_dt=DecisionTreeClassifier()
model_dt.fit(x_train,y_train)
prediction3=model_dt.predict(x_test)
print("Decision tree score:- " ,accuracy_score(y_test,prediction3)*100,"%")