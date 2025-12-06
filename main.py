import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier


df = pd.read_csv("penguins_size.csv")
df_num_columns = df[["culmen_length_mm", "culmen_depth_mm","flipper_length_mm", "body_mass_g"]]

X = df.drop(columns=["species"])
y = df["species"]

## visualize the data set 


# for i in df_num_columns:
#     plt.hist(df[i])
#     plt.title(i)
#     plt.show()

# plt.figure(figsize=(8, 6))
# sns.heatmap(df_num_columns.corr())
# plt.show()

# sex_counts = df["species"].value_counts()
# print(sex_counts)

# plt.figure(figsize=(8, 5))
# sns.countplot(x = "species", hue= "body_mass_g", data=df)
# plt.title("sex and species")
# plt.xlabel = "species"
# plt.ylabel = "sex"
# plt.show()
# print(df.isna().sum())



## handle NaN values

# df["sex"] = df["sex"].fillna(df["sex"].dropna().sample(1).values[0]) we did not need the "sex" because it is equal
# at any species so i just did it for learning reasons
for i in df_num_columns:
    X[i] = X[i].fillna(X[i].median())
X= X.drop("sex", axis=1)



## prepare the training and the test set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) 


## make a pipeline for K-nearestneighbors
ct= ColumnTransformer(transformers=[("encode", OneHotEncoder(), ["island"])],remainder="passthrough")

knn_pipeline = Pipeline([
    ("preprocess", ct),
    ("scaler", StandardScaler()),
    ("model", KNeighborsClassifier(n_neighbors= 5))
])

rfc_pipeline = Pipeline([
    ("preprocess", ct),
    ("model", RandomForestClassifier(n_estimators= 10, criterion='entropy', random_state=42))
])

knn_pipeline.fit(X_train, y_train)
rfc_pipeline.fit(X_train,y_train)

y_pred_knn = knn_pipeline.predict(X_test)
y_pred_rfc = rfc_pipeline.predict(X_test)



#see the resulst of knn
# print(np.concatenate((y_pred_knn.reshape(len(y_pred_knn), 1), y_test.to_numpy().reshape(len(y_test), 1)), 1))

#matrix of knn
# cm = confusion_matrix(y_test, y_pred_knn)
# print(cm)

# see the resulst of rfc
print(np.concatenate((y_pred_knn.reshape(len(y_pred_knn), 1), y_test.to_numpy().reshape(len(y_test), 1)), 1))

# matrix of rfc
cm = confusion_matrix(y_test, y_pred_knn)
print(cm)



 













