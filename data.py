from ucimlrepo import fetch_ucirepo
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


original=fetch_ucirepo(id=15)
X= original.data.features.copy()
y= original.data.targets.copy()

X=X.values
y=y.values

#handle missing data
col_means = np.nanmean(X, axis=0)

inds = np.where(np.isnan(X))
X[inds] = np.take(col_means, inds[1])

# y=1 for malignenet, y=0 for benign
y=np.where(y==4,1,0)


#splitting data for train and test

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.1,random_state=42)



np.save("artifact/X_train.npy",X_train)
np.save("artifact/X_test.npy",X_test)
np.save("artifact/y_train.npy",y_train)
np.save("artifact/y_test.npy",y_test)