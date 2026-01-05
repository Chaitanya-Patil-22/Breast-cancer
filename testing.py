import pandas as pd
import numpy as np

#sigmoid function
def sigmoid (h):
    
    return 1/(1+(np.exp(-h)))

theta=np.load("artifact/theta.npy")


X_train=np.load("artifact/X_train_normal.npy")
X_test=np.load("artifact/X_test_normal.npy")
y_train=np.load("artifact/y_train.npy")
y_test=np.load("artifact/y_test.npy")

print(X_test.shape)


#training accuracy
y_predict_train=(sigmoid(X_train.dot(theta)))
y_predict_train=np.where(y_predict_train>=0.4,1,0)

accuracy_training= np.mean(y_train==y_predict_train)

print("training accuracy:",accuracy_training)


TP = np.sum((y_predict_train == 1) & (y_train == 1))
TN = np.sum((y_predict_train == 0) & (y_train == 0))
FP = np.sum((y_predict_train == 1) & (y_train == 0))
FN = np.sum((y_predict_train == 0) & (y_train == 1))


print("TP:",TP,"TN:",TN)
print("FP:",FP,"FN:",FN)


# testing accuracy
y_predict_test=(sigmoid(X_test.dot(theta)))
y_predict_test=np.where(y_predict_test>=.4,1,0)

accuracy_testing=np.mean(y_predict_test==y_test)
print("testing accuracy: ",accuracy_testing)



TP = np.sum((y_predict_test == 1) & (y_test == 1))
TN = np.sum((y_predict_test == 0) & (y_test == 0))
FP = np.sum((y_predict_test == 1) & (y_test == 0))
FN = np.sum((y_predict_test == 0) & (y_test == 1))

print("TP:",TP,"TN:",TN)
print("FP:",FP,"FN:",FN)

