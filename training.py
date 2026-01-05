import pandas as pd
import numpy as np


#load the data

X_train=np.load("artifact/X_train.npy")
X_test=np.load("artifact/X_test.npy")
y_train=np.load("artifact/y_train.npy")
y_test=np.load("artifact/y_test.npy")

# #no of exaples
m=X_train.shape[0]

# pre processing
X_mean=X_train.mean(axis=0)
X_std=X_train.std(axis=0)
X_train=(X_train-X_mean)/X_std

X_test=(X_test-X_mean)/X_std

#concatinating 1(Xo=1) for each example
X_train=np.c_[np.ones((m,1)),X_train]
X_test=np.c_[np.ones((X_test.shape[0],1)),X_test]

#saving normalized X_train(With bias) and mean , std

np.save("artifact/X_train_normal.npy",X_train)
np.save("artifact/X_test_normal.npy",X_test)
np.save("artifact/X_mean.npy",X_mean)
np.save("artifact/X_std.npy",X_std)


#creating parameters
n=X_train.shape[1]
theta=np.zeros((n,1))

#sigmoid function
def sigmoid (h):
    
    return 1/(1+(np.exp(-h)))


#training
iterations=1000
alpha=.1

for _ in range(iterations):
    for j in range(n):
        grad_sum=0

        for i in range(m):
            theta_T_X=X_train[i].dot(theta)
            grad_sum+=((y_train[i])-(sigmoid(theta_T_X)))*X_train[i][j]

        theta[j]+=(alpha/m)*(grad_sum)   


print (theta) 
np.save("artifact/theta.npy",theta)        

