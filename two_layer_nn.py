#first attempt to create a one layer hidden neural network from scratch
import numpy as np
import matplotlib.pyplot as plt
np.random.seed(42)
def initialize_parameters(X,h):
    """initializes the parameters w and b
        input-->input data x 
        output-->a dictionary parameters
    """
    parameters={}
    parameters["W1"]=np.random.randn(h,X.shape[0]) #shape will be 0 not 1
    parameters["b1"]=np.zeros((h,1)) 
    parameters["W2"]=np.random.randn(1,h)
    parameters["b2"]=np.zeros((1,1))
    return parameters
def sigmoid(z):
    return 1/(1+np.exp(-z))
def forward_prop(X,parameters):

    """computes dictionary
        inputs-->input data X,parameters w and b
        output-->dictionary
    """
    dictionary={}
    dictionary["Z1"]=np.dot(parameters["W1"],X)+parameters["b1"]
    dictionary["A1"]=np.tanh(dictionary["Z1"])
    dictionary["Z2"]=np.dot(parameters["W2"],dictionary["A1"])+parameters["b2"]
    dictionary["A2"]=sigmoid(dictionary["Z2"])
    return dictionary
def compute_cost(dictionary,Y):
    """computes the cost J
        inputs-->predicted op A,actual op Y
        output-->cost J
    """
    epsilon=1e-15
    m=Y.shape[1]
    J=(-1/m)*np.sum(Y*np.log(dictionary["A2"]+epsilon)+(1-Y)*np.log(1-dictionary["A2"]+epsilon))
    return np.squeeze(J)
def back_prop(dictionary,Y,parameters,X):
    """returns a dictionary grads which contains dz,dw,db
        inputs-->pred op A,actual op Y,parameters w and b,input data X
        output--> dictionary grads
    """
    m=X.shape[1] #shape is 1 not 0
    grads={}
    grads["dZ2"]=dictionary["A2"]-Y
    grads["dW2"]=(1/m)*np.dot(grads["dZ2"],dictionary["A1"].T)
    grads["db2"]=(1/m)*np.sum(grads["dZ2"],axis=1,keepdims=True)
    grads["dZ1"]=np.dot(parameters["W2"].T,grads["dZ2"])*(1-(np.tanh(dictionary["Z1"]))**2) #could have written A1 instead of sigmoid part genius
    grads["dW1"]=(1/m)*np.dot(grads["dZ1"],X.T)
    grads["db1"]=(1/m)*np.sum(grads["dZ1"],axis=1,keepdims=True)

    return grads
def update_parameters(grads,parameters,learning_rate):
    """updated the gradient descent parameters
        inputs->gradients,parameters,learning_rate
        outputs->updated parameters : parameters, plotting cost vs iterations
    """
    parameters["W1"]-=learning_rate*grads["dW1"]
    parameters["b1"]-=learning_rate*grads["db1"]
    parameters["W2"]-=learning_rate*grads["dW2"]
    parameters["b2"]-=learning_rate*grads["db2"]
    return parameters
def predict(X,parameters):
    """out puts 0 or 1 based on A2 values
        inputs->input data X,parameters w and b
        output->prediction array
    """
    dictionary=forward_prop(X,parameters)
    A2=dictionary["A2"]
    predictions=(A2>0.5).astype(int)
    return predictions
def model(X,Y,learning_rate=0.01,iterations=1000):
    parameters=initialize_parameters(X,5)
    dictionary={}
    cost=[]
    x_axis=[]
    for i in range(iterations):
        x_axis.append(i)
        dictionary=forward_prop(X,parameters)
        cost.append(compute_cost(dictionary,Y))
        grads=back_prop(dictionary,Y,parameters,X)
        parameters=update_parameters(grads,parameters,learning_rate)
    
    plt.plot(x_axis,cost)
    plt.xlabel("No. of iterations")
    plt.ylabel("Cost")
    plt.title(f"Cost vs Iterations (lr={learning_rate})")
    plt.grid(True)
    plt.show()
    return parameters
# creating data
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

X_raw, Y_raw = make_moons(n_samples=400, noise=0.2, random_state=42)

# Split into 80% train, 20% test BEFORE transposing
X_train_raw, X_test_raw, Y_train_raw, Y_test_raw = train_test_split(
    X_raw, Y_raw, test_size=0.2, random_state=42
)

# Transpose X to (n_x, m) and reshape Y to (1, m)
X_train = X_train_raw.T
Y_train = Y_train_raw.reshape(1, -1)

X_test = X_test_raw.T
Y_test = Y_test_raw.reshape(1, -1)

# Train ONLY on the training set
params = model(X_train, Y_train, learning_rate=0.1, iterations=10000)

# Evaluate on both
train_preds = predict(X_train, params)
test_preds = predict(X_test, params)

train_acc = np.mean(train_preds == Y_train) * 100
test_acc = np.mean(test_preds == Y_test) * 100

print(f"Training accuracy: {train_acc:.2f}%")
print(f"Test accuracy:     {test_acc:.2f}%")

from sklearn.linear_model import LogisticRegression
classifier=LogisticRegression()
classifier.fit(X_train_raw,Y_train_raw)

lr_train=classifier.score(X_train_raw,Y_train_raw)*100
lr_test=classifier.score(X_test_raw,Y_test_raw)*100

print(f"Your NN (h=5)  -> Train: {train_acc:.2f}% | Test: {test_acc:.2f}%")
print(f"Logistic Reg   -> Train: {lr_train:.2f}% | Test: {lr_test:.2f}%")