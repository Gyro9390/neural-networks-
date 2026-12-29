#creating a  l layer hidden neural network from scratch
import numpy as np
import matplotlib.pyplot as plt
np.random.seed(42)
def initialize_parameters(X,layer_dims,s):
    """initializes the parameters w[i] and b[i] for each layer :)
        input-->input data x ,number of hidden units in each hidden layer,total number of layers
        output-->a dictionary parameters
    """
    parameters={}
    L=len(layer_dims)
    if s=="random":
        for i in range(1,L):
            parameters["W" + str(i)]=np.random.randn(layer_dims[i],layer_dims[i-1])*0.01
            parameters["b"+str(i)]=np.zeros((layer_dims[i],1))
        parameters["W"+str(L)]=np.random.randn(1,layer_dims[L-1])*0.01
        parameters["b"+str(L)]=np.zeros((1,1))
    elif s=="xavier":
        for i in range(1,L):
            parameters["W" + str(i)]=np.random.randn(layer_dims[i],layer_dims[i-1])*np.sqrt(1/layer_dims[i-1])
            parameters["b"+str(i)]=np.zeros((layer_dims[i],1))
        parameters["W"+str(L)]=np.random.randn(1,layer_dims[L-1])*np.sqrt(1/layer_dims[L-1])
        parameters["b"+str(L)]=np.zeros((1,1))
    elif s=="zeroes":
        for i in range(1,L):
            parameters["W" + str(i)]=np.zeros((layer_dims[i],layer_dims[i-1]))
            parameters["b"+str(i)]=np.zeros((layer_dims[i],1))
        parameters["W"+str(L)]=np.zeros((1,layer_dims[L-1]))
        parameters["b"+str(L)]=np.zeros((1,1))
    elif s=="glorot":
        for i in range(1,L):
            parameters["W" + str(i)]=np.random.randn(layer_dims[i],layer_dims[i-1])*np.sqrt(2/(layer_dims[i-1]+layer_dims[i]))
            parameters["b"+str(i)]=np.zeros((layer_dims[i],1))
        parameters["W"+str(L)]=np.random.randn(1,layer_dims[L-1])*np.sqrt(1/(layer_dims[L-1]+1))
        parameters["b"+str(L)]=np.zeros((1,1))
    return parameters
def sigmoid(z):
    return 1/(1+np.exp(-z))
def forward_prop(X,parameters,layer_dims):

    """computes dictionary which contains A[i],Z[i]
        inputs-->input data X,parameters w and b,number of layers L
        output-->dictionary
    """
    L=len(layer_dims)
    dictionary={}
    dictionary["A0"]=X
    for i in range(1,L):
        dictionary["Z"+str(i)]=np.dot(parameters["W"+str(i)],dictionary["A" +str(i-1)])+parameters["b"+str(i)]
        dictionary["A"+str(i)]=np.tanh(dictionary["Z"+str(i)])
    dictionary["Z"+str(L)]=np.dot(parameters["W"+str(L)],dictionary["A" +str(L-1)])+parameters["b"+str(L)]
    dictionary["A"+str(L)]=sigmoid(dictionary["Z"+str(L)])
    return dictionary
def compute_cost(dictionary,Y,layer_dims):
    """computes the cost J
        inputs-->predicted op A,actual op Y
        output-->cost J
    """
    L=len(layer_dims)
    epsilon=1e-15
    m=Y.shape[1]
    J=(-1/m)*np.sum(Y*np.log(dictionary["A"+str(L)]+epsilon)+(1-Y)*np.log(1-dictionary["A" +str(L)]+epsilon))
    return np.squeeze(J)
def back_prop(dictionary,Y,parameters,X,layer_dims):
    """returns a dictionary grads which contains dz,dw,db
        inputs-->pred op A,actual op Y,parameters w and b,input data X
        output--> dictionary grads
    """
    L=len(layer_dims)
    m=X.shape[1] #shape is 1 not 0
    grads={}
    grads["dZ"+str(L)]=dictionary["A"+str(L)]-Y
    grads["dW"+str(L)]=(1/m)*np.dot(grads["dZ"+str(L)],dictionary["A"+str(L-1)].T)
    grads["db"+str(L)]=(1/m)*np.sum(grads["dZ"+str(L)],axis=1,keepdims=True)
    for i in range(L-1,0,-1):
        grads["dZ"+str(i)]=np.dot(parameters["W"+str(i+1)].T,grads["dZ"+str(i+1)])*(1-(dictionary["A"+str(i)])**2)
        grads["dW"+str(i)]=(1/m)*np.dot(grads["dZ"+str(i)],dictionary["A"+str(i-1)].T)
        grads["db"+str(i)]=(1/m)*np.sum(grads["dZ"+str(i)],axis=1,keepdims=True)
    return grads
def update_parameters(grads,parameters,learning_rate,layer_dims):
    """updated the gradient descent parameters
        inputs->gradients,parameters,learning_rate,number of layers L
        outputs->updated parameters : parameters, plotting cost vs iterations
    """
    L=len(layer_dims)
    for i in range(1,L+1):
        parameters["W"+str(i)]-=learning_rate*grads["dW"+str(i)]
        parameters["b"+str(i)]-=learning_rate*grads["db"+str(i)]
    return parameters
def predict(X,parameters,layer_dims):
    """out puts 0 or 1 based on A2 values
        inputs->input data X,parameters w and b
        output->prediction array
    """
    L=len(layer_dims)
    dictionary=forward_prop(X,parameters,layer_dims)
    A=dictionary["A"+str(L)]
    predictions=(A>0.5).astype(int)
    return predictions
def model(X,Y,layer_dims,learning_rate=0.01,iterations=1000):
    parameters=initialize_parameters(X,layer_dims,s="glorot")
    L=len(layer_dims)
    dictionary={}
    cost=[]
    x_axis=[]
    for i in range(iterations):
        x_axis.append(i)
        dictionary=forward_prop(X,parameters,layer_dims)
        cost.append(compute_cost(dictionary,Y,layer_dims))
        grads=back_prop(dictionary,Y,parameters,X,layer_dims)
        parameters=update_parameters(grads,parameters,learning_rate,layer_dims)
    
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
X_raw, Y_raw = make_moons(n_samples=10000, noise=0.2, random_state=42)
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
layer_dims=[X_train.shape[0],10,10,10]
params = model(X_train, Y_train,layer_dims, learning_rate=0.01, iterations=10000)
# Evaluate on both
train_preds = predict(X_train, params,layer_dims)
test_preds = predict(X_test, params,layer_dims)
train_acc = np.mean(train_preds == Y_train) * 100
test_acc = np.mean(test_preds == Y_test) * 100
print(f"Training accuracy: {train_acc:.2f}%")
print(f"Test accuracy:     {test_acc:.2f}%")
from sklearn.linear_model import LogisticRegression
classifier=LogisticRegression()
classifier.fit(X_train_raw,Y_train_raw)
lr_train=classifier.score(X_train_raw,Y_train_raw)*100
lr_test=classifier.score(X_test_raw,Y_test_raw)*100
print(f"Your NN (L={len(layer_dims)})  -> Train: {train_acc:.2f}% | Test: {test_acc:.2f}%")
print(f"Logistic Reg   -> Train: {lr_train:.2f}% | Test: {lr_test:.2f}%")
print(X_train.shape[0])