<H3>ENTER YOUR NAME : MAHASHREE S</H3>
<H3>ENTER YOUR REGISTER NO. 212225230163</H3>
<H3>EX. NO.5</H3>
<H3>DATE:</H3>
<H1 ALIGN =CENTER>Implementation of XOR  using RBF</H1>
<H3>Aim:</H3>
To implement a XOR gate classification using Radial Basis Function  Neural Network.

<H3>Theory:</H3>
<P>Exclusive or is a logical operation that outputs true when the inputs differ.For the XOR gate, the TRUTH table will be as follows XOR truth table </P>

<P>XOR is a classification problem, as it renders binary distinct outputs. If we plot the INPUTS vs OUTPUTS for the XOR gate, as shown in figure below </P>




<P>The graph plots the two inputs corresponding to their output. Visualizing this plot, we can see that it is impossible to separate the different outputs (1 and 0) using a linear equation.
A Radial Basis Function Network (RBFN) is a particular type of neural network. The RBFN approach is more intuitive than MLP. An RBFN performs classification by measuring the input’s similarity to examples from the training set. Each RBFN neuron stores a “prototype”, which is just one of the examples from the training set. When we want to classify a new input, each neuron computes the Euclidean distance between the input and its prototype. Thus, if the input more closely resembles the class A prototypes than the class B prototypes, it is classified as class A ,else class B.
A Neural network with input layer, one hidden layer with Radial Basis function and a single node output layer (as shown in figure below) will be able to classify the binary data according to XOR output.
</P>





<H3>ALGORITHM:</H3>
Step 1: Initialize the input  vector for you bit binary data<Br>
Step 2: Initialize the centers for two hidden neurons in hidden layer<Br>
Step 3: Define the non- linear function for the hidden neurons using Gaussian RBF<br>
Step 4: Initialize the weights for the hidden neuron <br>
Step 5 : Determine the output  function as 
                 Y=W1*φ1 +W1 *φ2 <br>
Step 6: Test the network for accuracy<br>
Step 7: Plot the Input space and Hidden space of RBF NN for XOR classification.

<H3>PROGRAM:</H3>


```python


import numpy as np
import matplotlib.pyplot as plt

def gaussian_rbf(x, landmark, gamma=1):
    return np.exp(-gamma * np.linalg.norm(x - landmark)**2)

def end_to_end(X, y, mu1, mu2):
    from_1 = [gaussian_rbf(i, mu1) for i in X]
    from_2 = [gaussian_rbf(i, mu2) for i in X]

    plt.figure(figsize=(13, 5))

    plt.subplot(1, 2, 1)
    plt.scatter(X[y == 0, 0], X[y == 0, 1], label="Class 0")
    plt.scatter(X[y == 1, 0], X[y == 1, 1], label="Class 1")
    plt.xlabel("X1")
    plt.ylabel("X2")
    plt.title("XOR: Linearly Inseparable")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.scatter(np.array(from_1)[y == 0], np.array(from_2)[y == 0], label="Class 0")
    plt.scatter(np.array(from_1)[y == 1], np.array(from_2)[y == 1], label="Class 1")
    plt.plot([0, 0.95], [0.95, 0], "k--")
    plt.xlabel("mu1")
    plt.ylabel("mu2")
    plt.title("Transformed Inputs: Linearly Separable")
    plt.legend()

    plt.show()

    A = []

    for i, j in zip(from_1, from_2):
        A.append([i, j, 1])

    A = np.array(A)
    W = np.linalg.pinv(A).dot(y)

    print("Weights:", W)

    return W

def predict_matrix(point, weights, mu1, mu2):
    rbf_0 = gaussian_rbf(np.array(point), mu1)
    rbf_1 = gaussian_rbf(np.array(point), mu2)
    A = np.array([rbf_0, rbf_1, 1])
    return np.round(A.dot(weights))

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
ys = np.array([0, 1, 1, 0])

mu1 = np.array([0, 1])
mu2 = np.array([1, 0])

W = end_to_end(X, ys, mu1, mu2)

predictions = []

for point in X:
    prediction = predict_matrix(point, W, mu1, mu2)
    predictions.append(int(prediction))
    print(f"Input: {point}, Predicted: {int(prediction)}")

accuracy = np.mean(np.array(predictions) == ys) * 100

print("\nActual Output:", ys)
print("Predicted Output:", predictions)
print("Accuracy:", accuracy, "%")


```

<H3>OUTPUT:</H3>

<img width="994" height="577" alt="image" src="https://github.com/user-attachments/assets/a7e06bb4-7277-402d-9b64-f042c601ef50" />


<H3>Result:</H3>
Thus , a Radial Basis Function Neural Network is implemented to classify XOR data.








