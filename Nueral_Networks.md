# NEURAL NETWORKS

Input layer -> Hidden layer of neurons -> output layer

Important Terms :
- Weights
- Bias
- Activation Function

When neuron receives the weights with input params like x1, x2, x3 iot does 2 things

- Summation

    y = w1*x1 + w2*x2 + w3*x3 + bias

    y = $\sum_{i=1}^{n} w_Ix_i$

- Activation

    Act(y)

for example sigmopid function

$$
\frac{1}{1 + e^{-y}}
$$

## Forward Propogation

Flow from input layer to neuron layer which runs an activation functiopn and the result of this layer goes to output layer which again applies an activation function on the previous layer result. For ex: in a classification problem we want the out to be 1 or -1.

## Back Propogation

Now the weights decide which neurons to trigger in the layer the waits are fed along with input.
Now by adjusting weights we can trigger different neurons, and this adjusting of weights is acheived by back propogation. (Jeoffrey Hint).



## Activation Function
We will be discussing 2 activationj function
### Sigmoid AF

  - y = $\sum_{i=1}^{n} w_Ix_i$ + bias

  - $$
    \frac{1}{1 + e^{-y}}
    $$

  - Transforms our values between 0 (neuron not activated) and 1 (neuron is activated).

### RELU AF
  - y = $\sum_{i=1}^{n} w_Ix_i$ + bias
  - max (y, 0)
  - ```y < 0 = 0, y > 0 = y```

- When to use :
  - Regression use RELU
  - Classification use RELU in middle layers but final output layer use Sigmoid

## Neural Network Trainning

when we provide inputs (x1, x2, x3, x4) with weights (w1, w2, w3, w4) and it goes through neurons that apply activation function in different l;ayers and finally get an output prediction (p).

While training we already know the output (o).

Now based on p and o we calculate the loss

for ex:
$$
 (o - p)^2
$$

Now we need to reduce the value of loss by updating the weights, for which we need optimisers.

Some optimisers are :
- Gradient Descend
- Stochastic Gradient Descend

Now inorder to reduce these loss we have to back propogate to adjust weights.

How weights get updated

$$w = w - \eta \frac{\partial L}{\partial w}$$

weight - learning_rate * (deirvative_of(Loss/weight))

$$\eta \approx 0 \quad \text{(very small value)}$$

This way we will update all the weights
Once we get the new weights the forward propogationj will again happen untill the p and o matches, minimum loss.

When we have multiple records we need to have a cost function, For a single record loss function works.

$$cost = \sum_{i=1}^{n} (o - p)^2$$


## MNN (Multi Layered NN) Training

input_layer(4 neuorons) -> hidden_layer1 (3) -> hidden_layer2 (2) -> output_layer (1)

- so the first layer will have 4 neurons, so 4 inputs x 1 to 4 and 3 weights 1 to 3. that means a matrix of 4 * 3
- second layer will be 3 * 2
- third layer to ouput 2 * 1
- p - predicted value o - actual value\
- then we calculate loss or cost

### Gradient Descend Optimiser

- Now we back propogate
- so the output layer now needs to update both the nodes that gave output of 2 * 1
- why we use derivati9ve (basically slope)
- we find negative slope and positive slope by drawing a tangent on the point of weight on the cost fucntion curve.
- so we keep trying out different values of weight until we reach a ```GLOBAL MINIMA```
- so if we check the formula when **slope in negatiove aactually weight gets increased** and viceversa.
- how **fast** we move the weight to reach global minima is decided by ```Learning Rate```
- So if we choose a high value for **learning rate** we can possibly skip the **global minima** and **keep jumping between -ve and +ve tangents**.
- so we have to select low learning rate and this can be achieved using ```hyperparameters```
- ex: 0.001
- one forward and backward propogatioion is called an ```epoch```

### Chain Rule In Back Propogation
- p -> predicted output
- L -> Loss
- w -> weight
- z -> predicted output from previous layer
  
$$w = w - \eta \frac{\partial L}{\partial w}$$

                can be written as

$$w = w - \eta \left( \frac{\partial L}{\partial p} \cdot \frac{\partial p}{\partial w} \right)$$

- when multiple layers are there
  
  $$w = w - \eta \left( \frac{\partial L}{\partial p} \cdot \frac{\partial p}{\partial z} \cdot \frac{\partial z}{\partial w} \right)$$

### Vanishing Gradient Problem
This problem happened when we did not had ```RELU``` and we had to use ```SIGMOID``` on each neuron and due to this we were not able to create a deep neural network


- when we use sigmoid AF in all layers then the output of each neuron will be between 0 and 1.
- Now in the weight update function the derivative function that works on the output will generate an even smaller number.
- Derivative of number between 0 to 1 will always yield number between 0 to 0.25
- when layers keep increasing the final derivative will be very very small and lets suppose we keep the learning_rate as 1 still the end result will be very small on multiplying the derivative result (Chain Rule) with learning_rate,
- Now if we substract a very number from the old weight then the new weight will be approximately same as the old weight.
- As the layers increase the change in weight will be too small to reach a global mi9nima of the loss function and the epoch will keep on running.

#### 1. The Sigmoid Derivative Bottleneck
The Sigmoid function $\sigma(z)$ is defined as:
$$ \sigma(z) = \frac{1}{1 + e^{-z}} $$

Its derivative is mathematically elegant but problematic for deep networks:
$$ \frac{d}{dz}\sigma(z) = \sigma(z)(1 - \sigma(z)) $$

**The 0.25 Limit:**  
Because the maximum value of $\sigma(z)$ is $1$ and the minimum is $0$, the maximum possible value of the derivative occurs at $z=0$ (where $\sigma(z)=0.5$):
$$ 0.5 \times (1 - 0.5) = 0.25 $$
Consequently, the gradient of a sigmoid neuron is **always** trapped between $0$ and $0.25$.

#### 2. The Chain Rule Multiplication
In a deep network, to update a weight $w_1$ in the first layer, we must multiply the derivatives of every subsequent layer. For a network with $n$ layers, the gradient calculation looks like this:

$$ \frac{\partial L}{\partial w_1} = \frac{\partial L}{\partial p} \cdot \sigma'(z_n) \cdot w_n \cdot \sigma'(z_{n-1}) \cdot w_{n-1} \dots \sigma'(z_1) \cdot x $$

#### 3. Why it "Vanishes"
Multiplying many numbers smaller than $0.25$ causes the gradient to shrink exponentially as it moves backward from the output layer to the input layer:

*   **2 Layers:** $(0.25)^2 = 0.0625$
*   **4 Layers:** $(0.25)^4 = 0.0039$
*   **10 Layers:** $(0.25)^{10} \approx 0.00000095$ (Effectively Zero)

#### 4. The Weight Update Failure
When we plug this tiny gradient into the weight update formula:
$$ w_{new} = w_{old} - \eta \cdot \frac{\partial L}{\partial w} $$

If $\frac{\partial L}{\partial w} \approx 0$, then:
$$ w_{new} \approx w_{old} $$

**Result:** The weights in the early layers of the network never change significantly. They remain "frozen" at their random initial states, meaning the model never learns complex features and cannot reach the **global minima** of the loss function.

#### 5. Tanh will also have the same problem
Threshhold activation function will have the derivative between 0 to 1.

---

**The ReLU Solution:**
The derivative of **ReLU** is:
- **1** if the input is positive.
- **0** if the input is negative.

By using a derivative of **1**, the gradient can flow through dozens of layers ($1 \times 1 \times 1...$) without losing its strength, allowing the weights in early layers to actually learn.


### Exploading Gradient Problem

- This problem happens because of ```weights```

The Exploding Gradient problem is the opposite of the vanishing gradient. It occurs when large gradients accumulate during backpropagation, resulting in massive updates to the weights. This makes the model unstable and prevents it from converging.

#### 1. The Root Cause: Large Weights & Derivatives
If the weights ($w$) in a network are initialized to large values, or if the derivatives of the activation functions are greater than 1, the gradient grows exponentially as it propagates backwards through the layers.

#### 2. The Chain Rule Multiplication
Using the same chain rule logic as before, consider the gradient for a weight in the first layer:

$$ \frac{\partial L}{\partial w_1} = \frac{\partial L}{\partial p} \cdot \sigma'(z_n) \cdot w_n \cdot \sigma'(z_{n-1}) \cdot w_{n-1} \dots \sigma'(z_1) \cdot x $$

If the product of the weights ($w$) and the activation derivatives ($\sigma'$) is significantly greater than **1.0**, the value "explodes."

#### 3. Why it "Explodes"
Imagine each layer amplifies the gradient by a factor of 2:

*   **2 Layers:** $(2)^2 = 4$
*   **4 Layers:** $(2)^4 = 16$
*   **10 Layers:** $(2)^{10} = 1,024$
*   **20 Layers:** $(2)^{20} = 1,048,576$

By the time the gradient reaches the early layers, the number is so large that it can cause a "numerical overflow," often resulting in **NaN** (Not a Number) values in your code.

#### 4. The Weight Update Failure (Instability)
When we plug this massive gradient into the weight update formula:
$$ w_{new} = w_{old} - \eta \cdot (\text{Huge Gradient}) $$

**Result:** The weights take "giant leaps" across the loss landscape. Instead of sliding down towards the global minima, the weights jump over it or fly off into areas of high loss. The model becomes erratic and the training loss fluctuates wildly or hits **NaN**.

---

#### Common Solutions:

1.  **Gradient Clipping:** This is a technique where you set a maximum threshold (e.g., 1.0). If the gradient exceeds this value, it is "clipped" or capped at the threshold to prevent massive updates.
2.  **Weight Initialization:** Using techniques like **Xavier (Glorot)** or **He Initialization** ensures that weights are initialized in a range that prevents them from being too large or too small at the start.
3.  **Batch Normalization:** Normalizing the inputs to each layer helps keep the activations and gradients within a stable range throughout the network.

### Non Centred Data
When the data is a gaussian curve then the data is centred arounf zero. But in case of sygmoid function the data is not centred around zerto and due to which thge computation takes a lot of time and compute power

Tanh is zero centric but it have vanishing gradient issue 

### Drop Out & Regularization
- When the layers go deeper we will see overfitting problem in the model.
- In neural networks will not have underfitting problems.
- overfitting is also termed as high variance problem. (too much trained)
- There are two ways to solve this :
  - Regualrization
    - L1
    - L2
  - Drop Out
    - in Random Forest we select subset of features to avoid overfitting.
    - We select a drop out ratio (p) : 0 to 1
    - lets say from the first layer we had 4 features as input and we select only 2 out of them, it means our p value is 0.5
    - so bazsed on p value some neurons will be deactivated randomly
    - this happens in back propogation as well
    - now in case of test data no deactivation will happen and all features will be working. but with each weight the p value will be multiplied.
    - w * p
    - when we want to reduce overfitting we will need to increase the p value
    - we use hyper parameters to optmisation to get the p value

## RELU -> Rectified Linear Unit Activation Function
- RELU solves **Vanishing gradient problem**
- Used mostly in hidden layer
- max(0, z)
- if z < 0  then it will always give 0.
- otherwise it will always give z
- so the derivative will be either 0 (derivative of constant) or 1 (derivative of linear relation)
  - z > 0 = derivative is 1
  - z < 0 = derivative is 0
- Now there is a problem if any one of the derivative in the chain is 0 then the weigfht update function will not change the weight at all and this creates a **Dead Neuron** Or Dead Activation Function.
- This issue is solved by **Leaky RELU**

### Leaky RELU
- z > 0 then we have z value
- z <= 0 then we try to multiply a value that is very small so that it is not always 0 but always 0.01 or constant that we give.
- max(0.01x,x)
- Now if most of our weights are negative then lot of the values will be the constant that is 0.01 in our case. Then the drivative will be much smaller and can again lead to **vanishing gradient problem**

### ELU Exponential Linear Unit
- z > 0 then we have z and derivative will be 1
- z <= 0 then alpha(e^z - 1)
- No Dead ReLU issues.
- the mean of the output is close to 0. (zero centred)
- It is computationally expensive due to the ELU function on point 2 above

### PRELU (Parametric ReLU)
- z > 0 give z
- z <= 0 give aLPHA * z
- if alpha is 0.01 then it becomes leaky ReLU
- if alpha is 0 then it becomes ReLU
- if alpha is a learning_parameter, it becomes PReLU
- This alpha can be considered as the Learning_parameter that can be dynamic


## Swish (A Self-Gated) Function
- y = z * sigmoid(z)
- used in LSTM
- Only works when we have more than 40 layers
- For Deep neural networks

## Softplus
- f(x) = ln(1 + exp x)

## Softmax
- in classification when we have more than 2 classifications and we cannot use sigmoid we use softmax


