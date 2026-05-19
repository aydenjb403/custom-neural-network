import torch
from numpy import newaxis as np_newaxis
# TODO: Please be sure to read the comments in the main lab and think about your 
#design before you begin to implement this part of the lab.
# Layers in this file are arranged in roughly the order they
# would appear in a network.
class Layer:
    def __init__(self):
        """
        TODO: Add arguments and initialize instance attributes here.
        """
        self.input = None
        self.grad = None
        self.output = None
        
    def accumulate_grad(self, grad):
        """
        TODO: Add arguments as needed for this method.
        This method should accumulate its grad attribute with the value provided.
        """
        if self.grad == None:
            self.grad = grad
        else:
            self.grad += grad
    def clear_grad(self):
        """
        TODO: Add arguments as needed for this method.
        This method should clear grad elements. It should set the grad to the right
shape 
        filled with zeros.
        """
        if self.grad is not None:
            self.grad = torch.zeros_like(self.grad)
    def step(self, learning_rate):
        """
        TODO: Add arguments as needed for this method.
        Most tensors do nothing during a step so we simply do nothing in the 
default case.
        """
        pass
class Input(Layer):
    def __init__(self, shape, train):
        """
        TODO: Accept any arguments specific to this child class.
        """
        Layer.__init__(self) # TODO: Pass along any arguments to the parent's initializer here.
        self.train = train
        self.shape = shape
    def set(self,output):
        """
        TODO: Accept any arguments specific to this method.
        TODO: Set the output of this input layer.
        :param output: The output to set, as a torch tensor. Raise an error if this
        output's size would change.
        """
        if self.output is not None and self.output.shape != output.shape:
            raise ValueError("Given output would change the size of this layer's output.")
        
        self.output = output
        self.grad = torch.zeros(output.shape)
    def randomize(self):
        """
        TODO: Accept any arguments specific to this method.
        TODO: Set the output of this input layer to random values sampled from the 
        standard normal distribution (torch has a nice method to do this). Ensure that the output does not
        change size.
        """
        if self.output is None:
            raise ValueError("Layer does not have instantiated output")
        self.output = torch.randn(self.output.shape)
        
    def forward(self):
        """
        TODO: Accept any arguments specific to this method.
        TODO: Set this layer's output based on the outputs of the layers that feed 
into it.
        """
        return self.output
    def backward(self):
        """
        TODO: Accept any arguments specific to this method.
        This method does nothing as the Input layer should have already received 
its output
        gradient from the previous layer(s) before this method was called.
        """
        pass
    def step(self, step_size):
        """
        TODO: Add arguments as needed for this method.
        This method should have a precondition that the gradients have already been
computed
        for a given batch.
        It should perform one step of stochastic gradient descent, updating the 
weights of
        this layer's output based on the gradients that were computed and a 
learning rate.
        """
        if(self.train == True):

            self.output -= step_size * self.grad
class Linear(Layer):
    def __init__(self, input, weights, bias):
        """
        TODO: Accept any arguments specific to this child class.
        """
        Layer.__init__(self) # TODO: Pass along any arguments to the parent's initializer here.
        self.input = input
        self.weights = weights
        self.bias = bias
    def forward(self):
        """
        TODO: Accept any arguments specific to this method.
        TODO: Set this layer's output based on the outputs of the layers that feed 
into it.
        """
        self.output = self.input.output @ self.weights.output.T + self.bias.output
        return self.output
    def backward(self):
        """
        TODO: Accept any arguments specific to this method.
        TODO: This network's grad attribute should already have been accumulated 
before calling
        this method.  This method should compute its own internal and input 
gradients
        and accumulate the input gradients into the previous layer.
        """
        if type(self.input) != Input:
            self.input.accumulate_grad(self.grad @ self.weights.output)
        self.weights.accumulate_grad(self.grad.T @ self.input.output)
        self.bias.accumulate_grad = (torch.sum(self.grad, dim = 0))
        
class ReLU(Layer):
    def __init__(self, input_layer):
        """
        Accept any arguments specific to this child class.
        """
        Layer.__init__(self) 
        self.input_layer = input_layer
    def forward(self):
        """
         Accept any arguments specific to this method.
         Set this layer's output based on the outputs of the layers that feed 
into it.
        """
        self.output = self.input_layer.output * (self.input_layer.output > 0)
        return self.output
    def backward(self):
        """
         Accept any arguments specific to this method.
        This network's grad attribute should already have been accumulated 
before calling
        this method.  This method should compute its own internal and input 
gradients
        and accumulate the input gradients into the previous layer.
        """
        self.input_layer.accumulate_grad(self.grad * (self.input_layer.output > 0))
class MSELoss(Layer):
    """
    This is a good loss function for regression problems.
    It implements the MSE norm of the inputs.
    """
    def __init__(self, y_pred_layer, y_true_layer):
        """
        Accept any arguments specific to this child class.
        """
        Layer.__init__(self) 
        self.y_pred_layer = y_pred_layer
        self.y_true_layer = y_true_layer
    def forward(self):
        """
        Accept any arguments specific to this method.
        Set this layer's output based on the outputs of the layers that feed 
into it.
        """
        self.output = torch.mean((self.y_pred_layer.output - 
self.y_true_layer.output) ** 2)
        return self.output
    def backward(self):
        """
        Accept any arguments specific to this method.
        This network's grad attribute should already have been accumulated before calling this method.  
        This method should compute its own internal and input gradients
        and accumulate the input gradients into the previous layer.
        """
        num_elements = self.y_pred_layer.output.numel()
        self.y_pred_layer.accumulate_grad(self.grad * 2 * (self.y_pred_layer.output - self.y_true_layer.output) / num_elements)
class Regularization(Layer):
    def __init__(self, lambda_value, weights):
        """
        Accept any arguments specific to this child class.
        """
        Layer.__init__(self) 
        self.lambda_value = lambda_value
        self.weights = weights
    def forward(self):
        """
        Accept any arguments specific to this method.
        Set this layer's output based on the outputs of the layers that feed 
into it.
        """
        self.output = self.lambda_value.output*torch.sum(self.weights.output ** 2)
    def backward(self):
        """
        Accept any arguments specific to this method.
        This network's grad attribute should already have been accumulated before calling
        this method.  This method should compute its own internal and input gradients
        and accumulate the input gradients into the previous layer.
        """

        self.weights.accumulate_grad(self.lambda_value.output * 2 * self.grad * self.weights.output)
class Softmax(Layer):
    """
    This layer is an unusual layer.  It combines the Softmax activation and the 
cross-
    entropy loss into a single layer.
    The reason we do this is because of how the backpropagation equations are 
derived.
    It is actually rather challenging to separate the derivatives of the softmax 
from
    the derivatives of the cross-entropy loss.
    So this layer simply computes the derivatives for both the softmax and the 
cross-entropy
    at the same time.
    But at the same time, it has two outputs: The loss, used for backpropagation, 
and
    the classifications, used at runtime when training the network.
    TODO: Create a self.classifications property that contains the classification 
output,
    and use self.output for the loss output.
    See https://www.d2l.ai/chapter_linear-networks/softmax-regression.html#loss-
function
    in our textbook.
    Another unusual thing about this layer is that it does NOT compute the 
gradients in y.
    We don't need these gradients for this lab, and usually care about them in real
applications,
    but it is an inconsistency from the rest of the lab.
    """
    def __init__(self, input, y_true):
        """
        TODO: Accept any arguments specific to this child class.
        """
        Layer.__init__(self) # TODO: Pass along any arguments to the parent's initializer here.
        self.input = input
        self.y_true = y_true
        self.softmax = None
        self.CEloss = None
    def forward(self):
        """
        TODO: Accept any arguments specific to this method.
        TODO: Set this layer's output based on the outputs of the layers that feed 
into it.
        """
        self.softmax = torch.softmax(self.input.output, -1, float)
        self.output = torch.mean((self.y_true.output - self.y_true.output) ** 2)
    def backward(self):
        """
        TODO: Accept any arguments specific to this method.
        TODO: Set this layer's output based on the outputs of the layers that feed 
into it.
        TODO: This network's grad attribute should already have been accumulated 
before calling
        this method.  This method should compute its own internal and input 
gradients
        and accumulate the input gradients into the previous layer.
        """
        self.input.accumulate_grad(self.grad * (self.softmax - self.y_true.output)) 
class Sum(Layer):
    def __init__(self, term1, term2):
        """
        TODO: Accept any arguments specific to this child class.
        """
        Layer.__init__(self) # TODO: Pass along any arguments to the parent's initializer here.
        self.term1 = term1
        self.term2 = term2
    def forward(self):
        """
        TODO: Accept any arguments specific to this method.
        TODO: Set this layer's output based on the outputs of the layers that feed 
into it.
        """
        self.output = self.term1.output + self.term2.output
        return self.output
    def backward(self):
        """
        TODO: Accept any arguments specific to this method.
        TODO: This network's grad attribute should already have been accumulated 
before calling this method.  This method should compute its own internal and input 
gradients and accumulate the input gradients into the previous layer.
        """
        self.term1.accumulate_grad(self.grad)
        self.term2.accumulate_grad(self.grad)