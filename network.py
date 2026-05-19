import torch

class Network:
    def __init__(self):
        """
        Initialize a `layers` attribute to hold all the layers in the 
gradient tape.
        """
        self.layers = []
    def add(self, layer):
        """
        Adds a new layer to the network.
        Sublayers can *only* be added after their inputs have been added.
        :param layer: The sublayer to be added
        """
        self.layers.append(layer)
    
    def forward(self):
        """
        Compute the output of the network in the forward direction, working through
the gradient
        tape forward
        :param input: A torch tensor that will serve as the input for this forward 
pass
        :return: A torch tensor with useful output (e.g., the softmax decisions)
        """
        output = None
        for layer in self.layers:
            output = layer.forward()
        return output
    def backward(self):
        """
        Compute the gradient of the output of all layers through backpropagation 
backward through the 
        gradient tape.
        """
        for layer in reversed(self.layers):
            layer.backward()
    def step(self, lr):
        """
        Perform one step of the stochastic gradient descent algorithm
        based on the gradients that were previously computed by backward, updating 
        all learnable parameters 
        """
        for layer in self.layers:
            if hasattr(layer, 'step'):
                layer.step(lr)
    def clear_grad(self): 
        for layer in self.layers:
            if layer.grad is not None:
                layer.grad = torch.zeros_like(layer.grad)