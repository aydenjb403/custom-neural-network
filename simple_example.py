import torch
import matplotlib.pyplot as plt

import layers
from network import Network


EPOCHS = 1000
LEARNING_RATE = 0.001
NUM_SAMPLES = 100


def create_classification_data(num_samples):
    x = torch.randn(num_samples, 2)

    labels = (x[:, 0] + x[:, 1] > 0).long()

    y = torch.zeros(num_samples, 2)
    y[torch.arange(num_samples), labels] = 1

    return x, y


def accuracy(predictions, y_true):
    pred_labels = torch.argmax(predictions, dim=1)
    true_labels = torch.argmax(y_true, dim=1)

    return (pred_labels == true_labels).float().mean().item()


def xavier_init(out_features, in_features):
    limit = torch.sqrt(torch.tensor(6.0 / (in_features + out_features)))
    return torch.empty(out_features, in_features).uniform_(-limit, limit)


def build_network(x_train):
    model = Network()

    x_input = layers.Input(x_train.shape, train=False)
    x_input.set(x_train)

    w1 = layers.Input((16, 2), train=True)
    b1 = layers.Input((16,), train=True)
    w1.set(xavier_init(16, 2))
    b1.set(torch.zeros(16))

    linear1 = layers.Linear(x_input, w1, b1)
    relu1 = layers.ReLU(linear1)

    w2 = layers.Input((2, 16), train=True)
    b2 = layers.Input((2,), train=True)
    w2.set(xavier_init(2, 16))
    b2.set(torch.zeros(2))

    linear2 = layers.Linear(relu1, w2, b2)

    model.add(x_input)
    model.add(w1)
    model.add(b1)
    model.add(linear1)
    model.add(relu1)
    model.add(w2)
    model.add(b2)
    model.add(linear2)

    return model, x_input, linear2


def main():
    x_train, y_train = create_classification_data(NUM_SAMPLES)

    y_input = layers.Input(y_train.shape, train=False)
    y_input.set(y_train)

    model, x_input, output_layer = build_network(x_train)

    losses = []
    accuracies = []

    for epoch in range(EPOCHS):
        model.clear_grad()

        predictions = model.forward()

        loss_layer = layers.MSELoss(output_layer, y_input)
        loss = loss_layer.forward()

        loss_layer.accumulate_grad(torch.ones_like(loss_layer.output))
        loss_layer.backward()

        model.backward()
        model.step(LEARNING_RATE)

        acc = accuracy(predictions, y_train)

        losses.append(loss.item())
        accuracies.append(acc)

        if epoch % 10 == 0:
            print(f"Epoch {epoch:03d} | Loss: {loss.item():.6f} | Accuracy: {acc:.4f}")

        if torch.isnan(loss):
            print("Loss became NaN. Stopping training.")
            break

    plt.plot(losses)
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.show()

    plt.plot(accuracies)
    plt.title("Training Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.show()


if __name__ == "__main__":
    main()