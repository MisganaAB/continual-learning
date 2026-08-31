"""
This module ONLY defines the neural network architecture. It does NOT
implement training, evaluation, metrics, forgetting calculation, replay,
EWC, or plotting -- those belong to later stages of the project.
"""

import torch
import torch.nn as nn


class MLP(nn.Module):
    """
    A small MLP for class-incremental Split-MNIST.

    Design note for continual learning: there is exactly ONE shared
    feature extractor and ONE 10-way output layer. Every task uses the
    same weights and the same output layer -- there are no task-specific
    heads. This is what makes the model "class-incremental": all ten
    classes always share one classifier, and later stages (e.g. EWC,
    replay, diagnosis) can address `self.feature_extractor` and
    `self.classifier` independently.

    Architecture:
        Flatten:            1x28x28 -> 784
        feature_extractor:  Linear(784, 256) -> ReLU -> Linear(256, 128) -> ReLU
        classifier:         Linear(128, 10)

    Forward pass returns raw logits (no softmax), since the training code
    will use nn.CrossEntropyLoss, which applies log-softmax internally.
    """

    def __init__(self):
        super().__init__()

        # Shared feature extractor: maps a flattened MNIST image to a
        # 128-dim representation. Shared across ALL tasks/classes -- this
        # is the part of the network most relevant to studying forgetting.
        self.feature_extractor = nn.Sequential(
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )

        # Single output layer covering all 10 MNIST classes at once.
        # No per-task heads, no 2-class layer -- one classifier shared by
        # every task, as required for class-incremental learning.
        self.classifier = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: input tensor of shape [batch_size, 1, 28, 28]
        Returns:
            logits tensor of shape [batch_size, 10] (raw, unnormalized)
        """
        # Flatten each image in the batch to a 784-length vector, keeping
        # the batch dimension intact.
        x = torch.flatten(x, start_dim=1)
        features = self.feature_extractor(x)
        logits = self.classifier(features)
        return logits


if __name__ == "__main__":
    # Demo/test: build the model, print its architecture, and confirm the
    # output shape for a dummy batch.
    model = MLP()
    print(model)

    dummy_batch = torch.randn(8, 1, 28, 28)  # [batch_size, 1, 28, 28]
    output = model(dummy_batch)

    print(f"\nInput shape : {tuple(dummy_batch.shape)}")
    print(f"Output shape: {tuple(output.shape)}")
    assert output.shape == (8, 10), "Expected output shape [8, 10]"
    print("Output shape check passed: [batch_size, 10] as expected.")