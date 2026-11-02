"""The fixed component scenario migrated from Jittor core."""
def _torchmetrics_regression(torch):
    """MSE/MAE batch outputs and both floating input gradients, no parameters."""
    from torchmetrics import MeanAbsoluteError, MeanSquaredError

    class Metrics(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mse = MeanSquaredError()
            self.mae = MeanAbsoluteError()

        def forward(self, prediction, target):
            return torch.stack([self.mse(prediction, target), self.mae(prediction, target)])

    inputs = {"prediction": ("float32", (4, 8), None),
              "target": ("float32", (4, 8), None)}
    return Metrics(), inputs

CASES = {'torchmetrics_regression': (_torchmetrics_regression, ('torchmetrics',))}
