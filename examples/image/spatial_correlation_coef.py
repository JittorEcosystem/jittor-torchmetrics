"""Image spatial correlation, representative configuration.

Official workflow: ``examples/image/spatial_correlation_coef.py`` in
torchmetrics 1.7.4.  A Shepp-Logan phantom is transformed to a sinogram and
reconstructed exactly as in the gallery script; plotting is omitted.
"""
import json

import numpy as np
import torch
from skimage.data import shepp_logan_phantom
from skimage.transform import iradon, radon, rescale
from torchmetrics.image import SpatialCorrelationCoefficient

phantom = rescale(shepp_logan_phantom(), scale=512 / 400)
theta = np.linspace(0.0, 180.0, max(phantom.shape), endpoint=False)
sinogram = radon(phantom, theta=theta)
reconstruction = iradon(sinogram, theta=theta, circle=True)

phantom_tensor = torch.from_numpy(phantom).float().unsqueeze(0).unsqueeze(0)
reconstructed_tensor = torch.from_numpy(reconstruction).float().unsqueeze(0).unsqueeze(0)

metric = SpatialCorrelationCoefficient()
values = {
    "reconstruction": float(metric(preds=reconstructed_tensor, target=phantom_tensor)),
    "identity": float(metric(preds=phantom_tensor, target=phantom_tensor)),
}
print("RESULT_JSON " + json.dumps(
    {"metric": "SpatialCorrelationCoefficient", "tolerance": {"atol": 1e-5, "rtol": 1e-3}, "values": values},
    sort_keys=True,
))
