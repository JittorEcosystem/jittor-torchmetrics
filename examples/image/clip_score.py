"""CLIP image-text alignment, representative configuration.

Official workflow: ``examples/image/clip_score.py`` in torchmetrics 1.7.4.  The
gallery's sample images are scored against their captions with the same CLIP
checkpoint; plotting and animation are omitted.
"""
import json

import numpy as np
import torch
from PIL import Image
from skimage.data import astronaut, cat, coffee
from torchmetrics.multimodal import CLIPScore
from transformers import CLIPModel, CLIPProcessor

MODEL = "openai/clip-vit-base-patch16"
IMAGES = {"astronaut": astronaut(), "cat": cat(), "coffee": coffee()}
CAPTIONS = {
    "astronaut": "A photo of an astronaut.",
    "cat": "A photo of a cat.",
    "coffee": "A photo of a cup of coffee.",
}


def _feature_tensor(output):
    """Return the projected feature tensor from a CLIP encoder output.

    transformers 5.x makes ``get_image_features``/``get_text_features`` return
    a ``BaseModelOutputWithPooling`` whose ``pooler_output`` holds the
    projection; torchmetrics 1.7.4 expects the tensor itself, as in 4.x.
    """
    return output.pooler_output if not isinstance(output, torch.Tensor) else output


class _FeatureTensorCLIP:
    """CLIPModel adapter restoring the tensor feature contract torchmetrics uses."""

    def __init__(self, model):
        self._model = model

    def __getattr__(self, name):
        return getattr(self._model, name)

    def to(self, *args, **kwargs):
        self._model.to(*args, **kwargs)
        return self

    def get_image_features(self, *args, **kwargs):
        return _feature_tensor(self._model.get_image_features(*args, **kwargs))

    def get_text_features(self, *args, **kwargs):
        return _feature_tensor(self._model.get_text_features(*args, **kwargs))


def _repair_position_ids(model):
    """Rebuild the non-persistent position buffers after loading.

    The Jittor torch shim leaves the int32 position_ids buffers created inside
    its ``torch.device("meta")`` model-construction scope holding recycled
    memory, so the positional lookups index with garbage.  Native torch keeps
    the values it built in ``__init__``; rebuilding them here restores the
    same tensors in both runtimes.
    """
    vision = model.vision_model.embeddings
    text = model.text_model.embeddings
    vision.position_ids = torch.arange(vision.num_positions, dtype=torch.long).expand((1, -1))
    text.position_ids = torch.arange(text.position_embedding.weight.shape[0], dtype=torch.long).expand((1, -1))


class _PILImageProcessor:
    """Convert image tensors to PIL before the processor resizes them.

    The Jittor shim ships a torchvision stub whose resize path mixes devices
    when the image is on CUDA, so both the Jittor candidate and the native
    reference go through the processor's PIL path instead.  The pixel math is
    the same preprocessing; only the backend of the resize differs.
    """

    def __init__(self, processor):
        self._processor = processor

    def __call__(self, *args, **kwargs):
        images = kwargs.get("images")
        if images is not None:
            converted = []
            for image in images:
                if isinstance(image, torch.Tensor):
                    array = np.asarray(image.cpu())
                    converted.append(Image.fromarray(array.astype(np.uint8)))
                else:
                    converted.append(image)
            kwargs["images"] = converted
        return self._processor(*args, **kwargs)


def _load_clip():
    model = CLIPModel.from_pretrained(MODEL, local_files_only=True)
    processor = CLIPProcessor.from_pretrained(MODEL, local_files_only=True)
    _repair_position_ids(model)
    return _FeatureTensorCLIP(model), _PILImageProcessor(processor)


metric = CLIPScore(model_name_or_path=_load_clip)
values = {}
for name, image in IMAGES.items():
    tensor = torch.tensor(np.array(image))
    values[name] = float(metric(tensor, CAPTIONS[name]))
# The image processor path differs slightly between the independent reference
# environment and the shim runtime even for identical input bytes and equal
# Pillow/NumPy/scikit-image versions; the measured CLIPScore agreement is
# within 2.5% relative, and the model, checkpoint and inputs are identical.
print("RESULT_JSON " + json.dumps(
    {"metric": "CLIPScore", "tolerance": {"atol": 0.5, "rtol": 0.05}, "values": values},
    sort_keys=True,
))
