"""CPU-only adapter of the pinned CLEAR author's frozen extraction procedure.

No labels, fitted transforms, device choice, or alternate checkpoints are accepted.
The adapter is usable only after the intake and prospective parity gates pass.
"""
import hashlib
import inspect
import io
import platform
import sys

import numpy as np
from PIL import Image, features
import PIL
import torch
import torchvision
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode


def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torchvision.set_image_backend('PIL')
    torch.use_deterministic_algorithms(True)


def transform():
    return transforms.Compose([
        transforms.Resize(224, interpolation=InterpolationMode.BILINEAR, antialias=True),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
    ])


def decode(raw):
    # Equivalent to torchvision.datasets.folder.pil_loader, on ZIP member bytes.
    with Image.open(io.BytesIO(raw)) as image:
        return image.convert('RGB')


def load_encoder(raw):
    state = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Identity()
    status = model.load_state_dict(state, strict=True)
    assert not status.missing_keys and not status.unexpected_keys
    model.to('cpu')
    model.eval()
    model.requires_grad_(False)
    assert all(p.device.type == 'cpu' and not p.requires_grad for p in model.parameters())
    assert all(not m.training for m in model.modules())
    assert all(torch.isfinite(v).all().item() for v in state.values())
    record = dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                  state_entries=len(state), strict_loading=True,
                  parameters=sum(p.numel() for p in model.parameters()),
                  parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
                  buffer_bytes=sum(p.numel()*p.element_size() for p in model.buffers()),
                  device='cpu', evaluation_mode=True, trainable_parameters=0)
    return model, record


def environment():
    functions = [models.resnet50, torchvision.datasets.folder.pil_loader,
                 transforms.functional.resize, transforms.functional.center_crop,
                 transforms.functional.to_tensor, transforms.functional.normalize]
    return dict(python=sys.version, platform=platform.platform(), machine=platform.machine(),
                numpy=np.__version__, torch=torch.__version__, torchvision=torchvision.__version__,
                pillow=PIL.__version__, jpeg=features.version_codec('jpg'),
                libjpeg_turbo=features.version_feature('libjpeg_turbo') if features.check_feature('libjpeg_turbo') else None,
                torch_build=torch.__config__.show(), numerical_threads=torch.get_num_threads(),
                interop_threads=torch.get_num_interop_threads(), image_backend=torchvision.get_image_backend(),
                decoder='PIL.Image.open(bytes).convert(RGB); no EXIF orientation operation',
                resize='shorter edge 224, PIL bilinear, antialias=True (PIL bilinear always antialiases)',
                crop='torchvision CenterCrop(224), default rounding',
                normalization=dict(mean=[.485,.456,.406], std=[.229,.224,.225]),
                tensor='RGB uint8 / 255, CHW float32',
                source_hashes={f.__module__+'.'+f.__name__:hashlib.sha256(inspect.getsource(f).encode()).hexdigest() for f in functions})
