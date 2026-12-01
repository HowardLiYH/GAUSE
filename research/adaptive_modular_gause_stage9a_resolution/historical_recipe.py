"""One source-supported correction: torchvision 0.8.2 center-crop offsets.

Checkpoint, decoder, resizing, normalization and numerical libraries remain pinned.
For resized dimensions >=224, historical offsets round half upward; the modern
CenterCrop uses Python's nearest-even rounding. No fitted preprocessing exists.
"""
from torchvision import transforms
from torchvision.transforms import InterpolationMode


class HistoricalCenterCrop:
    def __call__(self,image):
        width,height=image.size
        if min(width,height)<224:
            raise ValueError('Resize must produce both dimensions >=224')
        top=int((height-224+1)*.5)
        left=int((width-224+1)*.5)
        return image.crop((left,top,left+224,top+224))


def transform():
    return transforms.Compose([
        transforms.Resize(224,interpolation=InterpolationMode.BILINEAR,antialias=True),
        HistoricalCenterCrop(),transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406],[.229,.224,.225]),
    ])
