"""Preprocessing shared by training, evaluation, and inference.

FER2013 images are 48x48 grayscale. EfficientNetV2-S was pretrained on
3-channel ImageNet images, so every image is converted from 1-channel
grayscale to 3-channel by replicating the single channel, then resized
and normalized with the standard ImageNet mean/std that the pretrained
weights expect.

Design decisions (documented here so they are not "mysterious"):

- Image size: configurable via `image_size` (default 224). Torchvision's
  official EfficientNetV2-S weights recommend a 384x384 input, but that
  is expensive to train on CPU for a 48x48-native dataset with no extra
  real detail to gain from the larger canvas. 224x224 is used as the
  practical default; it is a hyperparameter, not a change to the model
  architecture, and can be overridden with `--image-size` in train.py.
- Grayscale -> 3-channel: done by `transforms.Grayscale(num_output_channels=3)`,
  which replicates the single channel three times. This is applied
  identically to the already-grayscale FER2013 image in both the train
  and eval pipelines below.
- Normalization: standard ImageNet mean/std (see IMAGENET_MEAN/STD
  below), matching what the pretrained EfficientNetV2-S backbone saw
  during its original pretraining.
- Train-time augmentation is deliberately mild so facial expressions are
  not distorted: small horizontal flip, small rotation, and a modest
  resized-crop scale range close to 1.0.
- Validation/test preprocessing is fully deterministic (resize + center
  crop + normalize only, no randomness).
"""

from __future__ import annotations

from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DEFAULT_IMAGE_SIZE = 224


def build_train_transforms(image_size: int = DEFAULT_IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.RandomResizedCrop(
                image_size, scale=(0.9, 1.0), ratio=(0.95, 1.05)
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=8),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_eval_transforms(image_size: int = DEFAULT_IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
