import os
from pathlib import Path
from urllib.request import urlopen

import torch
from tqdm import tqdm

from models.cifar_resnet import CIFARResNet
from models.resnet9 import ResNet9

RELEASE_BASE_URL = "https://github.com/Spitamo/fedbagsafe/releases/download/v1.0.0"


class ModelFactory:
    """factory for creating and loading models"""

    CHECKPOINT_PATHS = {  # noqa: RUF012
        'femnist': 'femnist-stable-epoch.05-val_acc.0.67.ckpt',
        'fashionmnist': 'fashionmnist1.ckpt',
        'cifar100': 'cifar100.ckpt',
        'cifar10': 'cifar10.pth'
    }

    @staticmethod
    def create_model(model_name: str, num_classes: int,
                     dataset_mode: str = None, dropout: float = 0.3):
        """create model based on name and dataset"""
        if model_name == 'resnet9':
            if dataset_mode == 'femnist':
                from models.resnet9_femnist import ResNet9Femnist
                return ResNet9Femnist(num_classes=num_classes, dropout=dropout)
            elif dataset_mode == 'fashionmnist':
                from models.resnet9_fashionmnist import ResNet9FashionMNIST
                return ResNet9FashionMNIST(num_classes=num_classes, dropout=dropout)
            elif dataset_mode in ['cifar10', 'cifar100']:
                return CIFARResNet(num_classes=num_classes)
            else:
                return ResNet9(num_classes=num_classes, dropout=dropout)
        elif model_name == 'cifar_resnet':
            return CIFARResNet(num_classes=num_classes)
        else:
            raise ValueError(f"Unknown model: {model_name}")

    @staticmethod
    def _download_checkpoint(filename: str, destination: Path):
        """auto-download checkpoint from github Release assets"""
        destination.parent.mkdir(parents=True, exist_ok=True)
        url = f"{RELEASE_BASE_URL}/{filename}"
        temp_path = destination.with_suffix(destination.suffix + ".part")

        try:
            with urlopen(url) as response:
                total_size = int(response.headers.get("Content-Length", 0))
                with open(temp_path, "wb") as f, tqdm(
                    total=total_size or None,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=f"Downloading {filename}",
                ) as progress:
                    while chunk := response.read(1024 * 1024):
                        f.write(chunk)
                        progress.update(len(chunk))
            temp_path.replace(destination)
        except Exception as e:
            temp_path.unlink(missing_ok=True)
            raise FileNotFoundError(
                f"Failed to download checkpoint from {url}. "
                f"Ensure v1.0.0 release assets are uploaded."
            ) from e

    @staticmethod
    def load_pretrained_model(
        model_name: str,
        dataset_mode: str,
        num_classes: int,
        checkpoint_dir: str = './checkpoints',
        dropout: float = 0.3
    ):
        """load pretrained model from checkpoint"""
        checkpoint_path = ModelFactory._get_checkpoint_path(
            dataset_mode,
            checkpoint_dir
        )

        if not checkpoint_path:
            raise ValueError(f"No checkpoint configured for dataset: {dataset_mode}")

        # Download from github Release if missing or if it is an unpulled Git LFS pointer (<1KB)
        if not os.path.exists(checkpoint_path) or os.path.getsize(checkpoint_path) < 2048:
            checkpoint_name = ModelFactory.CHECKPOINT_PATHS[dataset_mode]
            target_path = Path(checkpoint_dir) / checkpoint_name
            ModelFactory._download_checkpoint(checkpoint_name, target_path)
            checkpoint_path = str(target_path)

        if checkpoint_path.endswith('.ckpt'):
            if dataset_mode == 'femnist':
                from models.resnet9_femnist import ResNet9Femnist
                model = _load_lightning_checkpoint(
                    ResNet9Femnist,
                    checkpoint_path,
                    num_classes
                )
            elif dataset_mode == 'fashionmnist':
                from models.resnet9_fashionmnist import ResNet9FashionMNIST
                model = _load_lightning_checkpoint(
                    ResNet9FashionMNIST,
                    checkpoint_path,
                    num_classes
                )
            elif dataset_mode in ['cifar10', 'cifar100']:
                model = _load_lightning_checkpoint(
                    CIFARResNet,
                    checkpoint_path,
                    num_classes
                )
            else:
                model = _load_lightning_checkpoint(
                    ResNet9,
                    checkpoint_path,
                    num_classes
                )
        else:
            model = ModelFactory.create_model(
                model_name,
                num_classes,
                dataset_mode,
                dropout
            )
            state_dict = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
            model.load_state_dict(state_dict)

        print(f"Loaded pretrained model from {checkpoint_path}")
        return model

    @staticmethod
    def _get_checkpoint_path(dataset_mode: str, checkpoint_dir: str) -> str:
        """get checkpoint path for dataset"""
        checkpoint_name = ModelFactory.CHECKPOINT_PATHS.get(dataset_mode)

        if not checkpoint_name:
            return None

        possible_paths = [
            os.path.join(checkpoint_dir, checkpoint_name),
            checkpoint_name,
            os.path.join('.', checkpoint_name),
        ]

        for path in possible_paths:
            if os.path.exists(path):
                return path

        return possible_paths[0]

    @staticmethod
    def get_layers_to_freeze(model_name: str = None, dataset_mode: str = None):
        """get trainable head layers kept unfrozen per dataset"""
        if not dataset_mode:
            return []

        if dataset_mode in ['cifar10', 'cifar100']:
            return [
                "features.7.0.conv1.weight",
                "features.7.0.conv2.weight",
                "features.7.0.conv3.weight",
                "features.7.0.downsample.0.weight",
                "features.7.1.conv1.weight",
                "features.7.1.conv2.weight",
                "features.7.1.conv3.weight",
                "features.7.2.conv1.weight",
                "features.7.2.conv2.weight",
                "features.7.2.conv3.weight",
                "fc.1.weight",
                "fc.1.bias",
            ]
        elif dataset_mode == 'femnist':
            return [
                "conv3.0.weight", "conv3.1.weight", "conv3.1.bias",
                "conv4.0.weight", "conv4.1.weight", "conv4.1.bias",
                "res2.0.0.weight", "res2.0.1.weight", "res2.0.1.bias",
                "res2.1.0.weight", "res2.1.1.weight", "res2.1.1.bias",
                "classifier.2.weight", "classifier.2.bias",
                "classifier.5.weight", "classifier.5.bias",
            ]
        elif dataset_mode == 'fashionmnist':
            return [
                "conv4.0.weight",
                "conv4.1.weight",
                "conv4.1.bias",
                "res2.0.0.weight",
                "res2.0.1.weight",
                "res2.0.1.bias",
                "res2.1.0.weight",
                "res2.1.1.weight",
                "res2.1.1.bias",
                "classifier.2.weight",
                "classifier.2.bias",
                "classifier.3.weight",
                "classifier.3.bias",
                "classifier.6.weight",
                "classifier.6.bias",
                "classifier.7.weight",
                "classifier.7.bias",
                "classifier.10.weight",
                "classifier.10.bias",
            ]
        else:
            return []

    @staticmethod
    def get_layers_to_aggregate(model_name: str = None, dataset_mode: str = None):
        """get head layers for aggregation"""
        return ModelFactory.get_layers_to_freeze(model_name, dataset_mode)

    @staticmethod
    def freeze_except_classifier(model, dataset_mode: str):
        """freeze all layers except head layers"""
        for param in model.parameters():
            param.requires_grad = False

        layers_to_unfreeze = ModelFactory.get_layers_to_freeze(
            dataset_mode=dataset_mode
        )

        for name, param in model.named_parameters():
            if name in layers_to_unfreeze:
                param.requires_grad = True


def _load_lightning_checkpoint(
    model_class,
    checkpoint_path: str,
    num_classes: int,
    map_location: str = 'cpu'
):
    """load lightning checkpoint"""
    return model_class.load_from_checkpoint(
        checkpoint_path,
        num_classes=num_classes,
        map_location=map_location
    )