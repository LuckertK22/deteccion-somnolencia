"""
CNN ligera para clasificar el estado del ojo (abierto / cerrado).

Arquitectura (entrada 1x48x48, escala de grises):
    [Conv3x3-BN-ReLU] x2 (32)  -> MaxPool  -> 24x24
    [Conv3x3-BN-ReLU] x2 (64)  -> MaxPool  -> 12x12
    [Conv3x3-BN-ReLU] x2 (128) -> MaxPool  ->  6x6
    Global Average Pooling -> Dropout(0.3) -> Linear(128 -> 1)
Salida: un logit; sigmoid(logit) = p(ojo cerrado).
"""
import numpy as np
import torch
import torch.nn as nn

import config as C


def _block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class EyeCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(_block(1, 32), _block(32, 64), _block(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


def to_tensor(eyes_uint8: np.ndarray) -> torch.Tensor:
    """(N,48,48) uint8 -> (N,1,48,48) float normalizado a [-1, 1]."""
    x = torch.from_numpy(eyes_uint8).float().unsqueeze(1) / 255.0
    return (x - 0.5) / 0.5


class EyeStateClassifier:
    """Envoltura para inferencia en tiempo real."""

    def __init__(self, weights=C.CNN_WEIGHTS):
        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.model = EyeCNN()
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, eyes: list[np.ndarray]) -> np.ndarray:
        """Devuelve p(cerrado) para cada recorte 48x48."""
        if not eyes:
            return np.zeros(0, dtype=np.float32)
        logits = self.model(to_tensor(np.stack(eyes)))
        return torch.sigmoid(logits).numpy()
