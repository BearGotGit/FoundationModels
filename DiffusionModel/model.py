# FIXME: Not a "diffusion model" in the strict sense: there's no alphas, betas, square roots or gaussian noise specifically...
# This model is more of a "denoiser"

import os
import time
import torch
import torch.nn as nn


# =========================
# BearNet Model
# =========================
class BearNet(nn.Module):
    # Initialized with input of (batch, sample, dim1, dim2) in mind
    def __init__(self, in_channels=1):
        super().__init__()
        self.in_channels = in_channels

        # All parts use relu, last part sigmoid
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

        # Convolutions

        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=8, kernel_size=8) # -> B x 8 x 21 x 21
        self.conv2 = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=8) # -> B x 16 x 14 x 14
        self.conv3 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=8)  # -> B x 32 x 7 x 7

        flatten_size = 32 * 7 * 7
        self.flat = nn.Flatten()    # -> B x 1568

        self.conv = nn.Sequential(self.conv1, self.relu, self.conv2, self.relu, self.conv3, self.relu, self.flat)

        # Normal neural network

        hidden_layers = [64, 32, 16, 16, 32, 64, flatten_size] # -> B x 1568
        layers = []
        layer_input = flatten_size

        for h in hidden_layers:
            layers.append(nn.Linear(layer_input, h))
            layers.append(self.relu)
            # if use_dropout:
            #     layers.append(nn.Dropout(dropout_p))  # Dropout is its own layer
            layer_input = h

        self.mlp = nn.Sequential(*layers)

        # Unflatten & Super size

        self.unflat = nn.Unflatten(dim=1, unflattened_size=(32, 7, 7)) # -> B x 32 x 7 x 7
        self.deconv1 = nn.ConvTranspose2d(32, 16, kernel_size=8)
        self.deconv2 = nn.ConvTranspose2d(16, 8, kernel_size=8)
        self.deconv3 = nn.ConvTranspose2d(8, out_channels=in_channels, kernel_size=8) # -> B, in_chan, 28, 28

        self.deconv = nn.Sequential(self.unflat, self.deconv1, self.relu, self.deconv2, self.relu, self.deconv3, self.sigmoid)

    def forward(self, x):
        x = self.conv(x)
        x = self.mlp(x)
        x = self.deconv(x)

        # --- One-hot Encode Label ---
        # TODO: Add one-hot encoding to network architecture
        # label_onehot = torch.nn.functional.one_hot(label, num_classes=self.num_classes).float()
        # x = torch.cat([x, label_onehot], dim=1)

        return x


# =========================
# Model Save/Load
# =========================
def save_model(net: BearNet, path=None):
    if path is None:
        model_dir = "./model"
        os.makedirs(model_dir, exist_ok=True)
        time_sig = time.strftime("%F_%H-%M-%S")
        path = f"{model_dir}/{time_sig}.pth"
    torch.save(net, path)

    return path

def load_model(path: str):
    return torch.load(path)

def save_optimizer(optimizer):
    pass







# def save_model(model, optimizer, epoch, loss, save_dir="TrainedModels"):
#     os.makedirs(save_dir, exist_ok=True)
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     save_path = os.path.join(save_dir, f"model_{timestamp}.pt")
#     torch.save({
#         'model_state_dict': model.state_dict(),
#         'optimizer_state_dict': optimizer.state_dict(),
#         'epoch': epoch,
#         'loss': loss
#     }, save_path)
#     print(f"Model saved to {save_path}")
#     return save_path
#
#
# def load_model(model, optimizer, load_path):
#     checkpoint = torch.load(load_path)
#     model.load_state_dict(checkpoint['model_state_dict'])
#     optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
#     print(f"Model loaded from {load_path}")
#     return checkpoint.get('epoch', None), checkpoint.get('loss', None)