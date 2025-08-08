# FIXME: Not a "diffusion model" in the strict sense: there's no alphas, betas, square roots or gaussian noise specifically...
# This model is more of a "denoiser"

import os
import time
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# FIXME: TESTING
DEVICE = torch.device('mps' if torch.has_mps else 'cpu')
# DEVICE = torch.device('cpu')

# =========================
# BearNet Model
# =========================
class BearNet(nn.Module):
    # Initialized with input of (batch, sample, dim1, dim2) in mind
    def __init__(self, in_channels=1):
        super().__init__()
        self.in_channels = in_channels

        # All parts use relu, last part sigmoid
        self.relu = nn.ReLU().to(DEVICE)
        self.sigmoid = nn.Sigmoid().to(DEVICE)

        # Convolutions

        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=8, kernel_size=3, device=DEVICE) # -> B x 8 x 26 x 26
        self.conv2 = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, device=DEVICE) # -> B x 16 x 24 x 24
        self.conv3 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=5, device=DEVICE)  # -> B x 32 x 20 x 20
        self.conv4 = nn.Conv2d(in_channels=32, out_channels=32, kernel_size=5, device=DEVICE)  # -> B x 32 x 16 x 16
        self.conv5 = nn.Conv2d(in_channels=32, out_channels=32, kernel_size=7, device=DEVICE)  # -> B x 32 x 10 x 10
        self.conv6 = nn.Conv2d(in_channels=32, out_channels=32, kernel_size=7, device=DEVICE)  # -> B x 32 x 4 x 4

        # FIXME 2 (prequel): this can be calculated at runtime
        flatten_size = 32 * 4 * 4
        self.flat = nn.Flatten().to(DEVICE)    # -> B x (flatten_size)

        # FIXME: 1, convolution layers accept predictable parameters and stack in a sequential here.
        self.conv = nn.Sequential(self.conv1, self.conv2, self.conv3, self.conv4, self.conv5, self.conv6, self.flat).to(DEVICE)

        # Normal neural network

        # FIXME: 2, hidden layers pretty much are just linears separated by ReLUs, so we could pass array of ints
        hidden_layers = [64, 32, 16, 16, 32, 64, flatten_size] # -> B x 1568
        layers = []
        layer_input = flatten_size

        for h in hidden_layers:
            layers.append(nn.Linear(layer_input, h, device=DEVICE))
            layers.append(self.relu)
            # if use_dropout:
            #     layers.append(nn.Dropout(dropout_p))  # Dropout is its own layer
            layer_input = h

        self.mlp = nn.Sequential(*layers).to(DEVICE)

        # Unflatten & Super size

        # FIXME 3: Could do similar as convolution part, but idk what's optimal here...
        # ... Unflatten dim should be last network out, I know that if literally put opposite order of conv, then it can recover dimension 100%, but idk equations otherwise
        # Here's what I did
        # ... unflattened size is obtained from shape of out of last conv layer
        # ... make copy of conv layers in order
        # ... flip order
        # ... took in and out channels for each conv, flipped for each conv
        # Should work

        self.unflat = nn.Unflatten(dim=1, unflattened_size=(32, 4, 4)).to(DEVICE) # -> B x 32 x 4 x 4
        # self.deconv1 = nn.ConvTranspose2d(32, 16, kernel_size=8, device=DEVICE)
        # self.deconv2 = nn.ConvTranspose2d(16, 8, kernel_size=8, device=DEVICE)
        # self.deconv3 = nn.ConvTranspose2d(8, out_channels=in_channels, kernel_size=8, device=DEVICE) # -> B, in_chan, 28, 28

        self.deconv1 = nn.ConvTranspose2d(in_channels=32, out_channels=32, kernel_size=7, device=DEVICE)  # -> B x 32 x 4 x 4
        self.deconv2 = nn.ConvTranspose2d(in_channels=32, out_channels=32, kernel_size=7, device=DEVICE)  # -> B x 32 x 10 x 10
        self.deconv3 = nn.ConvTranspose2d(in_channels=32, out_channels=32, kernel_size=5, device=DEVICE)  # -> B x 32 x 16 x 16
        self.deconv4 = nn.ConvTranspose2d(in_channels=32, out_channels=16, kernel_size=5, device=DEVICE)  # -> B x 32 x 20 x 20
        self.deconv5 = nn.ConvTranspose2d(in_channels=16, out_channels=8, kernel_size=3, device=DEVICE)  # -> B x 16 x 24 x 24
        self.deconv6 = nn.ConvTranspose2d(in_channels=8, out_channels=in_channels, kernel_size=3, device=DEVICE)  # -> B x 8 x 26 x 26

        self.deconv = nn.Sequential(self.unflat, self.deconv1, self.deconv2, self.deconv3, self.deconv4, self.deconv5, self.deconv6, self.sigmoid).to(DEVICE)

    # FIXME 4: It's clear pattern's pretty easy if just conv, mlp, and deconv. I think that's a general pattern b/c we go from picture dim to deep net to picture dim again.
    # ... Might want to think as a "compressor", "net", and "decompressor"
    def forward(self, x):
        # x is [B, channels, 28, 28]
        x = self.conv(x)
        x = self.mlp(x)
        x = self.deconv(x)
        return x

        # --- One-hot Encode Label ---
        # FIXME 5: Add one-hot encoding to network architecture
        # label_onehot = torch.nn.functional.one_hot(label, num_classes=self.num_classes).float()
        # x = torch.cat([x, label_onehot], dim=1)



# =========================
# Model Save/Load
# =========================
MODEL_DIR = "./models"

# FIXME 5: Saves should also save a yaml to recreate training conditions (maybe in trainer.py)
# ... As well as a yaml for the model architecture

def save_model(net: BearNet, path=None):
    if path is None:
        os.makedirs(MODEL_DIR, exist_ok=True)
        time_sig = time.strftime("%F_%H-%M-%S")
        path = f"{MODEL_DIR}/{time_sig}.pth"
    torch.save(net, path)

    return path

def save_model_and_graph(model: BearNet, graph, model_dir=None):
    # FIXME: More clever model save name?
    model_path = os.path.join(MODEL_DIR, "model.pth")
    graph_path = os.path.join(MODEL_DIR, "graph.svg")

    if model_dir is None:
        time_sig = time.strftime("%F_%H-%M-%S")
        both_path = os.path.join(MODEL_DIR, time_sig)
        os.makedirs(both_path, exist_ok=False)
        model_path = os.path.join(both_path, "model.pth")
        graph_path = os.path.join(both_path, "graph.svg")

    torch.save(model, model_path)
    plt.savefig(graph_path)

    print(f"Model saved \"{model_path}\" and graph saved \"{graph_path}\"")

    return model_path, graph_path

def load_model(path: str):
    return torch.load(path)

def save_optimizer(optimizer):
    pass