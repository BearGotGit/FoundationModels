import os
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim


# =========================
# BearNet Model
# =========================
class BearNet(nn.Module):
    def __init__(self, num_classes=10, in_channels=1, conv_params=None,
                 # hidden_layers=None,
                 use_dropout=False, dropout_p=0.5):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        # --- Convolutional Layers ---
        if conv_params is None:
            conv_params = [
                {'out_channels': 16, 'kernel_size': 5, 'stride': 2, 'padding': 2},
                {'out_channels': 32, 'kernel_size': 5, 'stride': 2, 'padding': 2}
            ]
        self.convs = nn.ModuleList()
        prev_channels = in_channels
        for params in conv_params:
            self.convs.append(nn.Conv2d(prev_channels, params['out_channels'], kernel_size=params['kernel_size'], stride=params['stride'], padding=params['padding']))
            prev_channels = params['out_channels']
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()
        # Dummy forward to get flattened size
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, 28, 28)
            for conv in self.convs:
                dummy = self.relu(conv(dummy))
            self._flattened_size = dummy.numel()
        # --- Fully Connected Layers ---
        # if hidden_layers is None:
        hidden_layers = [64, 32, 16, 16, 32, 64]
        layers = []
        input_size = self._flattened_size + num_classes

        for h in hidden_layers:
            layers.append(nn.Linear(input_size, h))
            layers.append(self.relu)
            if use_dropout:
                layers.append(nn.Dropout(dropout_p))  # Dropout is its own layer
            input_size = h

        layers.append(nn.Linear(input_size, self._flattened_size))
        layers.append(self.relu)
        self.mlp = nn.Sequential(*layers)

        # --- Unflatten and Deconvolution ---
        with torch.no_grad():
            for h in range(1, 29):
                for w in range(1, 29):
                    if prev_channels * h * w == self._flattened_size:
                        self._unflatten_shape = (prev_channels, h, w)

        self.unflatten = nn.Unflatten(1, self._unflatten_shape)
        self.deconv1 = nn.ConvTranspose2d(prev_channels, 16, kernel_size=5, stride=2, padding=2, output_padding=1)
        self.relu2 = nn.ReLU()
        self.deconv2 = nn.ConvTranspose2d(16, in_channels, kernel_size=6, stride=2, padding=2, output_padding=0)

    def forward(self, x, label):
        # --- Convolutional Forward ---
        for conv in self.convs:
            x = self.relu(conv(x))
        x = self.flatten(x)
        # --- One-hot Encode Label ---
        # if label.ndim == 0:
        #     label = label.unsqueeze(0)
        # if label.dtype != torch.long:
        #     label = label.long()
        label_onehot = torch.nn.functional.one_hot(label, num_classes=self.num_classes).float()
        # if label_onehot.shape[0] != x.shape[0]:
        #     label_onehot = label_onehot.expand(x.shape[0], -1)
        x = torch.cat([x, label_onehot], dim=1)
        # --- Fully Connected Forward ---
        x = self.mlp(x)
        # --- Unflatten and Deconvolution ---
        x = self.unflatten(x)
        x = self.deconv1(x)
        x = self.relu2(x)
        x = self.deconv2(x)

        return x


# =========================
# Model Save/Load
# =========================
def save_model(model, optimizer, epoch, loss, save_dir="TrainedModels"):
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(save_dir, f"model_{timestamp}.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        # 'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'loss': loss
    }, save_path)
    print(f"Model saved to {save_path}")
    return save_path


def load_model(model, optimizer, load_path):
    checkpoint = torch.load(load_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    # optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    print(f"Model loaded from {load_path}")
    return checkpoint.get('epoch', None), checkpoint.get('loss', None)

# net = BearNet()
#
# from dataloader import get_mnist_loader
# loader = get_mnist_loader()
#
# for i, data in enumerate(loader):
#
#     img, lbl = data
#     out = net(img, lbl)
#
#     print(out)
#
#     if i == 1:
#         break
#
# save_name = save_model(net, None, 1, 1)
#
# print('saved_model')
#
# net2 = BearNet()
# load_model(net2, None, save_name)
#
# assert net.state_dict(), net2.state_dict()
#
# print("Exiting model.py")