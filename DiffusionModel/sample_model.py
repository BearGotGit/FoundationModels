import os

import torch
import argparse

from torch.utils.data import DataLoader

from model import BearNet, save_model, load_model
from trainer import train_diffusion_model
from dataloader import get_mnist_loader

if __name__ == "__main__":
    # =========================
    # CLI and Model Setup
    # =========================
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, default=None, help='Path to a trained model for testing')
    parser.add_argument('--t', type=int, default=20, help='Number of denoising steps for testing')
    parser.add_argument('--prompt', type=int, default=None, help='Digit label to generate during testing (0-9)')
    parser.add_argument('--rgb', action='store_true', help='Use RGB images (default: grayscale)')
    args = parser.parse_args()

    # =========================
    # Data Loading
    # =========================
    dataloader = get_mnist_loader()

    # =========================
    # Model Instantiation
    # =========================
    model = BearNet(
        in_channels=1,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = torch.nn.MSELoss()

    generated = sample_model(model, dataloader, args.t)

# Train: python diffusion_model.py --train --epochs 100
# Test: python diffusion_model.py --test --model_path TrainedModels/model_YYYYMMDD_HHMMSS.pt --t 20