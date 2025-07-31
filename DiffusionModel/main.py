import torch
import matplotlib.pyplot as plt
from mnist import MnistDataloader, color_mnist_image
from model import KernelNet, save_model, load_model
from trainer import train_overfit
from os.path import join
import os
from datetime import datetime
import numpy as np

# =========================
# Data Loading
# =========================
data_directory = './mnist'
training_images_filepath = join(data_directory, 'train-images.idx3-ubyte')
training_labels_filepath = join(data_directory, 'train-labels.idx1-ubyte')
test_images_filepath = join(data_directory, 't10k-images.idx3-ubyte')
test_labels_filepath = join(data_directory, 't10k-labels.idx1-ubyte')

mnist_dataloader = MnistDataloader(training_images_filepath, training_labels_filepath, test_images_filepath, test_labels_filepath)
(_, _), (test_x, test_y) = mnist_dataloader.load_data()

color_map = {0: (255,0,0), 1: (0,255,0), 2: (0,0,255), 3: (255,255,0), 4: (255,0,255), 5: (0,255,255), 6: (128,0,128), 7: (255,128,0), 8: (0,128,255), 9: (128,128,128)}

# =========================
# CLI and Model Setup
# =========================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--test', action='store_true', help='Test the model')
    parser.add_argument('--model_path', type=str, default=None, help='Path to a trained model for testing')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs for training')
    parser.add_argument('--t', type=int, default=20, help='Number of denoising steps for testing')
    parser.add_argument('--train_t', type=int, default=20, help='Number of blur steps for training')
    parser.add_argument('--test_label', type=int, default=None, help='Digit label to generate during testing (0-9)')
    parser.add_argument('--rgb', action='store_true', help='Use RGB images (default: grayscale)')
    parser.add_argument('--num_train_images', type=int, default=1, help='Number of images to use for training (default: 1)')
    parser.add_argument('--batch_size', type=int, default=1, help='Batch size for training')
    parser.add_argument('--conv_layers', type=str, default=None, help='Convolution layers as list of dicts')
    parser.add_argument('--hidden_layers', type=str, default=None, help='Hidden layers as comma-separated list')
    parser.add_argument('--dropout', type=float, default=0.0, help='Dropout probability (0 disables dropout)')
    args = parser.parse_args()

    # Parse conv_layers and hidden_layers from CLI
    conv_params = None
    if args.conv_layers:
        import ast
        conv_params = ast.literal_eval(args.conv_layers)
    hidden_layers = None
    if args.hidden_layers:
        hidden_layers = [int(x) for x in args.hidden_layers.split(",")]
    use_dropout = args.dropout > 0.0

    # =========================
    # Data Preparation
    # =========================
    if args.rgb:
        images = []
        for i in range(args.num_train_images):
            img_gray = test_x[i]
            label = test_y[i]
            rgb_img_np = color_mnist_image(img_gray, label, color_map, normalize=True)
            images.append(rgb_img_np)
        images = torch.tensor(np.stack(images), dtype=torch.float32)  # (N, 3, 28, 28)
        in_channels = 3
    else:
        images = torch.tensor(test_x[:args.num_train_images], dtype=torch.float32).unsqueeze(1) / 255.0  # (N, 1, 28, 28)
        in_channels = 1
    labels = torch.tensor(test_y[:args.num_train_images], dtype=torch.long)

    # =========================
    # Model Instantiation
    # =========================
    model = KernelNet(
        num_classes=10,
        in_channels=in_channels,
        conv_params=conv_params,
        hidden_layers=hidden_layers,
        use_dropout=use_dropout,
        dropout_p=args.dropout
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = torch.nn.MSELoss()

    # =========================
    # Training
    # =========================
    if args.train:
        train_overfit(model, optimizer, loss_fn, images, labels, epochs=args.epochs, t=args.train_t)
        save_model(model, optimizer, args.epochs, 0.0)

    # =========================
    # Testing
    # =========================
    if args.test:
        if args.model_path is not None:
            load_model(model, optimizer, args.model_path)
        if args.test_label is not None:
            test_label = torch.tensor([args.test_label], dtype=torch.long)
        else:
            test_label = torch.tensor([test_y[0]], dtype=torch.long)
        if args.rgb:
            rgb_img_np = color_mnist_image(test_x[0], test_y[0], color_map, normalize=True)
            test_img = torch.tensor(rgb_img_np, dtype=torch.float32)  # shape (3, 28, 28)
        else:
            test_img = torch.tensor(test_x[0], dtype=torch.float32).unsqueeze(0) / 255.0  # shape (1, 28, 28)
        # One-hot encode label for model
        test_denoise(model, test_img, test_label, t=args.t, start_from_noise=True, images_per_row=5, scrollable=True)


# Train: python diffusion_model.py --train --epochs 100
# Test: python diffusion_model.py --test --model_path TrainedModels/model_YYYYMMDD_HHMMSS.pt --t 20