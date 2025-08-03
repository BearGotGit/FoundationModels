import ast
import os

import torch
from tqdm import tqdm
import argparse

from model import BearNet, save_model, load_model
from dataloader import get_mnist_loader

# =========================
# Diffusion Training Step
# =========================
def train_diffusion_step(model, optimizer, loss_fn, clean_img, label, noise_scale=0.15, num_classes=10):
    """
    Perform one diffusion training step for a single image.
    Adds Gaussian noise to the clean image, predicts the difference, and updates the model.
    Returns the total loss for this step.
    Args:
        model: the kernel network
        optimizer: optimizer for the model
        loss_fn: loss function (e.g., nn.MSELoss())
        clean_img: torch.Tensor, shape (1, 1, 28, 28)
        label: torch.Tensor, shape (1,) - the label for the image
        noise_scale: float, stddev of Gaussian noise
        num_classes: int, number of classes for one-hot encoding
    """
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()
    noisy_img = clean_img + torch.randn_like(clean_img) * noise_scale
    noisy_img = torch.clamp(noisy_img, 0.0, 1.0)
    diff_patch = clean_img - noisy_img
    if label.ndim == 0:
        label = label.unsqueeze(0)
    label_onehot = torch.nn.functional.one_hot(label, num_classes=num_classes).float()
    pred_diff = model(noisy_img, label_onehot)
    pred_diff = torch.clamp(pred_diff, 0.0, 1.0)
    loss = loss_fn(pred_diff, diff_patch)
    loss.backward()
    total_loss += loss.item()
    optimizer.step()
    return total_loss

# =========================
# Diffusion Sequence Training
# =========================
def train_diffusion_sequence(model, optimizer, loss_fn, noisy_images, label, num_classes=10):
    """
    Perform teacher-forcing training over a sequence of noisy images (diffusion trajectory).
    For each pair of consecutive noisy images, predict the difference and compute loss.
    Accumulate gradients and update after all steps.
    Returns the total loss for the sequence.
    Args:
        model: the kernel network
        optimizer: optimizer for the model
        loss_fn: loss function (e.g., nn.MSELoss())
        noisy_images: list of torch.Tensor, each shape (28, 28), ordered from least to most noisy
        label: torch.Tensor, shape (1,) - the label for the image
        num_classes: int, number of classes for one-hot encoding
    """
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()
    num_steps = len(noisy_images) - 1
    if label.ndim == 0:
        label = label.unsqueeze(0)
    label_onehot = torch.nn.functional.one_hot(label, num_classes=num_classes).float()
    # Iterate from most blurred to least
    for step in reversed(range(1, len(noisy_images))):
        input_img = noisy_images[step]
        target_img = noisy_images[step-1]
        # Ensure correct shape
        if input_img.ndim == 2:
            input_img = input_img.unsqueeze(0).unsqueeze(0)
        elif input_img.ndim == 3:
            input_img = input_img.unsqueeze(0)
        if target_img.ndim == 2:
            target_img = target_img.unsqueeze(0).unsqueeze(0)
        elif target_img.ndim == 3:
            target_img = target_img.unsqueeze(0)
        diff_patch_target = target_img - input_img
        pred_patch = model(input_img, label_onehot)
        loss = loss_fn(pred_patch, diff_patch_target)
        loss.backward()
        total_loss += loss.item()
    optimizer.step()
    return total_loss



# def train_diffusion_model(model, optimizer, loss_fn, dataloader, num_classes, epochs=1000, t=25, noise_scale=0.15,
#                           # save_path=None, epoch_snapshots=None, num_snapshot_samples=10, num_refinements_per_snapshot_sample_image=25
#                           ):
#     """
#     Train the model using a single random diffusion step per batch for efficiency.
#     """
#     for epoch in tqdm(range(epochs), desc='Training Progress', unit='epoch'):
#         try:
#             epoch_loss = 0.0
#             model.train()
#
#             for image, label in dataloader:
#                 # Sample a random diffusion step for each batch
#                 t_step = torch.randint(1, t+1, (1,)).item()
#                 noisy_img = image.clone()
#                 for _ in range(t_step):
#                     noise = torch.randn_like(image) * noise_scale
#                     noisy_img = torch.clamp(noisy_img + noise, 0.0, 1.0)
#                 loss = train_diffusion_step(model, optimizer, loss_fn, noisy_img, label, noise_scale=noise_scale, num_classes=num_classes)
#                 epoch_loss += loss
#             avg_loss = epoch_loss / len(dataloader)
#             print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}")
#
#            # # collect snapshot samples
#            #  if epoch_snapshots is not None and epoch+1 in epoch_snapshots:
#            #      save_snapshot(
#            #          model, optimizer, epoch+1, avg_loss,
#            #          num_samples=num_snapshot_samples,
#            #          num_refinements_per_sample=num_refinements_per_snapshot_sample_image
#            #      )
#
#
#         # except KeyboardInterrupt:
#         #     save_model(model, optimizer, epoch, avg_loss, save_name=save_path)
#         #     print("Training interrupted. Model saved.")
#         #     return
#
#     save_model(model, optimizer, epochs, avg_loss)
#     print("Training completed. Model saved.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--train_t', type=int, default=20, help='Number of diffusion steps for training')
    parser.add_argument('--save_path', type=str, default=None, help='Path to save model after/in training; otherwise uses default naming scheme')
    parser.add_argument('--rgb', action='store_true', help='Use RGB images (default: grayscale)')
    # parser.add_argument('--epoch_snapshots', type=str, help='Example: `[10, 100, 300]` to save progress at epochs 10, 100, and 300')
    args = parser.parse_args()

    # epoch_snapshots = None
    # if args.epoch_snapshots is not None:
    #     epoch_snapshots = ast.literal_eval(args.epoch_snapshots)

    dataloader = get_mnist_loader()
    model = BearNet(in_channels=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = torch.nn.MSELoss()

    # train_diffusion_model(model, optimizer, loss_fn, dataloader, num_classes=10, epochs=args.epochs, t=args.train_t, epoch_snapshots=epoch_snapshots)

    # =====
    # TRAIN
    # =====

    import matplotlib.pyplot as plt

    # Prepare interactive loss graph for live data
    plt.ion()

    fig, ax = plt.subplots()
    loss_line, = ax.plot([], [])

    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Live Training Loss')
    ax.legend()
    ax.grid(True)

    # Training loop
    model.train()

    losses = []

    for epoch in tqdm(range(args.epochs), desc='Training Progress', unit='epoch'):
        print(f"Epoch {epoch+1}/{args.epochs}")

        epoch_loss = 0.0

        for i, data in tqdm(enumerate(dataloader), total=len(dataloader), leave=False):
            image, label = data

            # Linear noise scheduler
            noise_steps = 10
            noises = [image]
            for _ in range(noise_steps):
                recent_image = noises[-1]

                noise_mask = torch.randn_like(recent_image)
                noised_image = recent_image + noise_mask
                clamp_noise_image = torch.clamp(recent_image, 0.0, 1.0)

                noises.append(clamp_noise_image)

            # Predict difference between images
            image_loss = 0.0

            for j in range(1, len(noises)):
                diff = noises[j] - noises[j-1]
                out = model(image, label)

                loss_fn = torch.nn.MSELoss()
                loss = loss_fn(out, diff)
                loss.backward()
                optimizer.step()

                # Reset grads for next iter
                loss_fn.zero_grad()

                # Track loss data
                image_loss += loss.detach().item()

            if i == 10:
                break

            epoch_loss += image_loss / (len(noises) - 1)

        epoch_loss = torch.rand(1).item()
        losses.append(epoch_loss)

        # Graph the loss data
        loss_line.set_data(range(len(losses)), losses)
        ax.relim()
        ax.autoscale_view()
        plt.pause(0.01)  # allow the plot to update (P.S. can't use `plt.draw`)

    plt.ioff()
    plt.show()

    print("Exiting trainer.py")