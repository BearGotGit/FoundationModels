import ast
import os

import torch
from tqdm import tqdm
import argparse

from model import BearNet, save_model, load_model
from dataloader import mnist_loader

DEVICE = torch.device('mps' if torch.has_mps else 'cpu')

def make_batch_noisy_images(batch_clean_imgs, n, noise_factor):
    """
    Linear noise scheduler performed in batch
    Expects images like [B, channels, 28, 28]

    Args:
        batch_clean_imgs:
        n: Number of noisy images to generate
        noise_factor:

    Returns: Noisy images like [B, N, channels, 28, 28]

    """
    batch_clean_imgs.to(DEVICE)

    # Prep N copies of original image in batch --> [B, N, 1, 28, 28]
    batch_N_clean_imgs = batch_clean_imgs.unsqueeze(1).expand(-1, n, -1, -1, -1)
    batch_N_clean_imgs = batch_N_clean_imgs.to(DEVICE)
    # print(batch_N_clean_imgs.device)

    # Make N noises in batch --> [B, N, 1, 28, 28]
    batch_N_noise = noise_factor * torch.randn_like(batch_N_clean_imgs, device=DEVICE)
    # print(batch_N_noise.device)

    # Factors for batch noises (N=0 no noise, N>0 more noise)
    # [B, N, 1, 28, 28] --> [B, N, 1, 28, 28]
    #                       [B, N, 1, 1, 1]
    # Broadcast times to increase noise along relevant axis
    times = torch.arange(n, device=DEVICE).reshape(1, n, 1, 1, 1)
    batch_linear_noise = times * batch_N_noise

    batch_noisy_imgs = batch_N_clean_imgs + batch_linear_noise  # [B, N, 1, 28, 28]
    # print(batch_noisy_imgs.shape, batch_noisy_imgs)

    # Clamp images to stay in bounds [0,1]
    batch_noisy_imgs = torch.clamp(batch_noisy_imgs, 0, 1)

    return batch_noisy_imgs

# =========================
# Diffusion Training Step
# =========================
def train_diffusion_step(model, optimizer, loss_fn, clean_img, noise_scale=0.15,
                         # label, num_classes=10
                         ):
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

    # label_onehot = torch.nn.functional.one_hot(label, num_classes=num_classes).float()
    # pred_diff = model(noisy_img, label_onehot)
    # pred_diff = torch.clamp(pred_diff, 0.0, 1.0)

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

    model = BearNet(in_channels=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # train_diffusion_model(model, optimizer, loss_fn, dataloader, num_classes=10, epochs=args.epochs, t=args.train_t, epoch_snapshots=epoch_snapshots)

    # =====
    # TRAIN
    # =====


    # Training vars
    checkpoints = [1, 100, 200, 300]
    noise_strength = 0.1
    num_train_data = 1

    # Data
    dataloader = mnist_loader(batch_size=64)

    hardcoded_image, hardcoded_label = next(iter(dataloader))

    # Device & model
    DEVICE = torch.device('cpu')
    print(f"Using device: {DEVICE}")
    model = BearNet(in_channels=1).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Prepare interactive loss graph for live data
    import matplotlib.pyplot as plt
    plt.ion()

    fig, ax = plt.subplots()
    loss_line, = ax.plot([], [])

    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Live Training Loss')
    ax.legend()
    ax.grid(True)

    # Training loop
    loss_fn = torch.nn.MSELoss()

    model.train()
    losses = []

    for epoch in tqdm(range(args.epochs), desc='Training Progress', unit='epoch'):
        print(f"Epoch {epoch+1}/{args.epochs}")

        epoch_loss = 0.0

        for i, data in tqdm(enumerate(dataloader), total=len(dataloader), leave=False):
            #     TODO: Terminate prematurely (train on only some of data)
            if i > num_train_data:
                break

            # FIXME:
            image, label = (hardcoded_image, hardcoded_label)
            image = image.to(DEVICE)
            label = label.to(DEVICE)

            optimizer.zero_grad()
            # Linear noise scheduler
            noise_steps = 25
            noises = [image]
            for _ in range(noise_steps):
                recent_image = noises[-1]

                noise_mask = noise_strength * torch.randn_like(recent_image)
                noised_image = recent_image + noise_mask
                clamp_noise_image = torch.clamp(noised_image, 0.0, 1.0)

                noises.append(clamp_noise_image)

            # Train on difference between images
            num_diffs = len(noises) - 1
            image_losses = []
            for j in range(num_diffs):
                # Calc loss
                diff = noises[j+1] - noises[j]
                out = model(image, label)
                loss = loss_fn(out, diff)
                image_losses.append(loss)

                # Grads, optim
                loss.backward()
                optimizer.step()

            # Track loss across epochs
            epoch_loss += sum(image_losses)

        # Checkpoints
        if epoch in checkpoints:
            save_model(model, optimizer, epoch, epoch_loss)

        # Graph the loss data
        losses.append(epoch_loss.item())
        loss_line.set_data(range(len(losses)), losses)
        ax.relim()
        ax.autoscale_view()
        plt.pause(0.01)  # allow the plot to update (P.S. can't use `plt.draw`)

    # Completed training
    save_model(model, optimizer, args.epochs, losses[-1])

    # Clean up
    plt.ioff()
    plt.show()
    print("Exiting trainer.py")