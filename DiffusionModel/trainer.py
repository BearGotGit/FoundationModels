import torch
from tqdm import tqdm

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



def train_diffusion_model(model, optimizer, loss_fn, images, labels, epochs=1000, t=25, window_size=4, stride=2, noise_scale=0.15, num_classes=10):
    """
    Overfit the model on a small set of images using teacher-forcing diffusion steps.
    Shows a progress bar for epoch progress.
    Args:
        model, optimizer, loss_fn: as before
        images: torch.Tensor, shape (N, C, 28, 28)
        labels: torch.Tensor, shape (N,) - the labels for the images
        epochs: number of epochs
        t: number of diffusion steps
        window_size, stride, noise_scale: as before
        num_classes: int, number of classes for one-hot encoding
    """
    for epoch in tqdm(range(epochs), desc='Training Progress', unit='epoch'):
        total_loss = 0.0
        for idx in range(images.shape[0]):
            img = images[idx]
            label = labels[idx]
            noisy_imgs = [img]
            for step in range(1, t+1):
                noise = torch.randn_like(img) * noise_scale
                noisy_img = noisy_imgs[-1] + noise
                noisy_img = torch.clamp(noisy_img, 0.0, 1.0)
                noisy_imgs.append(noisy_img)
            loss = train_diffusion_sequence(model, optimizer, loss_fn, noisy_imgs, label, num_classes=num_classes)
            total_loss += loss
        avg_loss = total_loss / images.shape[0]
        print(f"Epoch {epoch+1}/{epochs}, Avg Loss: {avg_loss:.6f}")
