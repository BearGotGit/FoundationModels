import torch
import argparse
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import numpy as np

from model import BearNet, load_model

def generate_images(model, t, label, device):
    model.eval()
    images = []
    # Start from random noise
    x = torch.randn(1, 1, 28, 28, device=device)
    if label is None:
        label = torch.tensor([0], device=device)
    elif not torch.is_tensor(label):
        label = torch.tensor([label], device=device)
    current = x.clone()
    images.append(current.detach().cpu().numpy()[0, 0])
    for i in range(t):
        with torch.no_grad():
            diff = model(current, label)
            diff = torch.clamp(diff, -1.0, 1.0)
            current = current + diff
            current = torch.clamp(current, 0.0, 1.0)
            images.append(current.detach().cpu().numpy()[0, 0])
    return images

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, help='Path to a trained model for testing')
    parser.add_argument('--t', type=int, default=20, help='Number of denoising steps for testing')
    parser.add_argument('--label', type=int, default=0, help='Digit label to generate during testing (0-9)')
    args = parser.parse_args()

    device = torch.device('cpu')
    model = BearNet(in_channels=1).to(device)
    load_model(model, None, args.model_path)

    images = generate_images(model, args.t, args.label, device)

    # --- Matplotlib slider UI ---
    fig, ax = plt.subplots()
    plt.subplots_adjust(bottom=0.2)
    img_disp = ax.imshow(images[0], cmap='gray', vmin=0, vmax=1)
    ax.set_title('Diffusion Step: 0')
    ax.axis('off')

    ax_slider = plt.axes([0.2, 0.05, 0.6, 0.03])
    slider = Slider(ax_slider, 'Step', 0, len(images)-1, valinit=0, valstep=1)

    def update(val):
        idx = int(slider.val)
        img_disp.set_data(images[idx])
        ax.set_title(f'Diffusion Step: {idx}')
        fig.canvas.draw_idle()

    slider.on_changed(update)
    plt.show()


# Test: python sample_model.py --test --model_path TrainedModels/model_YYYYMMDD_HHMMSS.pt --t 20