import argparse
import torch
import matplotlib.pyplot as plt
from model import BearNet, load_model

def generate_images(model, num_images, device):
    model.eval()
    images = []
    for _ in range(num_images):
        x = torch.randn(1, 1, 28, 28, device=device)
        with torch.no_grad():
            img = model(x)
            img = torch.clamp(img, 0.0, 1.0)
            images.append(img.cpu().squeeze().numpy())
    return images

def show_images_grid(images, grid_size=5):
    fig, axs = plt.subplots(grid_size, grid_size, figsize=(8, 8))
    for i, ax in enumerate(axs.flat):
        ax.imshow(images[i], cmap='gray', vmin=0, vmax=1)
        ax.axis('off')
    plt.tight_layout()
    plt.show()

def main():
    parser = argparse.ArgumentParser(description="Sample images from a trained model.")
    parser.add_argument('--model_path', type=str, required=True, help='Path to the trained model')
    parser.add_argument('--device', type=str, default='cpu', help='Device to use (cpu or cuda)')
    args = parser.parse_args()

    device = torch.device(args.device)
    model = BearNet(in_channels=1).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device).state_dict())

    images = generate_images(model, 25, device)
    show_images_grid(images, grid_size=5)

if __name__ == "__main__":
    main()