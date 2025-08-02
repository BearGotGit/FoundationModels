import os
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from jupyterlab_server.handlers import DEFAULT_TEMPLATE


# =========================
# KernelNet Model
# =========================
class BearNet(nn.Module):
    """
    Bear net takes the image of noise and seeks to reduce the amount of noise.
    Philosophy:
        Goal
            Take noisy image and use diffusion model to make an image w/ it
            (3, 28, 28) Jibber-jabber, all elems in [-1,1] ==> (3, 28, 28) MNIST in [-1,1]
            Renormalize MNIST out to [0, 255] for each channel.


        Image so use CNN-based model
            3 channels (R,B,and G), but 10 classes (0, 1, ..., and 9) so up the channels and reduce res
                Reduce res by taper and upped chans should enable model to learn highest level features
            Medium recommends UNet, but that's dumb b/c we start with noise;
                however, skip connects useful after some level of feature-building occurs;
                therefore, we make 3 taper-blocks. Each reduces dimension, ups channels.
                We provide neural nets between convolutions to enable better pattern recogn.
                The last taper-block passes skip connect to the first clarify-block.
            Hence,
                Taper 1, Taper 2 => ----------------------------------------=v
                                    Taper 3 => -----------------=v           v
                                                Neural Net => Clarify 1 => Clarify 2 => Clarify 3
            Output of clarify 3 is the generated image.


    TODO: Test whether or not that's how the thing learned
    """

    def __init__(self,
                 in_channels: int
                 ):
        """
        TODO: Might want add num_classes as arg
        Args:
            in_channels: Represents the number of input channels (eg. 3 for RBG image, 1 for grey-scale)
        """
        super().__init__()
        self.in_channels = in_channels

        # === CONV LAYERS ===
        # Use padding and kernel/stride to preserve and restore 28x28
        taper1 = nn.Conv2d(self.in_channels, 16, 4, stride=2, padding=1)  # 28x28 -> 14x14
        taper2 = nn.Conv2d(16, 32, 4, stride=2, padding=1)                # 14x14 -> 7x7
        taper3 = nn.Conv2d(32, 64, 3, stride=1, padding=1)                # 7x7 -> 7x7

        taper_out_dim = 64 * 7 * 7

        self.taper_blocks = nn.Sequential(
            taper1, taper2, taper3,
            # 2d -> net
            nn.Flatten(),  # Correctly flatten all but batch dim
            nn.Sigmoid(),
        )

        # === NN ===

        self.thinker = nn.Sequential(
            # hierarchical feature extraction (hope)
                nn.Linear(taper_out_dim, 256),
                nn.ReLU(inplace=True),

                nn.Linear(256, 128),
                nn.ReLU(inplace=True),

                nn.Linear(128, 64),
                nn.ReLU(inplace=True),

                nn.Linear(64, 16),
                nn.ReLU(inplace=True),

            # Building up
                nn.Linear(16, 64),
                nn.ReLU(inplace=True),

                nn.Linear(64, 128),
                nn.ReLU(inplace=True),

                nn.Linear(128, 256),
                nn.ReLU(inplace=True),

                nn.Linear(256, taper_out_dim),
                nn.ReLU(inplace=True),
        )

        # === CONV LAYERS ===
        unflatten = nn.Unflatten(1, (64, 7, 7))
        clarify1 = nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1)   # 7x7 -> 14x14
        clarify2 = nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1)   # 14x14 -> 28x28
        clarify3 = nn.ConvTranspose2d(16, self.in_channels, 3, stride=1, padding=1)    # 28x28 -> 28x28

        self.clarify_blocks = nn.Sequential(
            unflatten,
            clarify1,
            clarify2,
            clarify3,
            nn.Sigmoid(),
        )

        # === ALL LAYERS ===

        self.layers = nn.Sequential(
            self.taper_blocks,
            self.thinker,
            self.clarify_blocks,
        )

    def forward(self, x, label=None):
        return self.layers(x)

# =========================
# Model Save/Load
# =========================
DEFAULT_MODELS_DIR = "Models"

def model_name_scheme():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_name = os.path.join(DEFAULT_MODELS_DIR, f"model_{timestamp}.pt")
    return save_name

def save_model(model, optimizer, epoch, loss, save_name=None):
    os.makedirs(DEFAULT_MODELS_DIR, exist_ok=True)
    if save_name is None:
        save_name = model_name_scheme()
    else:
        # Only prepend models_dir if save_path is just a filename (no dir component)
        if not os.path.isabs(save_name) and os.path.dirname(save_name) == "":
            save_name = os.path.join(DEFAULT_MODELS_DIR, save_name)
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'loss': loss
    }, save_name)
    print(f"Model saved to {save_name}")
    return save_name

def load_model(model, optimizer, load_path):
    checkpoint = torch.load(load_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    print(f"Model loaded from {load_path}")
    return checkpoint.get('epoch', None), checkpoint.get('loss', None)

def model_samples(model: BearNet, num_samples: int, num_refinements_per_image: int):
    samples = []
    for i in range(num_samples):
        image = torch.rand(1, model.in_channels, 28, 28)
        with torch.no_grad():
            for t in range(num_refinements_per_image):
                image = model(image)
        samples.append(image)  # <-- ensure this is outside the refinement loop
    return samples


def save_snapshot(model, optimizer, epoch, loss, save_name=None, num_samples=10, num_refinements_per_sample=25):
    """
    Save the model and generate samples using the model. Samples are saved in a folder named after the model checkpoint.
    Args:
        model: The model to save and sample from
        optimizer: The optimizer
        epoch: Current epoch
        loss: Current loss
        save_name: Optional custom name for the model file
        num_samples: Number of samples to generate
        num_refinements_per_sample: Number of refinement steps per sample
    """
    model_path = save_model(model, optimizer, epoch, loss, save_name=save_name)
    base_dir = os.path.splitext(model_path)[0] + "_samples"
    os.makedirs(base_dir, exist_ok=True)
    model.eval()

    samples = model_samples(model, num_samples, num_refinements_per_sample)
    for i, sample in enumerate(samples):
        sample_path = os.path.join(base_dir, f"sample_{i}.pt")
        torch.save(sample, sample_path)

    print(f"Saved {num_samples} samples to {base_dir}")

# ===== TEST CODE =====

# net = BearNet(in_channels=3)
# jibber_jabber = 1. * torch.arange(3 * 28 * 28).reshape(1, 3, 28, 28)  # Add batch dimension
# mnist_digit = net.forward(jibber_jabber)
# print(mnist_digit.shape)