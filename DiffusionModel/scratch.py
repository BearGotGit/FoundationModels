import torch
from model import BearNet
from dataloader import mnist_loader

# net = BearNet(in_channels=1)
#
# optim = torch.optim.Adam(net.parameters())
#
# loss_fn = torch.nn.MSELoss()

# loader = mnist_loader(batch_size=B, train=True)
# batch_clean_imgs, batch_labels = next(iter(loader))

# MAKE NOISY IMAGES IN BATCHES
from trainer import make_batch_noisy_images, DEVICE

B = 3
N = 20
noise_factor = 0.2

mnist_dl = mnist_loader(batch_size=64)

foo_mnist = next(iter(mnist_dl))[0].to(DEVICE)
foo_noisy = make_batch_noisy_images(foo_mnist, n=N, noise_factor=noise_factor)

print(foo_mnist.shape)
print(foo_noisy.shape)

import matplotlib.pyplot as plt
import numpy as np

from mpl_toolkits.axes_grid1 import ImageGrid

# im1 = np.arange(100).reshape((10, 10))
im1 = foo_noisy[0][0][0].cpu().detach().numpy()
# im1 = foo_mnist[1][0].cpu().detach().numpy()
im2 = foo_mnist[0][0].cpu().detach().numpy()
# im3 = np.flipud(im1)
im4 = im2
im3 = im1
# im4 = np.fliplr(im2)

fig = plt.figure(figsize=(4., 4.))
grid = ImageGrid(fig, 111,  # similar to subplot(111)
                 nrows_ncols=(2, 2),  # creates 2x2 grid of Axes
                 axes_pad=0.1,  # pad between Axes in inch.
                 )

for ax, im in zip(grid, [im1, im2, im3, im4]):
    # Iterating over the grid returns the Axes.
    ax.imshow(im)

plt.show()


print("Done scratch file")

