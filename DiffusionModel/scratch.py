import torch
from model import BearNet
from dataloader import mnist_loader

from trainer import DEVICE
#
# import matplotlib.pyplot as plt
# import numpy as np
#
# from mpl_toolkits.axes_grid1 import ImageGrid
#
# im1 = np.arange(100).reshape((10, 10))
# im2 = im1
# im3 = np.flipud(im1)
# im4 = np.fliplr(im2)
#
# fig = plt.figure(figsize=(4., 4.))
# grid = ImageGrid(fig, 111,  # similar to subplot(111)
#                  nrows_ncols=(2, 2),  # creates 2x2 grid of Axes
#                  axes_pad=0.1,  # pad between Axes in inch.
#                  )
#
# for ax, im in zip(grid, [im1, im2, im3, im4]):
#     # Iterating over the grid returns the Axes.
#     ax.imshow(im)
#
#
# fig.savefig("./saved-here.pdf")
#
# # plt.show()
#
# print("Done scratch file")
#


















import matplotlib.pyplot as plt

fig, ax = plt.subplots()

ax.set_title("Training Loss Curve")
ax.set_xlabel("Epochs")
ax.set_ylabel("Loss")

e = 1
losses = [1, 0.8, 0.2, 0.1, 0.05]
line = ax.plot(list(range(e + 1)), losses[:2], 'tab:orange')

fig.savefig("losses.png")