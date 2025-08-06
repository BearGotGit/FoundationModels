# from model import *
#
# net = BearNet(in_channels=1)
#
#
# x = torch.randn(1, 1, 28, 28)
# y_hat = net.forward(x)
#
# print(y_hat)
# print(y_hat.shape)
#
# save_model(net)

# import os

# from DiffusionModel.model import BearNet, save_model, load_model
#
# net = BearNet(in_channels=1)
# path = save_model(net)
#
# net2 = load_model(path)
# #
# assert net2.state_dict() == net.state_dict()
#
# import inspect
#
# class Grandparent:
#     pass
#
# class Parent(Grandparent):
#     pass
#
# class Child(Parent):
#     pass
#
# class AnotherChild(Parent):
#     pass
#
# classes = [Grandparent, Parent, Child, AnotherChild]
# class_tree = inspect.getclasstree(classes)
# print(class_tree[-1])

import inspect
import os

from trainer import train_diffusion_step

#
# foo = inspect.getmembers(torch.nn)
# print(foo)

# Get the sections of torch with most numerous definitions:

# tree = {}
#
# def recurse_module(module):
#     subs = inspect.getmembers(module)
#     tree[module.__name__] = subs
#
#     for name, member in subs:
#         if name in tree:
#             continue
#         if inspect.isclass(member):
#             recurse_module(member)
#
# recurse_module(torch)
#
# os.makedirs("./saves", exist_ok=True)
# torch.save(tree, "./saves/tree.pth")
#
# print(tree)

import torch

from model import BearNet
from dataloader import mnist_loader


# TODO: Put .to(device)
net = BearNet(in_channels=1)

optim = torch.optim.Adam(net.parameters())

loss_fn = torch.nn.MSELoss()

B = 3
loader = mnist_loader(batch_size=B, train=True)
batch_clean_imgs, batch_labels = next(iter(loader))

# MAKE NOISY IMAGES IN BATCHES
from trainer import make_batch_noisy_images

foo_mnist = torch.randn(B, 1, 28, 28).to(device)
foo_noisy = make_batch_noisy_images(foo_mnist, n=20, noise_factor=0.2)

print(foo_mnist.shape)
print(foo_noisy.shape)

import matplotlib.pyplot as plt
import numpy as np

from mpl_toolkits.axes_grid1 import ImageGrid

im1 = np.arange(100).reshape((10, 10))
im2 = im1.T
im3 = np.flipud(im1)
im4 = np.fliplr(im2)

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