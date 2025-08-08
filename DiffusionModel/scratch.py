import os

from trainer import Trainer
from model import BearNet
from dataloader import mnist_loader


dl = mnist_loader(batch_size=1)
net = BearNet()
trainer = Trainer(model=net, dataloader=dl, training_params_file="./training_params.yaml")

batch_images = next(iter(dl))[0]
print(batch_images.shape)
batch_noisy = trainer.make_batch_noisy_images(batch_images)
print(batch_noisy.shape)


import matplotlib.pyplot as plt

fig, axs = plt.subplots(2, 4, figsize=(5, 4))
for i in range(8):
    ax = axs[i // 4, i % 4]
    img = batch_noisy[0, i, :, :, :].cpu().numpy().squeeze(0)
    ax.imshow(img, cmap='gray')
    ax.axis('off')

fig.suptitle("Noisy Images")
plt.tight_layout()
plt.show()