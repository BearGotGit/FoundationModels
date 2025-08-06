import time

import torch
from tqdm import tqdm
#
# def yield_num():
#     for idx in range(10):
#         yield idx
#
# for i in tqdm(yield_num(), total=2):
#     time.sleep(0.25)
#
#     for j in tqdm(range(5), leave=False):
#         time.sleep(0.1)

import matplotlib.pyplot as plt
import time  # optional, to simulate long epochs

from dataloader import mnist_loader

plt.ion()  # turn on interactive mode

_, ax = plt.subplots()
train_losses, val_losses = [], []
train_line, = ax.plot([], [], label='Train Loss')
val_line, = ax.plot([], [], label='Validation Loss')

ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.set_title('Live Training Loss')
ax.legend()
ax.grid(True)

dataloader = mnist_loader(batch_size=1)

for epoch in tqdm(range(10)):
    # Simulate training
    train_loss = torch.rand(1)  # your training logic
    val_loss = torch.rand(1)  # your validation logic

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    train_line.set_data(range(len(train_losses)), train_losses)
    val_line.set_data(range(len(val_losses)), val_losses)

    ax.relim()
    ax.autoscale_view()

    plt.pause(0.001)  # allow the plot to update

    for i, data in tqdm(enumerate(dataloader), total=len(dataloader), leave=False):
        _, label = data
        print(i, label)

        time.sleep(0.01)

        if i == 10:
            break

plt.ioff()
plt.show()
