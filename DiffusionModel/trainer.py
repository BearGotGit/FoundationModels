import ast
import os
import time
from time import sleep

import torch
from matplotlib import pyplot as plt
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse

from model import BearNet, save_model_and_graph, DEVICE
from dataloader import mnist_loader


class Trainer(object):
    def __init__(self, model: BearNet, dataloader: DataLoader, training_params_file: os.PathLike):
        """
        Parameters for training_params_file:
            epochs: int
            learning_rate: float
            noise_iters: int
            noise_scale: float (best set between 0 and 1)

        Args:
            dataloader: DataLoader
            training_params_file: os.PathLike
        """

        # Default parameters
        self.model = model

        self.dataloader = dataloader
        self.batch_size = dataloader.batch_size

        self.epochs = 300
        self.learning_rate = 1e-3

        self.noise_iters = 20
        self.noise_scale = 0.15

        # Pull params from file
        if os.path.isfile(training_params_file):
            yaml_file = open(training_params_file, 'r')

            line = yaml_file.readline()
            while (len(line) > 0):
                if line[0] == '#' or line.find(":") == -1:
                    line = yaml_file.readline()
                    continue

                param_name, value = line.split(":")

                if param_name == "epochs":
                    self.epochs = int(value)
                elif param_name == "learning_rate":
                    self.learning_rate = float(value)
                elif param_name == "noise_iters":
                    self.noise_iters = int(value)
                elif param_name == "noise_scale":
                    self.noise_scale = float(value)

                line = yaml_file.readline()

            yaml_file.close()

        self.loss_func = torch.nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)

        print("Trainer initialized with params: ", self.__dict__)

    def make_batch_noisy_images(self, batch_clean_imgs: torch.tensor):
        """
        Linear noise scheduler performed in batch
        Expects images like [B, channels, 28, 28]

        Args:
            batch_clean_imgs: in [B, channels, 28, 28]

        Returns: Noisy images like [B, N, channels, 28, 28]

        """
        batch_clean_imgs.to(DEVICE)

        # Prep N copies of original image in batch --> [B, N, 1, 28, 28]
        batch_N_clean_imgs = batch_clean_imgs.unsqueeze(1).expand(-1, self.noise_iters, -1, -1, -1)
        batch_N_clean_imgs = batch_N_clean_imgs.to(DEVICE)
        # print(batch_N_clean_imgs.device)

        # Make N noises in batch --> [B, N, 1, 28, 28]
        batch_N_noise = self.noise_scale * torch.randn_like(batch_N_clean_imgs, device=DEVICE)
        # print(batch_N_noise.device)

        # Factors for batch noises (N=0 no noise, N>0 more noise)
        # [B, N, 1, 28, 28] --> [B, N, 1, 28, 28]
        #                       [B, N, 1, 1, 1]
        # Broadcast times to increase noise along relevant axis
        times = torch.arange(self.noise_iters, device=DEVICE).reshape(1, self.noise_iters, 1, 1, 1)
        batch_linear_noise = times * batch_N_noise

        batch_noisy_imgs = batch_N_clean_imgs + batch_linear_noise  # [B, N, 1, 28, 28]
        # print(batch_noisy_imgs.shape, batch_noisy_imgs)

        # Clamp images to stay in bounds [0,1]
        batch_noisy_imgs = torch.clamp(batch_noisy_imgs, 0, 1)

        return batch_noisy_imgs

    def learn_to_denoise_one_image(self, noisy_images: torch.tensor):
        """
        FIXME: Do in batches / perform using ops on the GPU

        Args:
            noisy_images: [N, channels, 28, 28]
        Returns:

        """
        total_loss = 0.0

        # Learn to predict differences between images
        for i in reversed(range(1, self.noise_iters)):
            self.optimizer.zero_grad()

            x = noisy_images[i].unsqueeze(0) # unsqueeze makes [5, 6, ...] into [1, 5, 6, ...]
            y = noisy_images[i - 1].unsqueeze(0)
            diff = y - x
            y_hat = self.model.forward(x)
            loss = self.loss_func(y_hat, diff)

            loss.backward()
            self.optimizer.step()

            # Report loss data
            total_loss += loss.item()

        return total_loss

    def learn_batch_of_images_sequential(self, batch_of_images):
        """

        Args:
            batch_of_images: [B, N, channels, 28, 28]
        Returns:
        """
        total_loss = 0.0

        batch_noisy_images = self.make_batch_noisy_images(batch_of_images)
        for i in range(self.batch_size):
            noisy_images = batch_noisy_images[i]
            total_loss += self.learn_to_denoise_one_image(noisy_images)

        return total_loss

    def learn_batch_of_images(self, batch_of_images):
        """
        Clean batch of images of shape [B, channels, 28, 28]
        Makes batch into noisy batch [B, N, channels, 28, 28]
        Trains on noisy batch in parallel
        Optimizes model parameters

        Args:
            batch_of_images: torch.tensor
        Returns:
        """

        self.optimizer.zero_grad()

        # I use hard-to-read torch methods because it improves efficiency on the GPU by enabling operations in parallel;
        # ... for loop is easier to understand but not practical here

        # Make batch of images into a batch of sequences of progressively noisier images
        batch_noisy_images = self.make_batch_noisy_images(batch_of_images)
        B, N, C, H, W = batch_noisy_images.shape

        # Ground truth difference between steps
        #   Each image has N noisy variants, ordered like:
        #       [img_0 (clean), img_1, img_2, ..., img_(N-1)]
        #   We want to predict:
        #       diff_i = img_{i} - img_{i+1}    for i = 0 to N-2
        #   So we subtract:
        y = batch_noisy_images[:, :-1, :, :, :] - batch_noisy_images[:, 1:, :, :, :]  # [B, N-1, C, 28, 28]

        # Score model predictions
        #   x: noisy_images[:, 1:] -> [B, N-1, C, 28, 28]
        #   Reshape to combine batch and noise steps:
        #       x_flat = x.view(B * (N-1), C, 28, 28)
        #   After model.forward(x_flat), reshape back:
        #       y_hat = y_hat.view(B, N-1, C, 28, 28)
        flat_batch_noisy_images = batch_noisy_images[:, 1:, :, :, :].reshape(B*(N-1), C, H, W)
        y_hat = self.model.forward(flat_batch_noisy_images)

        # Reshape to compare
        y_hat = y_hat.reshape(B, N-1, C, H, W)

        # Compare and update params
        loss = self.loss_func(y_hat, y)
        loss.backward()
        self.optimizer.step()

        # Report loss data
        return loss.item()

    def train(self):
        """
        FIXME: Are we setting checkpoints?

        Main training loop

        Returns:

        """

        # Graph for plotting
        (_, loss_graph) = self.make_empty_plot()
        losses = []

        # Training loop
        self.model.train()
        for e in tqdm(range(self.epochs), desc='Training Progress', unit='epoch'):
            epoch_loss = 0.0

            for batch_images, _ in self.dataloader:
                loss = self.learn_batch_of_images(batch_images)
                epoch_loss += loss
            loss_per_image = epoch_loss / len(self.dataloader) / self.batch_size
            losses.append(loss_per_image)

            # Plotting
            loss_graph.plot(list(range(e + 1)), losses, 'tab:orange')
            print(f"Epoch Loss: {epoch_loss:.6f} | Average Loss / Image: {loss_per_image:.6f}")

        return self.model, loss_graph

            # except KeyboardInterrupt:

            # # collect snapshot samples
            #  if epoch_snapshots is not None and epoch+1 in epoch_snapshots:
            #      save_snapshot(
            #          model, optimizer, epoch+1, avg_loss,
            #          num_samples=num_snapshot_samples,
            #          num_refinements_per_sample=num_refinements_per_snapshot_sample_image
            #      )

            # except KeyboardInterrupt:
            #     save_model(model, optimizer, epoch, avg_loss, save_name=save_path)
            #     print("Training interrupted. Model saved.")
            #     return

    def make_empty_plot(self):
        fig, ax = plt.subplots()
        ax.set_title('Training Progress')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Average Loss / Image')
        ax.grid(True)

        return fig, ax

if __name__ == "__main__":

    # CLI
    parser = argparse.ArgumentParser()
    # FIXME: How do you know how to set up yaml?
    # FIXME: Optimizer settings?
    # FIXME: Simple way to do model architecture? How to keep as independent as possible?
    parser.add_argument('--training_params_file', type=str, default=None, help="Path to yaml file with training parameters. See train function parameters (eg. `epochs: 100\nlr: 0.001` is valid yaml). If None, default settings are used")
    parser.add_argument('--model_save_dir', type=str, default=None, help="Dir to save model and training graphs after training. If none, default save path is used")
    parser.add_argument('--data_files_dir', type=str, default="./MNIST", help="Dir to training data. If None, default is used")
    parser.add_argument('--batch_size', type=int, default=64, help="Batch size")

    args = parser.parse_args()

    # It's show time!
    model = BearNet(in_channels=1)
    dataloader: DataLoader = mnist_loader(batch_size=args.batch_size, train=True, shuffle=True, data_dir=args.data_files_dir)
    trainer = Trainer(model, dataloader, args.training_params_file)

    print(f"Training using {DEVICE}")

    trained_model, loss_graph = trainer.train()
    save_model_and_graph(trained_model, loss_graph, args.model_save_dir)

    print("Completed training routine")

    #
    # # Prepare interactive loss graph for live data
    # import matplotlib.pyplot as plt
    # plt.ion()
    #
    # fig, ax = plt.subplots()
    # loss_line, = ax.plot([], [])
    #
    # ax.set_xlabel('Epoch')
    # ax.set_ylabel('Loss')
    # ax.set_title('Live Training Loss')
    #
    # # Training loop
    # loss_fn = torch.nn.MSELoss()
    #
    # model.train()
    # losses = []
    #
    # for epoch in tqdm(range(args.epochs), desc='Training Progress', unit='epoch'):
    #     print(f"Epoch {epoch+1}/{args.epochs}")
    #
    #     epoch_loss = 0.0
    #
    #     for i, data in tqdm(enumerate(dataloader), total=len(dataloader), leave=False):
    #         #     TODO: Terminate prematurely (train on only some of data)
    #         if i > num_train_data:
    #             break
    #
    #         # FIXME:
    #         image, label = (hardcoded_image, hardcoded_label)
    #         image = image.to(DEVICE)
    #         label = label.to(DEVICE)
    #
    #         optimizer.zero_grad()
    #         # Linear noise scheduler
    #         noise_steps = 25
    #         noises = [image]
    #         for _ in range(noise_steps):
    #             recent_image = noises[-1]
    #
    #             noise_mask = noise_strength * torch.randn_like(recent_image)
    #             noised_image = recent_image + noise_mask
    #             clamp_noise_image = torch.clamp(noised_image, 0.0, 1.0)
    #
    #             noises.append(clamp_noise_image)
    #
    #         # Train on difference between images
    #         num_diffs = len(noises) - 1
    #         image_losses = []
    #         for j in range(num_diffs):
    #             # Calc loss
    #             diff = noises[j+1] - noises[j]
    #             out = model(image, label)
    #             loss = loss_fn(out, diff)
    #             image_losses.append(loss)
    #
    #             # Grads, optim
    #             loss.backward()
    #             optimizer.step()
    #
    #         # Track loss across epochs
    #         epoch_loss += sum(image_losses)
    #
    #     # Checkpoints
    #     if epoch in checkpoints:
    #         save_model(model, optimizer, epoch, epoch_loss)
    #
    #     # Graph the loss data
    #     losses.append(epoch_loss.item())
    #     loss_line.set_data(range(len(losses)), losses)
    #     ax.relim()
    #     ax.autoscale_view()
    #     plt.pause(0.01)  # allow the plot to update (P.S. can't use `plt.draw`)
    #
    # # Completed training
    # save_model(model, optimizer, args.epochs, losses[-1])
    #
    # # Clean up
    # plt.ioff()
    # plt.show()
