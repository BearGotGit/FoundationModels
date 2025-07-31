# L. Deng, "The MNIST Database of Handwritten Digit Images for Machine Learning Research [Best of the Web]," in IEEE Signal Processing Magazine, vol. 29, no. 6, pp. 141-142, Nov. 2012, doi: 10.1109/MSP.2012.2211477.

# Most code copied:
# https://www.kaggle.com/code/hojjatk/read-mnist-dataset?scriptVersionId=9466282&cellId=1
# https://www.kaggle.com/code/hojjatk/read-mnist-dataset?scriptVersionId=9466282&cellId=2

import numpy as np
import struct
from array import array
from os.path import join
import torch


#
# MNIST Data Loader Class
#
class MnistDataloader(object):
    def __init__(self, training_images_filepath, training_labels_filepath,
                 test_images_filepath, test_labels_filepath,
                 rgb=False, batch_size=1):
        self.training_images_filepath = training_images_filepath
        self.training_labels_filepath = training_labels_filepath
        self.test_images_filepath = test_images_filepath
        self.test_labels_filepath = test_labels_filepath
        self.rgb = rgb
        self.batch_size = batch_size

    def read_images_labels(self, images_filepath, labels_filepath):
        labels = []
        with open(labels_filepath, 'rb') as file:
            magic, size = struct.unpack(">II", file.read(8))
            if magic != 2049:
                raise ValueError('Magic number mismatch, expected 2049, got {}'.format(magic))
            labels = np.array(array("B", file.read()))

        with open(images_filepath, 'rb') as file:
            magic, size, rows, cols = struct.unpack(">IIII", file.read(16))
            if magic != 2051:
                raise ValueError('Magic number mismatch, expected 2051, got {}'.format(magic))
            image_data = np.array(array("B", file.read()))

        images = []
        for i in range(size):
            images.append([0] * rows * cols)
        for i in range(size):
            img = np.array(image_data[i * rows * cols:(i + 1) * rows * cols])
            img = img.reshape(28, 28)
            images[i][:] = img

        return images, labels

    def to_rgb(self, images, labels):
        # Convert grayscale images to RGB using label-based color map
        color_map = {0: (255,0,0), 1: (0,255,0), 2: (0,0,255), 3: (255,255,0), 4: (255,0,255), 5: (0,255,255), 6: (128,0,128), 7: (255,128,0), 8: (0,128,255), 9: (128,128,128)}
        rgb_images = []
        for img, label in zip(images, labels):
            rgb = np.zeros((3, 28, 28), dtype=np.float32)
            color = color_map.get(int(label), (255,255,255))
            for i, c in enumerate(color):
                rgb[i] = img * (c / 255.0)
            rgb_images.append(rgb)
        return rgb_images

    def get_batches(self, images, labels):
        # Yield batches of images and labels
        for i in range(0, len(images), self.batch_size):
            yield images[i:i+self.batch_size], labels[i:i+self.batch_size]

    def load_data(self):
        x_train, y_train = self.read_images_labels(self.training_images_filepath, self.training_labels_filepath)
        x_test, y_test = self.read_images_labels(self.test_images_filepath, self.test_labels_filepath)
        if self.rgb:
            x_train = self.to_rgb(x_train, y_train)
            x_test = self.to_rgb(x_test, y_test)
        return (x_train, y_train), (x_test, y_test)

    # Placeholder for dataset manipulations
    def add_noise(self, images, noise_scale=0.1):
        # Add Gaussian noise to images
        noisy = [np.clip(img + np.random.randn(*img.shape) * noise_scale, 0, 1) for img in images]
        return noisy

    def rotate(self, images, angle=10):
        # Placeholder: rotate images by a given angle
        # TODO: Implement actual rotation
        return images

    def distort(self, images, distortion_level=0.1):
        # Placeholder: apply distortion
        # TODO: Implement actual distortion
        return images




# ============================================================================================================




import random
import matplotlib.pyplot as plt

#
# Set file paths based on added MNIST Datasets
#
# (NOTE: This is called from src/from_scratch.py), so would need to update the data_directory if called from somewhere else...
#
data_directory = './mnist'
training_images_filepath = join(data_directory, 'train-images.idx3-ubyte')
training_labels_filepath = join(data_directory, 'train-labels.idx1-ubyte')
test_images_filepath = join(data_directory, 't10k-images.idx3-ubyte')
test_labels_filepath = join(data_directory, 't10k-labels.idx1-ubyte')

#
# Helper function to show a list of images with their relating titles
#
def show_images(images, title_texts):
    cols = 5
    rows = int(len(images)/cols) + 1
    plt.figure(figsize=(30,20))
    index = 1
    for x in zip(images, title_texts):
        image = x[0]
        title_text = x[1]
        plt.subplot(rows, cols, index)
        plt.imshow(image, cmap=plt.cm.gray)
        if (title_text != ''):
            plt.title(title_text, fontsize = 15)
        index += 1

    plt.show()

#
# Load MINST dataset
#
mnist_dataloader = MnistDataloader(training_images_filepath, training_labels_filepath, test_images_filepath, test_labels_filepath)
(train_x, train_y), (test_x, test_y) = mnist_dataloader.load_data()

# Flatten for multilayer perceptron and Normalize in [0,1]
# One-hot encode the labels

MNIST_TRAIN_FEATURES = np.array(train_x).reshape(60000, 784) / 255.0
'''
60K training samples, 784 features per sample, normalized 0 to 1 (flattened 28x28 grey-scale image)
'''
MNIST_TRAIN_LABELS = np.eye(10)[train_y]
'''
60K training samples, 10 classes, one-hot encoded. [1 0 ... 0] for 0, [0 1 ... 0] for 1, etc.
'''
MNIST_TEST_FEATURES = np.array(test_x).reshape(10000, 784) / 255.0
'''
10K training samples, 784 features per sample, normalized 0 to 1 (flattened 28x28 grey-scale image)
'''
MNIST_TEST_LABELS = np.eye(10)[test_y]
'''
10K test samples, 10 classes, one-hot encoded. [1 0 ... 0] for 0, [0 1 ... 0] for 1, etc.
'''

print("MNIST dataset loaded.")


IMAGES_2_TEST = []
TITLES_2_COMPARE = []

for i in range(0, 10):
    r = list(test_y[:100]).index(i)
    IMAGES_2_TEST.append(test_x[r])
    TITLES_2_COMPARE.append('test image [' + str(r) + '] = ' + str(test_y[r]))

# show_images(IMAGES_2_TEST, TITLES_2_COMPARE)

def color_mnist_image(gray_img, label, color_map, normalize=True):
    """
    Convert a grayscale MNIST image to RGB using a color map for the label.
    gray_img: numpy array (28, 28), torch.Tensor (28, 28), or list
    label: int (0-9)
    color_map: dict mapping int to (R, G, B) tuple, values 0-255
    normalize: if True, output floats in [0,1], else uint8 in [0,255]
    Returns: numpy array or torch.Tensor (3, 28, 28) or (28, 28, 3)
    """
    import numpy as np
    if isinstance(gray_img, torch.Tensor):
        gray_img = gray_img.cpu().numpy()
    if not isinstance(gray_img, np.ndarray):
        gray_img = np.array(gray_img)
    rgb = np.zeros((3, 28, 28), dtype=np.float32)
    color = color_map.get(int(label), (255, 255, 255))  # default white
    for i, c in enumerate(color):
        rgb[i] = gray_img * (c / 255.0)
    if not normalize:
        rgb = (rgb * 255).astype(np.uint8)
    return rgb

# Example usage:
if __name__ == "__main__":
    color_map = {0: (255,0,0), 1: (0,255,0), 2: (0,0,255), 3: (255,255,0), 4: (255,0,255), 5: (0,255,255), 6: (128,0,128), 7: (255,128,0), 8: (0,128,255), 9: (128,128,128)}
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 5, figsize=(12,5))
    for i in range(10):
        r = list(test_y[:100]).index(i)
        img = test_x[r]
        label = test_y[r]
        rgb_img = color_mnist_image(img, label, color_map)
        axs[i//5, i%5].imshow(rgb_img.transpose(1,2,0))
        axs[i//5, i%5].set_title(f"Label {label}")
        axs[i//5, i%5].axis('off')
    plt.tight_layout()
    plt.show()
