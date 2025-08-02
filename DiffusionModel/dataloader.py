import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_mnist_loader(batch_size=64, train=True, shuffle=True, data_dir='MNIST/'):
    trfms = transforms.Compose([
        transforms.ToTensor()
    ])
    mnist = datasets.MNIST(root=data_dir, train=train, transform=trfms, download=True)
    loader = DataLoader(mnist, batch_size=batch_size, shuffle=shuffle)
    return loader