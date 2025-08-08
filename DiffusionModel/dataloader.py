from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def mnist_loader(batch_size=64, train=True, shuffle=True, data_dir='MNIST/'):
    trfms = transforms.Compose([
        transforms.ToTensor()
    ])
    mnist = datasets.MNIST(root=data_dir, train=train, transform=trfms, download=True)
    loader = DataLoader(mnist, batch_size=batch_size, shuffle=shuffle)
    return loader


class one_sample_loader(DataLoader):
    def __init__(self):
        loader = mnist_loader(batch_size=1, shuffle=False)
        (self.one_sample_x, self.one_sample_y) = next(iter(loader))
        super().__init__(list(zip(self.one_sample_x, self.one_sample_y)), batch_size=1, shuffle=False)

    def __getitem__(self, idx):
        return self.one_sample_x, self.one_sample_y