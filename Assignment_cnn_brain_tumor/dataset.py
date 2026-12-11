import os
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as t
from sklearn.model_selection import train_test_split

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png')

def get_image_paths(folder, class_names):
    paths = []
    labels = []
    for label, class_name in enumerate(class_names):
        class_folder = os.path.join(folder, class_name)
        for file_name in sorted(os.listdir(class_folder)):
            if file_name.lower().endswith(IMAGE_EXTENSIONS):
                paths.append(os.path.join(class_folder, file_name))
                labels.append(label)
    return paths, labels


def get_splits(data_dir, val_size=0.15, seed=42):
    train_folder = os.path.join(data_dir, 'Training')
    test_folder = os.path.join(data_dir, 'Testing')

    class_names = sorted(os.listdir(train_folder))

    all_train_paths, all_train_labels = get_image_paths(train_folder, class_names)
    test_paths, test_labels = get_image_paths(test_folder, class_names)

    # every class keeps the same proportion
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        all_train_paths, all_train_labels,
        test_size=val_size, stratify=all_train_labels, random_state=seed)

    return class_names, (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels)


class MyDataset(Dataset):
    def __init__(self, paths, labels, transforms):
        self.paths = paths
        self.labels = labels
        self.transforms = transforms

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        # convert('RGB') copies the channel 3 times if the image is grayscale
        image = Image.open(self.paths[index]).convert('RGB')
        image = self.transforms(image)
        label = self.labels[index]
        return image, label


def get_mean_std(train_paths, train_labels):
    transforms = t.Compose([t.Resize((128, 128)), t.ToTensor()])
    dataset = MyDataset(train_paths, train_labels, transforms)

    pixel_sum = torch.zeros(3)
    pixel_sq_sum = torch.zeros(3)
    n_pixels = 0
    for image, label in dataset:
        pixel_sum += image.sum(dim=(1, 2))
        pixel_sq_sum += (image ** 2).sum(dim=(1, 2))
        n_pixels += image.shape[1] * image.shape[2]

    mean = pixel_sum / n_pixels
    std = (pixel_sq_sum / n_pixels - mean ** 2).sqrt()
    return mean.tolist(), std.tolist()


def get_transforms(mean, std):
    # Training: resize + augmentation + normalize. Validation/Test: resize + normalize only.
    train_transforms = t.Compose([
        t.Resize((128, 128)),
        t.RandomHorizontalFlip(p=0.5),
        t.RandomAffine(degrees=15,
                       translate=(0.1, 0.1),
                       scale=(0.9, 1.1),
                       shear=10),
        t.ColorJitter(brightness=0.2, contrast=0.2),
        t.ToTensor(),
        t.Normalize(mean, std)])

    eval_transforms = t.Compose([
        t.Resize((128, 128)),
        t.ToTensor(),
        t.Normalize(mean, std)])

    return train_transforms, eval_transforms
