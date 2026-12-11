import os
import torch
from PIL import Image
from matplotlib import pyplot as plt
from torchvision import transforms as t
from dataset import get_splits, get_transforms


if __name__ == "__main__":
    data_dir = 'data'
    os.makedirs('results', exist_ok=True)

    class_names, (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels) = get_splits(data_dir)

    # class distribution
    all_counts = {}
    print(f'{"class":<12}{"train":>8}{"val":>8}{"test":>8}')
    for label, class_name in enumerate(class_names):
        n_train = train_labels.count(label)
        n_val = val_labels.count(label)
        n_test = test_labels.count(label)
        all_counts[class_name] = n_train + n_val
        print(f'{class_name:<12}{n_train:>8}{n_val:>8}{n_test:>8}')
    print(f'{"total":<12}{len(train_labels):>8}{len(val_labels):>8}{len(test_labels):>8}')

    counts = list(all_counts.values())
    print('smallest class / largest class (Training folder):', round(min(counts) / max(counts), 2))

    plt.figure(figsize=(6, 4))
    plt.bar(class_names, counts)
    for i, c in enumerate(counts):
        plt.text(i, c, str(c), ha='center', va='bottom')
    plt.title('Class distribution (Training folder)')
    plt.ylabel('number of images')
    plt.savefig('results/class_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()

    # 1 original + 7 augmented versions
    torch.manual_seed(42)
    train_transforms, _ = get_transforms([0, 0, 0], [1, 1, 1])
    original = Image.open(train_paths[0]).convert('RGB')

    plt.figure(figsize=(16, 4))
    plt.subplot(2, 4, 1)
    plt.imshow(t.Resize((128, 128))(original))
    plt.title('original')
    plt.axis('off')
    for i in range(7):
        augmented = train_transforms(original).permute(1, 2, 0).clamp(0, 1).numpy()
        plt.subplot(2, 4, i + 2)
        plt.imshow(augmented)
        plt.title(f'augmented {i + 1}')
        plt.axis('off')
    plt.savefig('results/augmentation.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('figures saved in the folder results')
