import json
import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.nn import CrossEntropyLoss
from dataset import MyDataset, get_splits, get_mean_std, get_transforms
from model import BrainTumorCNN

def train_one_epoch(model, train_dl, optimizer, loss_fn, device):
    total_loss = 0
    total_train_samples = 0
    total_correct_predictions = 0

    # train model
    model.train()
    # load data
    for samples, labels in train_dl:
        samples = samples.to(device)
        labels = labels.to(device)

        # forward pass
        predictions = model(samples)

        # loss calculation
        loss = loss_fn(predictions, labels)

        # backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # model accuracy
        out_probs = torch.softmax(predictions, dim=1)
        _, predicted = torch.max(out_probs.data, 1)

        total_train_samples += labels.size(0)
        total_correct_predictions += (predicted == labels).sum().item()

    mean_loss = total_loss / len(train_dl)
    total_accuracy = (total_correct_predictions / total_train_samples) * 100.0

    return total_accuracy, mean_loss


def evaluate_model(model, val_dl, loss_fn, device):
    total_loss = 0
    total_samples = 0
    total_correct_predictions = 0

    model.eval()
    with torch.no_grad():
        for x, y in val_dl:
            x, y = x.to(device), y.to(device)

            prediction = model(x)
            loss = loss_fn(prediction, y)

            total_loss += loss.item()

            # model accuracy
            out_probs = torch.softmax(prediction, dim=1)
            _, predicted = torch.max(out_probs.data, 1)

            total_samples += y.size(0)
            total_correct_predictions += (predicted == y).sum().item()

    total_accuracy = (total_correct_predictions / total_samples) * 100.0
    mean_loss = total_loss / len(val_dl)

    return total_accuracy, mean_loss


if __name__ == "__main__":
    data_dir = 'data'
    batch_size = 32
    epochs = 20
    in_channels = 3
    output_classes = 4
    learning_rate = 0.001
    seed = 42

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', device)

    # data: train / validation / test (test is NOT used here)
    class_names, (train_paths, train_labels), (val_paths, val_labels), _ = get_splits(data_dir, val_size=0.15, seed=seed)
    print('train images:', len(train_paths), '| validation images:', len(val_paths))

    mean, std = get_mean_std(train_paths, train_labels)
    print('mean:', mean, 'std:', std)
    train_transforms, eval_transforms = get_transforms(mean, std)

    dataset_train = MyDataset(train_paths, train_labels, train_transforms)
    dataset_val = MyDataset(val_paths, val_labels, eval_transforms)

    train_dl = DataLoader(dataset=dataset_train, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(dataset=dataset_val, batch_size=batch_size, shuffle=False)

    # define model, loss_fn, optimizer and learning rate schedule
    model = BrainTumorCNN(in_channels=in_channels, out_classes=output_classes).to(device)
    loss_fn = CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=learning_rate)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_accuracy = 0
    best_val_loss = float('inf')
    epochs_without_improvement = 0

    # model training and validation
    for epoch in range(epochs):
        train_accuracy, train_loss = train_one_epoch(model, train_dl, optimizer, loss_fn, device)
        val_accuracy, val_loss = evaluate_model(model, val_dl, loss_fn, device)

        scheduler.step(val_loss)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_accuracy)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_accuracy)

        print(f'Epoch {epoch + 1} completed')
        print(f'train loss of the model after epoch {epoch + 1}: {train_loss}')
        print(f'val loss of the model after epoch {epoch + 1}: {val_loss}')
        print(f'train accuracy of the model after epoch {epoch + 1}: {train_accuracy}')
        print(f'val accuracy of the model after epoch {epoch + 1}: {val_accuracy}')
        print(f'learning rate: {optimizer.param_groups[0]["lr"]}')
        print("*******************************\n")

        # best validation accuracy
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save({'model_state': model.state_dict(), 'mean': mean, 'std': std, 'class_names': class_names},
                       'best_model.pth')
            print('best model saved')

        # early stop: validation loss does not improve for 5 epochs
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= 5:
                print('early stopping')
                break

    os.makedirs('results', exist_ok=True)
    with open(os.path.join('results', 'history.json'), 'w') as f:
        json.dump(history, f)
    print('best validation accuracy:', best_val_accuracy)
