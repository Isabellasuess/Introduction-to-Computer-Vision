import torch
from torch import nn

class BrainTumorCNN(nn.Module):
    def __init__(self, in_channels, out_classes):
        super().__init__()

        # Block 1 (32 filters)
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(32)

        # Block 2 (64 filters)
        self.conv4 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        self.conv5 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.bn5 = nn.BatchNorm2d(64)
        self.conv6 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.bn6 = nn.BatchNorm2d(64)

        # Block 3 (128 filters)
        self.conv7 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn7 = nn.BatchNorm2d(128)
        self.conv8 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.bn8 = nn.BatchNorm2d(128)
        self.conv9 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.bn9 = nn.BatchNorm2d(128)

        # Block 4 (256 filters)
        self.conv10 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.bn10 = nn.BatchNorm2d(256)
        self.conv11 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.bn11 = nn.BatchNorm2d(256)
        self.conv12 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.bn12 = nn.BatchNorm2d(256)

        self.relu = nn.ReLU()
        self.pooling = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout(0.5)

        # Classifier: 8 x 8 x 256 = 16384
        self.fc1 = nn.Linear(in_features=256 * 8 * 8, out_features=256)  # layer 13
        self.bn13 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(in_features=256, out_features=out_classes)  # layer 14

    def forward(self, x):
        # Block 1: 128x128x3 -> 64x64x32
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.pooling(x)

        # Block 2: -> 32x32x64
        x = self.relu(self.bn4(self.conv4(x)))
        x = self.relu(self.bn5(self.conv5(x)))
        x = self.relu(self.bn6(self.conv6(x)))
        x = self.pooling(x)

        # Block 3: -> 16x16x128
        x = self.relu(self.bn7(self.conv7(x)))
        x = self.relu(self.bn8(self.conv8(x)))
        x = self.relu(self.bn9(self.conv9(x)))
        x = self.pooling(x)

        # Block 4: -> 8x8x256
        x = self.relu(self.bn10(self.conv10(x)))
        x = self.relu(self.bn11(self.conv11(x)))
        x = self.relu(self.bn12(self.conv12(x)))
        x = self.pooling(x)

        # Classifier
        x = x.view(-1, 256 * 8 * 8)
        x = self.dropout(x)
        x = self.relu(self.bn13(self.fc1(x)))
        x = self.dropout(x)

        # No softmax -> CrossEntropyLoss applies softmax internally
        x = self.fc2(x)
        return x


if __name__ == "__main__":
    x = torch.rand(size=(8, 3, 128, 128))
    model = BrainTumorCNN(in_channels=3, out_classes=4)
    output = model(x)
    print(output.shape)  # torch.Size([8, 4])
