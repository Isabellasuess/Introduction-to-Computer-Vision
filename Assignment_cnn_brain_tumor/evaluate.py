import json
import os
import numpy as np
import torch
from PIL import Image
from matplotlib import pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm as CM
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether
from reportlab.platypus import Image as PdfImage
from dataset import MyDataset, get_splits, get_transforms
from model import BrainTumorCNN

styles = getSampleStyleSheet()
cell_style = ParagraphStyle('cell', parent=styles['Normal'], fontSize=8.5, leading=10.5)
PAGE_WIDTH = A4[0] - 4 * CM

def pdf_table(header, rows, col_widths=None):
    # helper: build a table for the PDF
    data = [[Paragraph(f'<b>{h}</b>', cell_style) for h in header]]
    for row in rows:
        data.append([Paragraph(str(cell), cell_style) for cell in row])
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE')]))
    return table

def pdf_image(path, width=PAGE_WIDTH):
    w, h = Image.open(path).size
    return PdfImage(path, width=width, height=width * h / w)


if __name__ == "__main__":
    data_dir = 'data'
    batch_size = 32
    in_channels = 3
    output_classes = 4

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs('results', exist_ok=True)

    # load the best model (best validation accuracy)
    checkpoint = torch.load('best_model.pth', map_location=device)
    class_names = checkpoint['class_names']

    model = BrainTumorCNN(in_channels=in_channels, out_classes=output_classes).to(device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()

    # data (same split as in training, same normalization)
    class_names, (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels) = get_splits(data_dir)
    _, eval_transforms = get_transforms(checkpoint['mean'], checkpoint['std'])
    dataset_test = MyDataset(test_paths, test_labels, eval_transforms)
    test_dl = DataLoader(dataset=dataset_test, batch_size=batch_size, shuffle=False)

    # predictions on the test set (used only once)
    all_predicted = []
    with torch.no_grad():
        for x, y in test_dl:
            x = x.to(device)
            out_probs = torch.softmax(model(x), dim=1)
            _, predicted = torch.max(out_probs.data, 1)
            all_predicted.extend(predicted.cpu().tolist())

    y_true = np.array(test_labels)
    y_pred = np.array(all_predicted)

    # overall accuracy
    test_accuracy = (y_true == y_pred).mean() * 100
    print(f'Test accuracy: {test_accuracy:.2f}%\n')

    # precision, recall, F1 per class + macro average
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0))
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)

    # confusion matrix with counts and percentages (percent of each true class)
    cm = confusion_matrix(y_true, y_pred)
    cm_percent = cm / cm.sum(axis=1, keepdims=True) * 100

    plt.figure(figsize=(7, 6))
    plt.imshow(cm_percent, cmap='Blues')
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            color = 'white' if cm_percent[i, j] > 50 else 'black'
            plt.text(j, i, f'{cm[i, j]}\n{cm_percent[i, j]:.1f}%', ha='center', va='center', color=color)
    plt.xticks(range(len(class_names)), class_names, rotation=45)
    plt.yticks(range(len(class_names)), class_names)
    plt.xlabel('predicted class')
    plt.ylabel('true class')
    plt.title('Confusion matrix (test set)')
    plt.savefig('results/confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()

    # training and validation curves
    with open('results/history.json') as f:
        history = json.load(f)
    epochs_range = range(1, len(history['train_loss']) + 1)

    plt.figure(figsize=(11, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, history['train_loss'], label='train loss')
    plt.plot(epochs_range, history['val_loss'], label='validation loss')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, history['train_acc'], label='train accuracy')
    plt.plot(epochs_range, history['val_acc'], label='validation accuracy')
    plt.xlabel('epoch')
    plt.ylabel('accuracy (%)')
    plt.legend()
    plt.savefig('results/curves.png', dpi=150, bbox_inches='tight')
    plt.close()

    # misclassified test images
    wrong = np.where(y_true != y_pred)[0][:12]
    n_wrong = int((y_true != y_pred).sum())
    print('number of misclassified test images:', n_wrong)

    plt.figure(figsize=(12, 9))
    for k, index in enumerate(wrong):
        image = Image.open(test_paths[index]).convert('RGB').resize((128, 128))
        plt.subplot(3, 4, k + 1)
        plt.imshow(image)
        plt.title(f'true: {class_names[y_true[index]]}\npredicted: {class_names[y_pred[index]]}', fontsize=9)
        plt.axis('off')
    plt.savefig('results/misclassified.png', dpi=150, bbox_inches='tight')
    plt.close()

    # write everything into one PDF file
    n_epochs = len(history['train_loss'])
    best_epoch = int(np.argmax(history['val_acc'])) + 1
    normal = styles['Normal']
    story = []

    story.append(Paragraph('Brain Tumor MRI Classification with a 14-Layer CNN', styles['Title']))
    story.append(Paragraph('All results in this file were created by explore.py, train.py and evaluate.py.', normal))

    # dataset
    story.append(Paragraph('1. Dataset', styles['Heading1']))
    story.append(Paragraph('Class distribution', styles['Heading2']))
    rows = []
    for label, class_name in enumerate(class_names):
        n_train, n_val, n_test = train_labels.count(label), val_labels.count(label), test_labels.count(label)
        rows.append([class_name, n_train, n_val, n_test, n_train + n_val + n_test])
    rows.append(['<b>total</b>', f'<b>{len(train_labels)}</b>', f'<b>{len(val_labels)}</b>',
                 f'<b>{len(test_labels)}</b>', f'<b>{len(train_labels) + len(val_labels) + len(test_labels)}</b>'])
    story.append(pdf_table(['Class', 'Train (85%)', 'Validation (15%)', 'Test', 'Total'], rows))
    story.append(Spacer(1, 8))

    counts = [train_labels.count(i) + val_labels.count(i) for i in range(len(class_names))]
    ratio = min(counts) / max(counts)
    balanced = 'roughly balanced' if ratio >= 0.7 else 'not perfectly balanced'
    story.append(Paragraph(f'In the Training folder the smallest class has {ratio:.2f} times the images of the '
                           f'largest class, so the dataset is <b>{balanced}</b>.', normal))
    story.append(Spacer(1, 8))
    story.append(pdf_image('results/class_distribution.png', width=PAGE_WIDTH * 0.6))
    story.append(Spacer(1, 8))
    story.append(Paragraph('The Testing folder is used as test set. 15% of the Training folder is the validation set '
                           '(stratified). The test set was used only once, for the final evaluation.', normal))
    story.append(Spacer(1, 6))
    story.append(Paragraph('Preprocessing: resize to 128 x 128, 3 channels, pixel values scaled to [0, 1], then '
                           f'normalized with the training-set mean {[round(m, 4) for m in checkpoint["mean"]]} and '
                           f'std {[round(s, 4) for s in checkpoint["std"]]}.', normal))

    # augmentation
    story.append(Paragraph('2. Data augmentation (training set only)', styles['Heading1']))
    story.append(pdf_table(['Technique', 'Setting'], [
        ['Horizontal flip', 'probability 0.5'],
        ['Random rotation', '+-15 degrees'],
        ['Random translation', 'up to 10% of width and height'],
        ['Random zoom', '0.9 to 1.1'],
        ['Shear', 'up to 10 degrees'],
        ['Brightness', '+-20%'],
        ['Contrast', '+-20%']], col_widths=[6 * CM, 11 * CM]))
    story.append(Spacer(1, 8))
    story.append(pdf_image('results/augmentation.png'))
    story.append(Paragraph('Top left: original image, the others: augmented versions of it.', normal))

    # model and settings
    story.append(Paragraph('3. Model and training settings', styles['Heading1']))
    story.append(pdf_table(['Setting', 'Value'], [
        ['Architecture', '14 layers: 12 x (Conv 3x3 + BN + ReLU) + 2 fully connected, max pooling after every 3rd conv'],
        ['Maximum epochs', 20],
        ['Batch size', 32],
        ['Loss function', 'Categorical cross-entropy'],
        ['Optimizer', 'Adam, learning rate 0.001'],
        ['Learning rate schedule', 'divide by 10 if validation loss does not improve for 3 epochs'],
        ['Early stopping', 'validation loss does not improve for 5 epochs'],
        ['Model checkpoint', 'best validation accuracy'],
        ['Random seed', 42],
        ['Device', device]], col_widths=[5 * CM, 12 * CM]))

    # training results
    story.append(Paragraph('4. Training results', styles['Heading1']))
    story.append(Paragraph(f'Training ran for <b>{n_epochs} epochs</b>. The best validation accuracy was '
                           f'<b>{history["val_acc"][best_epoch - 1]:.2f}%</b> in <b>epoch {best_epoch}</b>; '
                           'this model was used for testing.', normal))
    story.append(Spacer(1, 8))
    rows = []
    for i in range(n_epochs):
        rows.append([i + 1, f'{history["train_loss"][i]:.4f}', f'{history["train_acc"][i]:.2f}',
                     f'{history["val_loss"][i]:.4f}', f'{history["val_acc"][i]:.2f}'])
    story.append(pdf_table(['Epoch', 'Train loss', 'Train acc (%)', 'Val loss', 'Val acc (%)'], rows))
    story.append(Spacer(1, 8))
    story.append(pdf_image('results/curves.png'))

    # test results
    story.append(Paragraph('5. Test results', styles['Heading1']))
    story.append(Paragraph(f'<b>Overall test accuracy: {test_accuracy:.2f}%</b> '
                           f'({len(y_true) - n_wrong} of {len(y_true)} images correct)', normal))
    story.append(Spacer(1, 8))
    rows = []
    for class_name in class_names:
        r = report[class_name]
        rows.append([class_name, f'{r["precision"]:.4f}', f'{r["recall"]:.4f}', f'{r["f1-score"]:.4f}', int(r['support'])])
    m = report['macro avg']
    rows.append(['<b>macro average</b>', f'<b>{m["precision"]:.4f}</b>', f'<b>{m["recall"]:.4f}</b>',
                 f'<b>{m["f1-score"]:.4f}</b>', f'<b>{int(m["support"])}</b>'])
    story.append(pdf_table(['Class', 'Precision', 'Recall', 'F1-score', 'Support'], rows))

    story.append(Paragraph('Confusion matrix (rows = true class, columns = predicted class)', styles['Heading2']))
    rows = []
    for i, class_name in enumerate(class_names):
        rows.append([f'<b>{class_name}</b>'] + [f'{cm[i, j]} ({cm_percent[i, j]:.1f}%)' for j in range(len(class_names))])
    story.append(pdf_table(['True \\ Predicted'] + class_names, rows))
    story.append(Spacer(1, 8))
    story.append(pdf_image('results/confusion_matrix.png', width=PAGE_WIDTH * 0.6))

    story.append(KeepTogether([
        Paragraph('Misclassified test images', styles['Heading2']),
        Paragraph(f'{n_wrong} test images were misclassified. The first {len(wrong)} are shown:', normal),
        Spacer(1, 8),
        pdf_image('results/misclassified.png')]))

    doc = SimpleDocTemplate('../cnn_results.pdf', pagesize=A4,
                            leftMargin=2 * CM, rightMargin=2 * CM, topMargin=2 * CM, bottomMargin=2 * CM)
    doc.build(story)
    print('figures saved in results, PDF saved as ../cnn_results.pdf')