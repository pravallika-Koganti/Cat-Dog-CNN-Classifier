# Cat vs Dog Image Classification using CNN

## Project Overview

The Cat vs Dog Image Classification project uses a Convolutional Neural Network (CNN) built with Python and TensorFlow/Keras to classify images into two categories: Cat and Dog.

The model learns visual features from labelled images and uses those features to classify unseen images.

## Objectives

- Build a CNN-based image classification model.
- Prepare and preprocess image datasets.
- Train and evaluate the CNN model.
- Visualize training accuracy and loss.
- Generate a confusion matrix and classification report.
- Predict whether an input image contains a Cat or Dog.

## Technologies Used

- Python 3.10
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Pillow

## Project Structure

```text
Cat-Dog-CNN-Classifier/
├── dataset/
├── models/
│   └── cat_dog_cnn.keras
├── outputs/
│   ├── accuracy_graph.png
│   ├── loss_graph.png
│   ├── confusion_matrix.png
│   └── training_history.json
├── sample-data/
│   ├── my_cat.jpg
│   └── my_dog.jpg
├── src/
│   ├── data_loader.py
│   ├── clean_processed_dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── plot_results.py
├── requirements.txt
└── README.md
```

## Dataset

The project uses the Microsoft Cats and Dogs image dataset.

Dataset distribution:

| Dataset | Cat Images | Dog Images | Total |
|---|---:|---:|---:|
| Training | 8,749 | 8,749 | 17,498 |
| Validation | 1,874 | 1,874 | 3,748 |
| Testing | 1,876 | 1,876 | 3,752 |
| Total | 12,499 | 12,499 | 24,998 |

Images are resized to 128 × 128 pixels and processed as RGB images.

## CNN Architecture

The CNN model consists of:

1. Input layer – 128 × 128 × 3
2. Rescaling layer – Normalizes pixel values.
3. Convolutional layer – 32 filters.
4. Max Pooling layer.
5. Convolutional layer – 64 filters.
6. Max Pooling layer.
7. Convolutional layer – 128 filters.
8. Max Pooling layer.
9. Flatten layer.
10. Dense layer – 128 neurons with ReLU activation.
11. Dropout layer – 0.5.
12. Output layer – 1 neuron with Sigmoid activation.

Optimizer: Adam

Loss Function: Binary Crossentropy

Evaluation Metric: Accuracy

## Model Performance

Latest test results:

| Metric | Result |
|---|---:|
| Test Accuracy | 84.69% |
| Test Loss | 0.5250 |
| Total Test Images | 3,752 |
| Correct Predictions | 3,160 |

### Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Cat | 0.87 | 0.80 | 0.84 |
| Dog | 0.82 | 0.88 | 0.85 |

### Confusion Matrix

| Actual / Predicted | Cat | Dog |
|---|---:|---:|
| Cat | 1506 | 370 |
| Dog | 222 | 1654 |

## Visualizations

### Training and Validation Accuracy

![Accuracy Graph](outputs/accuracy_graph.png)

### Training and Validation Loss

![Loss Graph](outputs/loss_graph.png)

### Confusion Matrix

![Confusion Matrix](outputs/confusion_matrix.png)

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Cat-Dog-CNN-Classifier.git
cd Cat-Dog-CNN-Classifier
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Prepare the dataset

Download the Microsoft Cats and Dogs dataset and organize the original images into:

```text
dataset/raw/PetImages/Cat/
dataset/raw/PetImages/Dog/
```

Run the dataset preparation and cleaning scripts as configured in the project:

```bash
python -m src.data_loader
python -m src.clean_processed_dataset
```

### 6. Train the model

```bash
python -m src.train
```

### 7. Evaluate the model

```bash
python -m src.evaluate
```

### 8. Generate performance graphs

```bash
python -m src.plot_results
```

### 9. Predict an image

```bash
python -m src.predict "sample-data/my_cat.jpg"
```

```bash
python -m src.predict "sample-data/my_dog.jpg"
```

## Sample Prediction Results

| Input Image | Predicted Class | Confidence |
|---|---|---:|
| my_cat.jpg | Cat | 100.00% |
| my_dog.jpg | Dog | 99.96% |

These confidence values refer to the individual sample predictions, not overall model accuracy.

## Future Enhancements

- Implement data augmentation.
- Experiment with deeper CNN architectures.
- Improve model generalization.
- Develop a web application for image uploads and predictions.
- Explore transfer learning using pretrained models.

## Conclusion

The project successfully demonstrates image classification using a Convolutional Neural Network. The trained model achieved 84.22% accuracy on the held-out test dataset and successfully classified the two sample images.

This project provides practical experience in image preprocessing, deep learning, CNN architecture design, model training, evaluation, and visualization.