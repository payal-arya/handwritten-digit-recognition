# Handwritten Digit Recognition Using CNN

A Deep Learning application that recognizes handwritten digits (0–9) using a Convolutional Neural Network (CNN) built with PyTorch and deployed using Streamlit.

## Project Overview

This project allows users to draw a handwritten digit on an interactive canvas. The trained CNN model processes the drawing and predicts which digit it represents.

The model is trained using the MNIST handwritten digit dataset.

## Features

- Interactive drawing canvas.
- Recognition of digits from 0 to 9.
- Image preprocessing and normalization.
- CNN-based digit classification.
- Prediction confidence display.
- Probability chart for all 10 digits.
- Processed 28 × 28 image preview.
- Clear canvas functionality.

## Technologies Used

- Python
- PyTorch
- Torchvision
- Convolutional Neural Network (CNN)
- Streamlit
- NumPy
- Pillow
- Matplotlib
- MNIST Dataset

## Model Architecture

The CNN model consists of:

1. First Convolutional Layer: 1 input channel, 32 output channels.
2. ReLU Activation Function.
3. Max Pooling Layer.
4. Second Convolutional Layer: 32 input channels, 64 output channels.
5. ReLU Activation Function.
6. Max Pooling Layer.
7. Flatten Layer.
8. Fully Connected Layer with 128 neurons.
9. Output Layer with 10 classes.

## Model Performance

The model was trained for 5 epochs using the MNIST dataset.

**Test Accuracy: 98.91%**

- Training samples: 60,000
- Testing samples: 10,000
- Number of classes: 10 (digits 0–9)
- Optimizer: Adam
- Loss Function: Cross Entropy Loss

## Project Structure

```text
handwritten_digit_recognition/
│
├── app.py
├── model.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   └── digit_model.pth
│
└── data/
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/payal-arya/handwritten-digit-recognition.git
```

### 2. Navigate to the project directory

```bash
cd handwritten-digit-recognition
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## How to Use

1. Open the application.
2. Draw a digit between 0 and 9 on the canvas.
3. Click the **Predict Digit** button.
4. View the predicted digit and confidence score.
5. Check the processed image and prediction probability chart.
6. Click **Clear Canvas** to try another digit.

## Future Improvements

- Deploy the application online.
- Improve image preprocessing and digit centering.
- Add prediction history.
- Evaluate the model using a confusion matrix and other classification metrics.

## Author

**Payal Arya**

BCA Student | Aspiring Full Stack Developer

GitHub: [payal-arya](https://github.com/payal-arya)

---

*Developed as an academic Deep Learning project using Python, PyTorch and CNN.*