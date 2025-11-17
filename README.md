🧬 Nanobody 3D Structure Prediction

A deep-learning project for reconstructing nanobody 3D structures from amino-acid sequences

📌 Project Overview

This project implements a machine-learning pipeline that predicts 3D coordinates of nanobody structures from their amino-acid sequences.
It was developed as part of an academic assignment and includes:

A custom deep neural network implemented in TensorFlow

A data pipeline converting nanobody sequences into numerical representations

Training and evaluation scripts

A saved trained model (trained_model.tf)

A NumPy-based system for handling coordinate matrices and labels

PDF reports explaining the methodology and results

The task:

Given an amino-acid sequence, predict the XYZ coordinates of key structural points in the nanobody.

This is a simplified version of protein-structure prediction problems like AlphaFold, adapted for course-level scale.

🧠 Key Features
🔢 Sequence → Numerical Encoding

Implemented multiple representation strategies:

One-hot encoding

Index-mapping

Learned embeddings

Data preprocessing logic is encapsulated in utils.py.

🧱 Custom Neural Network Architecture

The model (in net.py / net.ipynb) includes:

Embedding layers

Convolutional & dense layers

Residual connections (ResNet-style)

A coordinate regression head for predicting XYZ values

📦 Dataset Handling

Uses:

train_input.npy — numerical sequence representation

train_labels.npy — 3D coordinate matrices

Automatic batching, normalization, and shape verification

🎯 Training & Evaluation

Training script includes:

Loss tracking & visualization

Validation split

Model saving

MSE-based evaluation metrics

🧪 Testing & Output

trained_model.tf allows inference without retraining.
You can load it and run:

from tensorflow import keras
model = keras.models.load_model("trained_model.tf")
pred = model.predict(sample_input)

📁 Project Structure
nanobody-3d-structure/
│
├── net.ipynb                 # Training notebook
├── net.py                    # Network architecture (script version)
├── utils.ipynb               # Utilities notebook
├── utils.py                  # Preprocessing + helper functions
├── train_input.npy           # Encoded input sequences
├── train_labels.npy          # Ground-truth coordinate labels
├── trained_model.tf/         # Saved trained model
│
├── ex3.pdf                   # Assignment instructions
├── ex3_answers.pdf           # Written report
│
└── README.md                 # (This file)

🚀 How to Run the Project
1. Clone the repository
git clone https://github.com/yairthfc/Nanobody-Structure-NN.git
cd Nanobody-Structure-NN

2. Install dependencies
pip install -r requirements.txt


(Optional) If you don’t yet have requirements.txt, use:

pip install tensorflow numpy matplotlib seaborn

3. Re-train the model

Run:

python net.py


or open net.ipynb in Jupyter.

4. Predict using the trained model
import numpy as np
from tensorflow import keras
from utils import preprocess_sequence

model = keras.models.load_model("trained_model.tf")

sequence = "QVQLVESGGG..."
encoded = preprocess_sequence(sequence)
prediction = model.predict(encoded)
print(prediction)

📊 Results Summary

The model produces structured XYZ coordinate matrices for each sequence.
Performance evaluation is included in the PDF report (ex3_answers.pdf), including:

Training & validation loss curves

Error metrics

Observed strengths & weaknesses

Improvement suggestions

🛠️ Technologies Used

Python

TensorFlow / Keras

NumPy

Matplotlib

Jupyter Notebook

📬 Contact

If you have questions, ideas, or want to collaborate, feel free to reach out!

Yair Mahfud
📧 yairthfc@gmail.com

🔗 https://www.linkedin.com/in/yairmahfud

🐙 https://github.com/yairthfc
