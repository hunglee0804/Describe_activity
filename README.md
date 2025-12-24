
# 🖼️ Describe Activity

**Image Captioning with TensorFlow & Flask (Flickr8k)**

# Demo Video: https://youtu.be/EEHM676GJy8


## 📌 Introduction

**Describe Activity** is an AI-powered web application that generates **natural language descriptions of activities in images**.

Given an input image, the system analyzes visual content and produces a sentence such as:

> *“A child is playing with a dog in the park.”*

This project was developed as part of my preparation for my future.
It demonstrates my knowledge about AI training process — from **data preparation and model training** to **web deployment and inference**. This is the result of my graduation from CS50X, CS50P and CS50AI.

---

## 🎯 Project Goals

* Build an **image captioning model** using deep learning
* Apply **Computer Vision + NLP** in a single system
* Use **TensorFlow / Keras** for model training and inference
* Integrate the trained model into a **Flask web application**
* Make the system easy to run locally on **CPU**

---

## 🧠 Model Overview

The project uses an **Encoder–Decoder architecture**:

* **CNN Encoder**
  Extracts visual features from images
  (features are precomputed and stored as `.npy` files)

* **LSTM Decoder**
  Generates captions word by word based on image features and learned language patterns

* **Training strategy**

  * Teacher forcing
  * Categorical cross-entropy loss
  * Adam optimizer

---
## Diagrams

- Model architecture:

![Model architecture](images/training_model_graph.jpg)

- App flow / Flask routes:

![App flow](images/web_graph.jpg)



## 🗂️ Repository Structure

```
describe_activity/
│
├── app.py                  # Flask application
├── help.py                 # Helper functions for inference & preprocessing
├── load_data.py             # Data loading and preparation utilities
├── training.py              # Model training script
├── testing.py               # Model testing / evaluation
├── model.keras              # Trained Keras model
│
├── .txt files               # Using for split data into train, test, evaluate and caption files
│
├── features/                # Precomputed image feature vectors (.npy)
│   ├── train/
│   ├── val/
│   └── test/
│
├── Flicker8k_Dataset/       # Original raw images
│
├── preprocessed_data/       # Prepared training arrays & vocabulary
│   ├── X_img_train.npy
│   ├── X_img_val.npy
│   ├── X_seq_train.npy
│   ├── X_seq_val.npy
│   ├── y_train.npy
│   ├── y_val.npy
│   └── vocab.pkl
│
├── templates/               # HTML templates (Flask)
├── static/                  # CSS & static assets
│
├── requirements.txt
└── README.md
```

---

## 📦 Dataset

* **Dataset:** Flickr8k
* Each image is paired with one or more human-written captions
* Caption split files:

  * `Flickr_8k.trainImages.txt`
  * `Flickr_8k.devImages.txt`
  * `Flickr_8k.testImages.txt`

The dataset is **not included directly** in the repository due to size.

---

## 📥 Required Data Files

Before running the project, download and unzip the following folders **separately** into the project root:

* `Flicker8k_Dataset.zip`
* `features.zip`
* `preprocessed_data.zip`

```bash
unzip Flicker8k_Dataset.zip
unzip features.zip
unzip preprocessed_data.zip
```

After extraction, the following paths must exist:

```
Flicker8k_Dataset/
features/
preprocessed_data/
```

---

## ⚙️ Installation

## Prerequisites

* Python 3.9+
* pip

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Web Application

1. Make sure all required folders are extracted
2. Start the Flask app:

```bash
flask run
```

3. Open your browser at:

```
http://127.0.0.1:5000
```

Upload an image and the system will generate a caption.

---

## 🐳 Docker Support

* This project supports Docker to ensure a consistent and portable runtime environment.
* Using Docker avoids dependency conflicts and allows the application to run reliably across different systems.
* The container is designed to run CPU-only inference, which is sufficient for serving the trained image captioning model.
---

## 📄 Dockerfile Overview

The Dockerfile is built on Ubuntu 24.04 and performs the following steps:
1. Base Image
* Uses Ubuntu 24.04 for compatibility with TensorFlow and system libraries.

2. System Dependencies
- Installs Python 3, pip, and required system libraries.
* Includes OpenCV runtime dependencies (libgl1, libglib2.0-0).

3. Working Directory
* Sets /app as the working directory inside the container.

4. Project Files
* Copies all project files, including the trained model and data folders, into the container.

5. Python Dependencies
* Installs all required Python libraries from requirements.txt.
* Uses --break-system-packages to comply with Ubuntu 24.04’s Python package management policy.

6. Flask Configuration
* Sets Flask environment variables for host and port.
* Exposes port 5000 for web access.

7. Application Startup
* Launches the Flask web application when the container starts.
---
## 🚀 Build the Docker Image

* Run the following command in the project root directory:
```bash
docker build -t describe-activity .
```
---
## ▶️ Run the Docker Container
```bash
docker run -p 5000:5000 describe-activity
```
* Then open your browser at:
```bash
http://localhost:5000
```
---

## 🔁 Optional: Retraining the Model

If you want to retrain the model using the prepared data:

```bash
python3 training.py
```

> ⚠️ Training on CPU is slow
> Recommended: train on **GPU**

---

## 🧪 Testing

To run model testing or evaluation:

```bash
python3 testing.py
```

The Flask app also performs inference using the saved `model.keras`.

---

## 📊 Results

* Generates meaningful captions for common daily activities
* Works well for people, animals, and outdoor scenes
* Average inference time on CPU: ~1 second per image

---

## 📈 Future Improvements

* Beam search decoding for better captions
* Larger datasets (MS COCO)
* More advanced language modeling
* REST API support
* Docker-based deployment

---

## 👤 Author

**Le Huu Hung**

---

## 🧠 Conclusion

This project shows my ability to design and implement a **complete AI system**, including:

* Data preprocessing
* Deep learning model training
* Model evaluation
* Web deployment using Flask

It reflects how AI models are used in **real applications**, not just experiments!

---



