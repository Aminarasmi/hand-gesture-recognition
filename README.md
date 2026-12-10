# 🖐️ Hand Gesture Interaction System

### Real-Time Computer Vision Applications Using Python, OpenCV, MediaPipe, and Machine Learning

A collection of interactive computer vision applications that allow users to control digital experiences using hand gestures captured through a webcam.

The project explores **hand tracking, gesture recognition, human-computer interaction (HCI), and machine learning** through applications such as virtual drawing, gesture-controlled games, environmental transformations, and experimental American Sign Language (ASL) recognition.

## 📌 Project Overview

The Hand Gesture Interaction System uses a webcam to capture hand movements and MediaPipe to identify hand landmarks.

These landmarks are processed to recognize gestures and perform different actions in real time, creating touch-free interactive experiences.

The project demonstrates how computer vision can be used to build intuitive, accessible, and engaging human-computer interfaces.

## ✨ Features

### 🎨 1. Air Canvas

A virtual drawing application that allows users to draw in the air using their index finger.

**Features:**
- Real-time fingertip tracking
- Multiple drawing brushes and colors
- Creative flower and decorative brush effects
- Gesture-based drawing interactions
- Interactive drawing canvas

### 🍉 2. Fruit Slice Ninja

A webcam-based interactive game inspired by fruit-slicing mechanics.

**Features:**
- Slice animated fruits using index-finger movements
- Real-time hand tracking
- Score calculation
- Bomb obstacles
- Animated visual effects
- Webcam-based gameplay

### 🌍 3. Elemental World

An interactive environment that responds to hand gestures through animated transformations.

**Features:**
- Floating island with trees and terrain
- Burning and destruction effects
- Nature restoration animations
- Gesture-controlled rotation
- Zoom controls
- Webcam-based interaction

**Gesture controls:**

| Gesture | Action |
|---|---|
| ✊ Closed fist | Burn the island |
| 🖐️ Open palm | Restore the island |
| ☝️ Index finger | Rotate the island |
| 🤏 Pinch | Zoom in or out |

### 🤟 4. ASL Gesture Recognition

An experimental machine learning application for recognizing selected American Sign Language hand signs.

**Features:**
- Hand landmark extraction using MediaPipe
- Training data collection
- Machine learning model training
- Real-time hand sign prediction
- Experimental word-building functionality

**Note:** This module recognizes selected hand gestures and is not a complete sign language translation system.

### 🖐️ 5. Hand Tracking and Gesture Recognition

Core computer vision applications demonstrating hand landmark detection and gesture-based interaction.

**Features:**
- Webcam-based hand detection
- Hand landmark tracking
- Finger movement analysis
- Gesture identification
- Real-time visual feedback

### Shadow Vanish Jutsu

A Naruto-inspired interactive visual effect using real-time hand gesture recognition and computer vision.

**Features**
- Two-handed ninja hand sign recognition
- Gesture-controlled disappearance and reappearance
- Animated smoke particle effects
- Background replacement
- Real-time hand tracking using MediaPipe

**Controls**

| Control | Action |
|---|---|
| B | Capture empty background |
| Ninja hand sign | Activate jutsu |
| V | Manual disappearance or reappearance |
| Q | Quit |

**Run the application**

```bash
python ninja_jutsu.py
```

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Webcam capture and image processing |
| MediaPipe Tasks | Hand detection and landmark tracking |
| NumPy | Numerical calculations |
| Pandas | Dataset processing |
| Scikit-learn | Machine learning model training |
| Joblib | Saving and loading trained models |

## 📂 Project Structure

```text
Hand-Gesture-Interaction-System/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── air_canvas_brushes.py
├── air_drawing.py
├── fruit_slice_game.py
├── fruit_slice_game_animations.py
├── elemental_world.py
├── gesture_recognition.py
├── hand_tracking.py
├── camera_test.py
│
└── asl/
    ├── collect_data.py
    ├── train_model.py
    ├── predict_asl.py
    ├── word_builder.py
    └── requirements.txt
```

Some model files and datasets are excluded from the public repository.

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Hand-Gesture-Interaction-System.git
cd Hand-Gesture-Interaction-System
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Download the MediaPipe Hand Landmarker Model

Some applications require the `hand_landmarker.task` model file.

Download it from the official MediaPipe documentation:

https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python

Place the downloaded model in the project directory, or in the location expected by the application.

### 5. Run an Application

**Air Canvas**

```bash
python air_canvas_brushes.py
```

**Fruit Slice Ninja**

```bash
python fruit_slice_game.py
```

**Elemental World**

```bash
python elemental_world.py
```

**Hand Tracking**

```bash
python hand_tracking.py
```

**ASL Recognition**

```bash
python asl/predict_asl.py
```

The ASL application requires a compatible trained model. If the model is not included, run the data collection and training scripts first.

Application-specific filenames, model paths, and dependencies should be checked before running.

## 🧠 How It Works

The general workflow is:

1. **Webcam Input:** OpenCV captures real-time video frames.
2. **Hand Detection:** MediaPipe detects the hand and identifies its landmarks.
3. **Feature Extraction:** Hand landmark coordinates and finger positions are processed.
4. **Gesture Recognition:** Rules or a trained machine learning model identify the gesture.
5. **Action Execution:** The application performs the corresponding action.
6. **Visual Feedback:** Updated graphics or predictions appear on the screen.

Different applications use different gesture controls and processing techniques.

## 🔒 Privacy and Security

This repository is intended to contain source code and documentation without exposing sensitive information.

The following files are excluded where applicable:

- API keys, passwords, and `.env` files
- Virtual environments
- Python cache files
- Personal webcam recordings
- Private training datasets
- Model files that have not been cleared for redistribution

Webcam processing is performed locally by the Python applications. Users should review individual scripts and dependencies before running them.

## 🚀 Future Enhancements

- Improve gesture recognition accuracy and stability
- Add more interactive computer vision applications
- Enhance visual effects and animations
- Improve user interface design
- Expand the collection of recognized hand signs
- Optimize performance for lower-end systems
- Develop a unified application launcher

## 🎯 Learning Outcomes

This project provided practical experience in:

- Computer vision
- Real-time image processing
- Hand landmark detection
- Gesture recognition
- Machine learning
- Human-computer interaction
- Python application development
- Interactive interface design

## 📚 References

- [MediaPipe Documentation](https://ai.google.dev/edge/mediapipe)
- [OpenCV Documentation](https://docs.opencv.org/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)

## 👩‍💻 Author

**Amina K K**

MSc Computer Science — Specialization in Artificial Intelligence

---

⭐ If you find this project interesting, consider starring the repository!