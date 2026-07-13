# 🏗️ System Architecture: RainSight AI

## 📊 Overview
RainSight AI is an advanced deep learning-based weather prediction system tailored for the state of Tamil Nadu. It leverages spatial-temporal data (satellite imagery sequences) to predict rainfall intensity (No Rain, Moderate, Heavy) and provides human-interpretable explanations for its predictions using Explainable AI (XAI) techniques.

## 🧱 High-Level Architecture

```mermaid
graph TD
    A[User / Meteorologist] -->|Uploads 6-frame ZIP| B(Streamlit Web Interface)
    B --> C{Data Preprocessing Pipeline}
    C -->|Extracts & Resizes to 64x64| D(Frame Sequence)
    D --> E[CNN Feature Extractor]
    E -->|Spatial Features| F[LSTM Temporal Model]
    F --> G{Classifier}
    
    G -->|No Rain| H[Prediction Output]
    G -->|Moderate| H
    G -->|Heavy| H
    
    H --> I(XAI Module)
    D --> I
    E --> I
    
    I -->|Grad-CAM| J[Heatmap Overlay]
    I -->|LIME| K[Superpixel Segmentation]
    
    H --> L[Tamil Nadu Risk Mapping]
    
    J --> B
    K --> B
    L --> B
```

## 🧩 Core Components

### 1. Frontend & User Interface (Streamlit)
- **Role:** Handles user interaction, file uploads, and data visualization.
- **Technology:** Streamlit, Python, Custom HTML/CSS (Glassmorphism).
- **Features:** 
  - Drag-and-drop file upload for sequential satellite frames.
  - Interactive charts (Plotly) for class probabilities and intensity curves.
  - Real-time rendering of spatial maps and XAI overlays.

### 2. Data Preprocessing Pipeline
- **Role:** Prepares raw satellite imagery for model inference.
- **Workflow:**
  1. ZIP extraction and validation (ensures exactly 6 sequential frames).
  2. Image decoding using OpenCV.
  3. Color space conversion (BGR to RGB) and resizing (64x64 pixels).
  4. Normalization to `[0, 1]` range.
  5. Tensor dimension expansion for batch processing `(1, 6, 64, 64, 3)`.

### 3. Deep Learning Core (CNN + LSTM)
- **Role:** Extracts spatial features and learns temporal patterns to predict rainfall intensity.
- **Architecture:**
  - **TimeDistributed CNN:** Applies convolutional layers independently to each of the 6 frames to extract spatial representations of cloud cover and atmospheric conditions.
  - **LSTM (Long Short-Term Memory):** Processes the sequence of spatial feature vectors to understand the evolution and trajectory of the weather system over time.
  - **Dense Classifier:** Outputs probabilities for three classes: `No Rain`, `Moderate Rain`, and `Heavy Rain`.

### 4. Explainable AI (XAI) Engine
- **Role:** Opens the "black box" of the neural network to provide trust and transparency.
- **Methods:**
  - **Grad-CAM (Gradient-weighted Class Activation Mapping):** Uses the gradients of the target concept flowing into the final convolutional layer to produce a coarse localization map highlighting important regions in the image for predicting the concept.
  - **LIME (Local Interpretable Model-agnostic Explanations):** Segments the image into superpixels and perturbs them to understand which specific localized regions contributed positively to the final prediction.

### 5. Geospatial Risk Mapping
- **Role:** Translates abstract predictions into actionable, location-specific intelligence.
- **Mechanism:**
  - Maps prediction outputs (Risk Levels: 0, 1, 2) to specific geographical coordinates on a structural map of Tamil Nadu.
  - Dynamically adjusts UI elements (pulsing dots, radar glows, alerts) based on the predicted severity for distinct zones (e.g., Ramanathapuram, Chennai, Coimbatore).

## 🗄️ File Structure
- `rainfall_app_v2.py`: Main Streamlit application script containing UI logic, preprocessing, and inference.
- `rain_cnn_lstm.h5`: Pre-trained Keras model weights.
- `tn_map.jpg`: Base map of Tamil Nadu used for risk overlays.
- `dataset/`: Training and validation data (if applicable).
- `MainProject17.ipynb` / `RainSight_AI_v2.ipynb`: Jupyter notebooks used for model training and experimentation.

## 🚀 Deployment & Scalability
- **Current State:** The application is built to run locally or deployed via Streamlit Community Cloud.
- **Future Enhancements:**
  - Containerization using Docker for seamless deployment across cloud environments (AWS, GCP, Azure).
  - Integration with live satellite APIs for real-time, automated inference without manual uploads.
