# 🌧️ RainSight AI: Heavy Rainfall Prediction System

![License](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red)

**RainSight AI** is an advanced, deep-learning-powered meteorological application designed to predict heavy rainfall events using sequential satellite data. Tailored specifically for the coastal and inland regions of Tamil Nadu, it combines robust spatial-temporal modeling with Explainable AI (XAI) to provide transparent, actionable insights.

## 🌟 Key Features

*   **Deep Learning Pipeline:** Utilizes a hybrid **CNN+LSTM** architecture. The CNN extracts spatial features from satellite imagery, while the LSTM models the temporal dynamics across a sequence of 6 frames.
*   **Explainable AI (XAI):**
    *   **Grad-CAM:** Generates heatmaps to visualize the specific cloud formations and atmospheric regions the CNN focuses on.
    *   **LIME:** Provides superpixel segmentation to identify precise boundaries influencing the prediction.
*   **Geospatial Risk Mapping:** Automatically translates predictions into district-level risk alerts overlaid on an interactive map of Tamil Nadu.
*   **Modern UI/UX:** Built with Streamlit, featuring a responsive, "glassmorphism" design with interactive Plotly charts and dynamic micro-animations.

## 🚀 Getting Started

### Prerequisites

*   Python 3.8+
*   pip package manager

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/vinay-attili/Heavy-Rainfall-Prediction-using-Satellite-Data-with-Explainable-AI.git
    cd Heavy-Rainfall-Prediction-using-Satellite-Data-with-Explainable-AI
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *(Note: If `requirements.txt` is missing, ensure you have `numpy`, `opencv-python`, `streamlit`, `plotly`, `tensorflow`, `lime`, and `scikit-image` installed).*

3.  **Ensure assets are present:**
    Make sure `rain_cnn_lstm.h5` (the model) and `tn_map.jpg` (the base map) are located in the root directory.

### Running the Application

Execute the following command in your terminal:

```bash
streamlit run rainfall_app_v2.py
```

The application will launch in your default web browser (typically at `http://localhost:8501`).

## 🖥️ Usage

1.  **Upload Data:** Drag and drop a `.zip` file containing exactly 6 sequential satellite image frames into the upload area.
2.  **Inference:** The system will automatically extract, preprocess, and run the CNN+LSTM model on the sequence.
3.  **Analyze:**
    *   View the confidence scores and class probabilities (`No Rain`, `Moderate`, `Heavy`).
    *   Check the AI Insights for textual analysis of the rainfall trajectory.
    *   Explore the **Grad-CAM** and **LIME** tabs to understand *why* the model made its prediction.
    *   Observe the interactive Tamil Nadu map for localized risk assessments.
4.  **Export:** Download the generated prediction report as a text file.

## 🏗️ Architecture

Please refer to the [ARCHITECTURE.md](ARCHITECTURE.md) document for a detailed breakdown of the system components, data flow, and model structure.

## 📄 License

This project is licensed under the MIT License.
