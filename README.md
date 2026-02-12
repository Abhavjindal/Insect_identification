# 🐜 Agentic AI Insect Recognition System

A multi-agent AI system for agricultural pest recognition using **EfficientNet + CBAM Attention**, embedding-based verification, confidence reasoning, decision orchestration, and Grad-CAM explainability.

This project demonstrates a production-style deep learning architecture built with modular AI agents that collaboratively verify and explain predictions.

---

## 🚀 Key Features

- 🔥 EfficientNet-B0 with CBAM Attention
- ⚡ GPU-Accelerated Training (CUDA Support)
- 🧠 Embedding-Based Similarity Verification
- 📊 Confidence Evaluation Agent
- ⚖️ Decision Orchestration Agent
- 🔎 Grad-CAM Explainable AI
- 🏗 Modular Multi-Agent Architecture
- 📁 External Dataset Integration (Clean Repository Design)

---

## 🧠 System Architecture

```
Input Image
      │
      ▼
Vision Agent (CNN Prediction)
      │
      ▼
Similarity Agent (Embedding Verification)
      │
      ▼
Confidence Agent (Confidence Analysis)
      │
      ▼
Decision Agent (Final Intelligent Decision)
      │
      ▼
Explainability Agent (Grad-CAM Heatmap)
```

---

## 📂 Project Structure

```
AI_PROJECT/
│
├── insect_agentic_app/
│     ├── agents/
│     │     ├── vision_agent.py
│     │     ├── similarity_agent.py
│     │     ├── confidence_agent.py
│     │     ├── decision_agent.py
│     │     ├── explainability_agent.py
│     │
│     ├── model/
│     │     ├── efficientnet_attention.py
│     │     ├── train.py
│     │
│     ├── config.py
│
├── test_vision.py
├── requirements.txt
├── README.md
```

---

## 🛠 Installation

```

Create virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 🧪 Training the Model

```bash
python -m insect_agentic_app.model.train
```

This will:

- Load EfficientNet pretrained weights
- Train using GPU (if available)
- Save model weights
- Generate embedding database

---

## 🧪 Running Inference

```bash
python test_vision.py
```

Example Output:

```
Vision Prediction: whitefly
Vision Confidence: 1.0
Similarity Score: 0.97
Confidence Level: HIGH
Final Decision: whitefly
Status: CONFIRMED
Grad-CAM saved at: gradcam_output.jpg
```

---

## 📊 Technologies Used

- PyTorch
- EfficientNet
- CBAM Attention
- OpenCV
- CUDA
- Cosine Similarity
- Grad-CAM
- Modular AI Agent Design

---

## 📁 Dataset

The dataset is **not included in this repository**.

Expected external structure:

```
insect_dataset/
    healthy/
    whitefly/
```

---

## 🧠 Why This Project Is Different

Unlike standard CNN classifiers, this system:

- Uses embedding similarity for verification
- Applies multi-agent reasoning before final decision
- Generates explainable Grad-CAM visualizations
- Follows production-style modular architecture

This makes it more reliable, interpretable, and scalable.

---

## 👨‍💻 Author

**Abhav Jindal**

AI & Deep Learning Enthusiast  
CUDA-enabled training | Explainable AI | Agentic Architectures
