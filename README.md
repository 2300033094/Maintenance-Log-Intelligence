# 🚗 Maintenance Log Intelligence

## AI-Powered Vehicle Fault Diagnosis from Noisy Technician Logs

**Industrial Hackathon Project | Real-Time Fault Prediction | 98% Accuracy**

---

## 🌟 Project Overview

Modern automotive OEMs generate millions of technician maintenance notes every year. These logs are often informal, acronym-heavy, and multilingual, making manual analysis slow and error-prone.

**Maintenance Log Intelligence** is an end-to-end AI system that automatically analyzes raw maintenance text and predicts vehicle fault categories in real time. The platform combines rule-based intelligence with machine learning to deliver fast, reliable, and explainable diagnostics.

This project was designed and deployed under industrial hackathon conditions with a strong focus on real-world usability.

---

## 🎯 What This System Achieves

✅ Instant fault classification from free-text logs

✅ Hybrid AI model optimized for noisy automotive data

✅ Real-time web dashboard for live predictions

✅ Component-level entity extraction

✅ Production deployment on cloud infrastructure

✅ Lightweight and scalable architecture

---

## 🚀 Live Demo

🌐 **Try the live system:**
https://Chaithanya24.pythonanywhere.com

### Example Predictions

**Input:**
`headlight left side not working bulb burned`

**Output:**
`LIGHTING_SYSTEM (98% confidence)`

---

**Input:**
`brake pad worn out rotor scored`

**Output:**
`BRAKE_SYSTEM (98% confidence)`

---

## 🧠 System Architecture

### 🔹 Hybrid Intelligence Layer

* Rule-based priority engine for high-confidence patterns
* TF-IDF + SVM fallback classifier
* Designed specifically for automotive technician language

### 🔹 Natural Language Processing

* Text normalization and cleaning
* Acronym-aware processing
* Rule-based NER for components and symptoms

### 🔹 Full-Stack Web Platform

* Interactive frontend built with HTML, CSS, and JavaScript
* Flask backend for fast inference
* Responsive purple dashboard UI
* Mobile + desktop compatibility
* Real-time confidence scoring

### 🔹 Production Deployment

* PythonAnywhere WSGI server
* Virtual environment isolation
* Zero cold-start behavior
* Public live endpoint

---

## 📊 Model Performance

* 🎯 Overall Accuracy: **98%**
* ⚡ Typical inference time: **<100 ms**
* 🧩 Fault categories supported: **10**
* 📚 Training data: **1000+ synthetic maintenance logs**
* 🔁 Priority rule ordering:
  **BRAKE > LIGHTING > TRANSMISSION > ENGINE**

The hybrid design ensures both **precision (rules)** and **generalization (ML)**.

---

## 🛠️ Technology Stack

| Layer            | Technology              |
| ---------------- | ----------------------- |
| Machine Learning | scikit-learn (SVM)      |
| Vectorization    | TF-IDF (500 features)   |
| Backend          | Flask                   |
| Frontend         | HTML + CSS + JavaScript |
| Deployment       | PythonAnywhere          |
| Language         | Python 3.10+            |

---

## 👥 Team & Contributions

**Chebrolu Chaithanya Kumar — Lead Developer**

* Designed hybrid fault classification pipeline
* Implemented ML training and optimization
* Built Flask inference backend
* Developed responsive dashboard UI
* Managed cloud deployment (PythonAnywhere)
* Coordinated testing across multiple fault scenarios

---

## 🏁 Hackathon Context

This system was built during an **Industrial AI Hackathon** with the goal of solving real OEM maintenance intelligence problems.

**Key focus areas:**

* Handling noisy technician text
* Delivering real-time predictions
* Building an end-to-end deployable solution
* Ensuring explainability and trust

The project demonstrates rapid prototyping combined with production-minded engineering.

---

## 🚀 Local Setup

```bash
git clone https://github.com/2300033094/Maintenance-Log-Intelligence.git
cd Maintenance-Log-Intelligence
pip install -r requirements.txt
python app.py
```

Open in browser:

```
http://127.0.0.1:5000
```

---

## 🔮 Future Roadmap

* Multilingual support using XLM-RoBERTa
* Deep learning–based NER
* Embedding-based fault clustering
* SHAP explainability dashboard
* Power BI analytics integration

---

## ⭐ Why This Project Matters

Automotive maintenance intelligence is moving toward AI-driven workflows. This project demonstrates how lightweight NLP systems can significantly reduce manual diagnostic effort and enable faster, data-driven service decisions.

---

**Built with focus, speed, and real-world intent.**
