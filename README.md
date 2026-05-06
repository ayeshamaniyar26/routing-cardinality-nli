# 🧠 MoE Routing Demo — Switch vs GShard (NLI)

This project demonstrates **Mixture of Experts (MoE) routing strategies** using a simulation-based Natural Language Inference (NLI) pipeline.

It compares:

* ⚡ **Switch Transformer (Top-1 routing)**
* 🔀 **GShard (Top-2 routing)**

The app is built using **Streamlit** and runs fully on CPU (no trained models required).

---

## 🚀 Live Demo

*(Add your Streamlit link here after deployment)*
👉 https://your-app.streamlit.app

---

## 📌 Features

* 📊 Interactive comparison of Switch vs GShard routing
* 🧩 Token-level expert assignment visualization
* 📈 Prediction confidence graphs
* 🎯 Uses NLI datasets (SNLI, MNLI, ANLI)
* ⚡ Fully simulation-based (no heavy model files)

---

## 🧠 Key Idea

* **Switch Transformer**

  * Each token → 1 expert (Top-1)
  * Faster but less stable

* **GShard**

  * Each token → 2 experts (Top-2)
  * Outputs are combined (weighted sum)
  * More stable and accurate

---

## 🏗️ Project Structure

```
routing-cardinality-nli/
│── app.py                # Main Streamlit app
│── requirements.txt      # Dependencies
│── README.md             # Project documentation
```

---

## ⚙️ Installation

Clone the repository:

```
git clone https://github.com/ayeshamaniyar26/routing-cardinality-nli.git
cd routing-cardinality-nli
```

Install dependencies:

```
pip install -r requirements.txt
```

---

## ▶️ Run Locally

```
streamlit run app.py
```

---

## 📊 How It Works

1. Load dataset (SNLI / MNLI / ANLI)
2. Select a random premise-hypothesis pair
3. Tokenize input
4. Simulate embeddings
5. Apply routing:

   * Switch → Top-1 expert
   * GShard → Top-2 experts
6. Generate predictions and visualize results

---

## 📚 Datasets Used

* SNLI (Stanford NLI)
* MNLI (Multi-Genre NLI)
* ANLI (Adversarial NLI)

*(Loaded via HuggingFace Datasets with offline fallback support)*

---

## 🛠️ Tech Stack

* Python
* Streamlit
* PyTorch
* NumPy
* Matplotlib

---

## 🎯 Use Cases

* Understanding MoE architectures
* Visual learning for research papers
* Demonstrating routing strategies in NLP
* Educational demo for Deep Learning concepts

---

## ⚠️ Note

This is a **simulation-based demo**:

* No pretrained weights
* No GPU required
* Designed for visualization and understanding

---

## 👩‍💻 Author

**Ayesha Maniyar**
GitHub: https://github.com/ayeshamaniyar26

