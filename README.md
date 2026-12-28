# 🚀 Opening the Transformer
### A Deep Dive into Attention, Encoder–Decoder Architecture & Pretrained Language Models

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.16.0-EE4C2C?logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Hugging%20Face-Transformers-yellow?logo=huggingface" />
  <img src="https://img.shields.io/badge/Deep%20Learning-NLP-purple" />
  <img src="https://img.shields.io/badge/Status-Completed-success" />
</p>

<p align="center">
  <b>Understand • Implement • Visualize • Evaluate</b>
</p>

<p align="center">
  <img src="assets/transformer-banner.png" alt="Opening the Transformer Banner" width="70%">
</p>

<p align="center">
  Exploring the architecture behind modern language models through practical experiments and hands-on implementation.
</p>

---

## 📑 Table of Contents

- [Project Overview](#-project-overview)
- [Tools & Technologies](#-tools--technologies-used)
- [Problem Statement](#-problem-statement)
- [Project Fields](#-project-fields--key-concepts)
- [Project Architecture](#-project-architecture)
- [Project Demo](#-project-demo--results)
- [Step-by-Step Implementation](#-step-by-step-implementation)
  - [Task 1 – Introduction to Transformers](#-task-1--introduction-to-transformers)
  - [Task 2 – Understanding Attention](#-task-2--understanding-attention-mechanisms)
  - [Task 3 – Multi-Head Attention & Positional Encoding](#-task-3--multi-head-attention--positional-encoding)
  - [Task 4 – Encoder, Decoder & Attention Masking](#-task-4--encoder-decoder--attention-masking)
  - [Task 5 – Pretrained Transformer Models](#-task-5--pretrained-transformer-models)
  - [Task 6 – Evaluation & NLP Toolkit](#-task-6--model-evaluation--nlp-toolkit)
- [Project Workflow](#-project-workflow)
- [Project Setup](#-project-setup)
- [Repository Structure](#-repository-structure)
- [Architecture & Useful Links](#-architecture--useful-links)
- [Future Improvements](#-future-improvements)
- [Thank You](#-thank-you)

---

## 📖 Project Overview

**Opening the Transformer** is a practical Deep Learning and Natural Language Processing project that explores the internal working of Transformer architecture.

The project moves from fundamental concepts such as tokenization and attention mechanisms to advanced topics such as multi-head attention, positional encoding, encoder-decoder architecture, causal masking, and pretrained language models.

It also explores how modern Transformer models can perform real-world NLP tasks, including sentiment analysis, text generation, summarization, and language translation.

This project combines theoretical understanding with Python implementation, experiments, visualizations, and model evaluation.

## 🛠️ Tools & Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11 | Core programming |
| PyTorch 2.16.0 | Tensor operations and deep learning |
| Hugging Face Transformers | Pretrained Transformer models |
| Hugging Face Datasets | Dataset loading |
| NumPy | Numerical computations |
| Pandas | Data manipulation |
| Matplotlib | Visualization |
| Scikit-learn | Evaluation metrics |
| Jupyter Notebook | Experimentation |
| VS Code | Development environment |

## 🎯 Problem Statement

Transformer models have changed the field of Natural Language Processing. However, understanding how these models process text, calculate attention, represent word positions, and generate meaningful outputs can be challenging.

The objective of this project is to understand the working principles of Transformer architecture through practical implementation.

The project investigates different attention mechanisms, explores encoder and decoder structures, works with pretrained language models, and evaluates their behavior on NLP tasks.

## 🧠 Project Fields & Key Concepts

- Deep Learning
- Natural Language Processing
- Transformer Architecture
- Tokenization and Embeddings
- Scaled Dot-Product Attention
- Luong Attention
- Multi-Head Attention
- Positional Encoding
- Layer Normalization
- Bidirectional Attention
- Causal Attention and Masking
- Cross-Attention
- Key-Value Cache
- BERT, GPT-2 and T5
- Sentiment Analysis
- Text Summarization
- Machine Translation

---

## 🏗️ Project Architecture

The following diagram summarizes the major concepts explored in this project.

```mermaid
flowchart TD
    A["Input Text"] --> B["Tokenization"]
    B --> C["Token Embeddings"]
    C --> D["Positional Information"]
    D --> E["Attention Mechanisms"]
    E --> F["Multi-Head Attention"]
    F --> G["Transformer Architecture"]
    G --> H["Pretrained Models"]
    H --> I["NLP Applications"]

    I --> J["Sentiment Analysis"]
    I --> K["Text Generation"]
    I --> L["Summarization"]
    I --> M["Translation"]

    style A fill:#164e63,color:#fff
    style G fill:#4338ca,color:#fff
    style H fill:#6b21a8,color:#fff
    style I fill:#065f46,color:#fff
```

## 📊 Project Demo & Results

The project includes visual experiments and model evaluation results.

### Task 6 – Sentiment Evaluation

<p align="center">
  <img src="plots/task6_confusion_matrix.png" width="65%" alt="Sentiment Confusion Matrix"/>
</p>

**Evaluation summary:**

| Metric | Result |
|---|---:|
| Test reviews | 200 |
| Accuracy | 87% |
| Confusion matrix – True Negative | 94 |
| False Positive | 10 |
| False Negative | 16 |
| True Positive | 80 |

### Sequence Length vs Accuracy

<p align="center">
  <img src="plots/task6_sequence_length_accuracy.png" width="75%" alt="Accuracy vs Sequence Length"/>
</p>

| Maximum Length | Accuracy | Execution Time |
|---:|---:|---:|
| 64 | 75.00% | 15.36 sec |
| 128 | 77.50% | 18.79 sec |
| 256 | 84.00% | 29.39 sec |
| 512 | 87.00% | 55.13 sec |

**Observation:** Increasing the maximum sequence length improved the measured sentiment accuracy in this experiment, but also increased execution time.

### Inference Time Analysis

<p align="center">
  <img src="plots/task6_inference_time.png" width="75%" alt="Transformer Inference Time"/>
</p>

The inference experiment compares DistilBERT forward-pass time across different input sequence lengths.

### NLP Toolkit

The final toolkit combines three NLP operations:

- Sentiment prediction
- Text summarization
- French translation

Results are saved in:

- `task6_text_toolkit_results.csv`
- `task6_edge_case_results.csv`

---

# 🔬 Step-by-Step Implementation

## 🔹 Task 1 – Introduction to Transformers

<p align="center">
  <img src="assets/task1-task1.jpg" alt="Task 1 - Introduction to Transformers" width="60%">
</p>

### 🎯 Objective

Understand the basic working of Transformer models and explore pretrained models using Hugging Face.

### 📚 Concepts Covered

- Transformer introduction
- Tokenization
- Pretrained model loading
- Model configuration
- Input IDs and attention masks
- Understanding model outputs

### ⚙️ Implementation

The task explores how raw text is converted into tokens and how a pretrained Transformer model processes those tokens.

Example implementation pattern:

```python
from transformers import AutoTokenizer, AutoModel

model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

text = "The cat drinks milk because it is hungry."

inputs = tokenizer(text, return_tensors="pt")

outputs = model(**inputs)

print("Tokens:", tokenizer.convert_ids_to_tokens(inputs["input_ids"][0]))
print("Model Output Shape:", outputs.last_hidden_state.shape)
```

### 🔍 What We Learned

- How text is converted into tokens.
- How token IDs represent text numerically.
- How attention masks identify valid tokens.
- How pretrained models generate contextual representations.

---

## 🔹 Task 2 – Understanding Attention Mechanisms

### 🎯 Objective

Understand how attention mechanisms help Transformer models identify relationships between words in a sequence.

### 📚 Concepts Covered

- Query, Key and Value
- Scaled Dot-Product Attention
- Softmax operation
- Luong Attention
- Attention score calculation
- Attention Heatmap

### ⚙️ Core Attention Formula

\[
Attention(Q,K,V)=
softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

### 🔍 Implementation Focus

- Calculate attention scores.
- Apply scaling and softmax.
- Explore Luong attention.
- Visualize attention weights using heatmaps.

### 📊 Visualization

<p align="center">
  <img src="plots/task2_attention_heatmap.png" width="80%" alt="Task 2 Attention Heatmap"/>
</p>

### 🔍 What We Learned

Attention allows a model to focus on relevant parts of an input sequence while processing each token.

---

## 🔹 Task 3 – Multi-Head Attention & Positional Encoding

<p align="center">
  <img src="assets/task1-task2.jpg" alt="Task 1 - Introduction to Transformers" width="50%">
</p>

### 🎯 Objective

Explore how multiple attention heads capture different relationships and how positional information helps models understand token order.

### 📚 Concepts Covered

- Multi-Head Attention
- Positional Encoding
- Learned Positional Embeddings
- Head Entropy
- Layer Normalization
- Similarity Analysis

### ⚙️ Core Formula

\[
MultiHead(Q,K,V)=
Concat(head_1,\ldots,head_h)W^O
\]

Each attention head learns to represent different relationships in the input.

### 📊 Visualizations

**1. Multi-Head Attention**

<p align="center">
  <img src="plots/task3_multi_head_attention.png" width="80%" alt="Multi Head Attention"/>
</p>

**2. Positional Encoding**

<p align="center">
  <img src="plots/task3_positional_encoding.png" width="80%" alt="Positional Encoding"/>
</p>

**3. Head Entropy Comparison**

<p align="center">
  <img src="plots/task3_head_entropy_comparison.png" width="80%" alt="Head Entropy Comparison"/>
</p>

**4. Learned Position Similarity**

<p align="center">
  <img src="plots/task3_learned_position_similarity.png" width="80%" alt="Learned Position Similarity"/>
</p>

### 🔍 What We Learned

- Multiple heads can learn different attention patterns.
- Positional information helps preserve sequence order.
- Attention entropy can be used to study the distribution of attention weights.

---

## 🔹 Task 4 – Encoder, Decoder & Attention Masking

### 🎯 Objective

Understand how encoder and decoder components process sequences and how different attention masks control information flow.

### 📚 Concepts Covered

- Encoder and Decoder Architecture
- Bidirectional Attention
- Causal Attention
- Causal Masking
- Padding Masking
- GPT-2 Attention
- Parameter Distribution

### ⚙️ Core Implementation Concept

Causal masking prevents a token from attending to future tokens.

```python
causal_mask = torch.triu(
    torch.ones(seq_len, seq_len),
    diagonal=1
).bool()
```

### 📊 Visualizations

**1. Bidirectional Attention**

<p align="center">
  <img src="plots/task4_bidirectional_attention.png" width="80%" alt="Bidirectional Attention"/>
</p>

**2. Causal Attention From Scratch**

<p align="center">
  <img src="plots/task4_causal_attention_from_scratch.png" width="80%" alt="Causal Attention From Scratch"/>
</p>

**3. Causal Mask**

<p align="center">
  <img src="plots/task4_causal_mask.png" width="80%" alt="Causal Mask"/>
</p>

**4. GPT-2 Causal Attention**

<p align="center">
  <img src="plots/task4_gpt2_causal_attention.png" width="80%" alt="GPT-2 Causal Attention"/>
</p>

**5. Padding Attention**

<p align="center">
  <img src="plots/task4_padding_attention.png" width="80%" alt="Padding Attention"/>
</p>

**6. Parameter Distribution**

<p align="center">
  <img src="plots/task4_parameter_distribution.png" width="80%" alt="Parameter Distribution"/>
</p>

### 🔍 What We Learned

- Encoder-style attention can use contextual information from both directions.
- Decoder-style causal attention restricts access to future tokens.
- Padding masks help models ignore padded positions.
- Different Transformer architectures use different attention patterns.

---

## 🔹 Task 5 – Pretrained Transformer Models

### 🎯 Objective

Explore pretrained Transformer models and understand their architecture and practical behavior.

### 🤖 Models Explored

| Model | Architecture | Main Use |
|---|---|---|
| DistilBERT | Encoder-only | Text understanding and sentiment |
| GPT-2 | Decoder-only | Autoregressive text generation |
| T5 | Encoder–Decoder | Text-to-text tasks |

### 📚 Concepts Covered

- Pretrained Language Models
- Encoder–Decoder Cross-Attention
- Key-Value Cache
- Text Generation
- Model Inference

### 📊 Visualizations

**1. Cross-Attention**

<p align="center">
  <img src="plots/task5_cross_attention.png" width="80%" alt="Cross Attention"/>
</p>

**2. Key-Value Cache Comparison**

<p align="center">
  <img src="plots/task5_kv_cache_comparison.png" width="80%" alt="Key Value Cache"/>
</p>

### 🔍 What We Learned

- DistilBERT is useful for understanding input text.
- GPT-2 generates text one token at a time using causal attention.
- T5 follows an encoder-decoder text-to-text approach.
- Cross-attention connects decoder representations with encoder outputs.
- Key-value caching can reduce repeated computation during autoregressive generation.

---

## 🔹 Task 6 – Model Evaluation & NLP Toolkit

### 🎯 Objective

Evaluate a pretrained sentiment model, analyze sequence length and inference time, experiment with GPT-2 generation, and build a practical NLP toolkit.

### 6.1 – DistilBERT Sentiment Evaluation

- Loaded the IMDB test dataset.
- Selected 200 reviews using a seeded shuffle.
- Used pretrained DistilBERT sentiment classification.
- Evaluated predictions using accuracy, precision, recall and F1-score.
- Generated a confusion matrix.

**Results:**

| Metric | Result |
|---|---:|
| Accuracy | 87% |
| Precision | Approximately 88.89% |
| Recall | Approximately 83.33% |
| F1-score | Approximately 86% |

### 6.2 – Sequence Length Experiment

Tested maximum sequence lengths of 64, 128, 256 and 512.

| Max Length | Accuracy |
|---:|---:|
| 64 | 75.00% |
| 128 | 77.50% |
| 256 | 84.00% |
| 512 | 87.00% |

**Observation:** Longer input sequences improved the measured accuracy in this experiment, with higher computational cost.

### 6.3 – Inference Time Analysis

Measured DistilBERT forward-pass time at multiple sequence lengths after warm-up.

The experiment demonstrates how sequence length affects inference performance and computational requirements.

### 6.4 – GPT-2 Text Generation

Used GPT-2 with greedy decoding to explore factual text generation.

Prompts included:

- The capital of Australia is
- Pride and Prejudice was written by
- The telephone was invented by

Generated responses were examined and manually categorized as correct, partly correct or wrong.

### 6.5 – NLP Text Toolkit

Developed a `text_toolkit(text)` function that combines:

1. **Sentiment Analysis:** DistilBERT predicts positive or negative sentiment with a score.
2. **Text Summarization:** T5 generates a short summary.
3. **French Translation:** T5 translates the summary into French.

Test categories:

- Movie Review
- News Paragraph
- My Own Passage

### 6.6 – Edge Case Handling

Tested the toolkit with:

- Empty input
- Very long input

The function provides a clear message for empty text and handles long text using truncation.

### 6.7 – Project Reflection

The project helped develop an understanding of Transformer architecture, attention mechanisms, pretrained models, and practical NLP applications.

Important observations:

- Longer input sequences can improve performance but increase inference time.
- Pretrained models make advanced NLP tasks accessible.
- Generated text must be evaluated because language models can produce incorrect information.
- Transformer models require significant computational resources for longer sequences.

---

## 🔄 Project Workflow

```mermaid
flowchart TD
    A["Start Project"] --> B["Load Libraries & Models"]
    B --> C["Prepare Text Inputs"]
    C --> D["Explore Transformer Architecture"]
    D --> E["Implement Attention Mechanisms"]
    E --> F["Study Encoder & Decoder"]
    F --> G["Explore Pretrained Models"]
    G --> H["Evaluate Model Performance"]
    H --> I["Build NLP Toolkit"]
    I --> J["Save Results & Visualizations"]
    J --> K["Export Notebook to HTML"]
    K --> L["Document Project"]
```

## ⚙️ Project Setup

### 1. Clone the Repository

```bash
git clone https://github.com/dhorajiyamisri/DL_PR6-Transformer-Project.git
```

### 2. Open the Project Folder

```bash
cd DL_PR6-Transformer-Project
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the notebook available inside the `notebooks/` directory.

**Note:** Pretrained models and datasets may require an internet connection on first download. Model execution time depends on hardware and input size.

---

## 📁 Repository Structure

```text
DL_PR6-Transformer-Project/
│
├── notebooks/
│   └── Project Notebook
│
├── plots/
│   ├── task2_attention_heatmap.png
│   ├── task3_multi_head_attention.png
│   ├── task3_positional_encoding.png
│   ├── task3_head_entropy_comparison.png
│   ├── task3_learned_position_similarity.png
│   ├── task4_bidirectional_attention.png
│   ├── task4_causal_attention_from_scratch.png
│   ├── task4_causal_mask.png
│   ├── task4_gpt2_causal_attention.png
│   ├── task4_padding_attention.png
│   ├── task4_parameter_distribution.png
│   ├── task5_cross_attention.png
│   ├── task5_kv_cache_comparison.png
│   ├── task6_confusion_matrix.png
│   ├── task6_inference_time.png
│   └── task6_sequence_length_accuracy.png
│
├── PR6.html
├── requirements.txt
├── task6_edge_case_results.csv
└── task6_text_toolkit_results.csv
```

---

## 🔗 Architecture & Useful Links

Explore the project through the following resources:

| Resource | Link |
|---|---|
| GitHub Repository | [View Source Code](https://github.com/dhorajiyamisri/DL_PR6-Transformer-Project) |
| GitDiagram | [Explore Interactive Architecture](https://gitdiagram.com/dhorajiyamisri/DL_PR6-Transformer-Project) |
| Gitingest | [Explore Repository Context](https://gitingest.com/dhorajiyamisri/DL_PR6-Transformer-Project) |
| HTML Notebook | [View PR6.html](PR6.html) |
| Notebook Files | [Explore Notebooks](notebooks/) |
| Project Visualizations | [Explore Plots](plots/) |

## 🚀 Future Improvements

- Fine-tune pretrained Transformer models on custom datasets.
- Compare additional pretrained language models.
- Explore multilingual NLP applications.
- Improve inference speed and memory efficiency.
- Build an interactive web application for the NLP toolkit.
- Experiment with larger datasets and additional evaluation metrics.

---

## 🙌 Thank You!

Thank you for exploring **Opening the Transformer**!

This project represents a practical learning journey through Transformer architecture, attention mechanisms, pretrained language models, and real-world NLP applications.

If you find this project useful, please consider giving the repository a ⭐ on GitHub.

<p align="center">
  **Created with ❤️ by Misari Dhorajiya**
</p>

<p align="center">
  <a href="https://github.com/dhorajiyamisri">GitHub Profile</a> •
  <a href="https://github.com/dhorajiyamisri/DL_PR6-Transformer-Project">Project Repository</a>
</p>
