# Inside the Neural Operator: Exploring AI-Based Solvers for Parametric PDEs

This repository contains code, trained models, and presentation assets for our REU research project investigating **Fourier Neural Operators (FNOs)** as mesh-independent solvers for parametric Partial Differential Equations (PDEs), evaluated on the 2D Darcy Flow benchmark.

---

## 📊 Project Overview

Numerical simulation of Partial Differential Equations (PDEs) is the cornerstone of physical modeling. However, traditional numerical solvers (e.g., Finite Element, Finite Difference methods) are computationally prohibitive when repeated over thousands of parameter configurations. 

This project studies the **Fourier Neural Operator (FNO)**, a state-of-the-art scientific machine learning architecture that learns discretization-invariant mappings between infinite-dimensional function spaces. By training in the frequency domain, FNO maps inputs to outputs in a single forward pass, bypassing iterative solvers.

---

## 🚀 Key Results

### 1. Accuracy & Resolution Generalization
We trained FNO models under different resolution configurations to benchmark discretization generalization:
- **Model A (Super-Resolution, 32 \u2192 128)**: Trained on $32\times32$ grids, evaluated zero-shot on $128\times128$ test grids.
- **Model B (Native, 128 \u2192 128)**: Trained natively on $128\times128$ grids, evaluated on $128\times128$ test grids.

| Model Name | Training Resolution | Test Resolution | Relative L2 Error |
| :--- | :---: | :---: | :---: |
| **FNO 32 \u2192 128** | $32 \times 32$ | $128 \times 128$ | **0.093938 (9.39%)** |
| **FNO 128 \u2192 128** | $128 \times 128$ | $128 \times 128$ | **0.020766 (2.08%)** |

*Takeaway: FNO generalizes zero-shot across resolutions (Model A L2 error < 9.4%), but native grid training (Model B) yields a **4.5\u00d7 error reduction** by capturing fine sub-grid physical channels.*

### 2. Computational Speedups
We benchmarked the FNO inference time against traditional numerical solvers:
- **Fast Fourier Transform (FFT) Inference**: **2 ms**
- **Finite-Element Numerical Solver**: **180 ms**
- **Acceleration Factor**: **90\u00d7 faster** surrogate simulations.

---

## 📂 Repository Directory Structure

Our modifications and project additions are organized as follows:
```text
├── checkpoints/                   # Trained model weight checkpoints (.pt files)
│     ├── darcy_fno_train32_test128_h1.pt    # Model A weights
│     └── darcy_fno_train128_test128_h1.pt   # Model B weights
│
├── myExperiments/                 # Custom scripts and experimental codebase
│     ├── train_my_fno.py          # Training loop script with H1 Sobolev loss
│     ├── inspect_fno.py           # Verification and dimension inspector
│     └── Testing/
│           ├── predict.py         # Inference and evaluation script
│           └── Final Model Testing/
│                 ├── test_fno_128to128.py
│                 └── evaluate_compare_fno.py
│
├── poster_web/                    # Interactive web-based research poster (HTML/CSS)
│     ├── index.html               # Poster markup with split-merge workflow diagram
│     ├── styles.css               # Print-ready and responsive styles
│     └── images/                  # High-DPI results plots and flowcharts
│
├── poster.pdf                     # Final 48" x 36" presentation PDF
├── poster.pptx                    # Final PowerPoint template (fully editable)
└── README.md                      # Documentation
```

---

## ⚙\ufe0f Setup & Reproduction

### Prerequisites
Setup a virtual environment under your choice of OS (e.g., Ubuntu Linux) and install dependencies:
```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/neuraloperator.git
cd neuraloperator

# Install package and dependencies
pip install -r requirements.txt
pip install -e .
```

### Training
To train the FNO model from scratch using the Sobolev H1 loss pipeline:
```bash
python myExperiments/train_my_fno.py
```

### Evaluation
To load the saved checkpoints and evaluate prediction errors against test databases:
```bash
python myExperiments/Testing/Final+Model+Testing/evaluate_compare_fno.py
```

---

## 📜 References & Acknowledgements
- **Paper**: Li, Z. et al. (2020). *Fourier Neural Operator for Parametric Partial Differential Equations*. [arXiv:2010.08895](https://arxiv.org/abs/2010.08895).
- **Framework**: Built on the official [NeuralOperator](https://github.com/neuraloperator/neuraloperator) repository.
- **Support**: Funded by the REU Program. Special thanks to our Faculty Mentors and the departmental computing lab.
