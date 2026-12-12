# gpuking

Machine Learning practical codes — Neural Networks, Find-S / Candidate Elimination, Naive Bayes, Random Forest and k-NN. Every program is a single, standalone `.py` file.

## Quick Start

```bash
git clone https://github.com/cpuking/gpuking.git && cd gpuking
```

Install steps (pinned versions that work together) are in [`install_commands.txt`](install_commands.txt). Minimum setup:

```bash
pip install "numpy==1.26.4" pandas scipy scikit-learn "tensorflow==2.16.1" --break-system-packages
```

> Do **not** install `tensorflow` / `keras` / `ml_dtypes` without version pins — they pull numpy 2.x and break the setup.

Run any file with:

```bash
python3 <filename>.py
```

Or fetch a single file directly:

```bash
curl -O https://raw.githubusercontent.com/cpuking/gpuking/main/<filename>.py
```

---

## Index of Codes

### 1. Neural Networks

| File | What it does | Needs | Data |
|------|--------------|-------|------|
| [`and.py`](and.py) | Perceptron for AND gate | numpy | built-in |
| [`or.py`](or.py) | Perceptron for OR gate | numpy | built-in |
| [`nand_nor.py`](nand_nor.py) | Perceptron for NAND and NOR gates | numpy | built-in |
| [`xor.py`](xor.py) | XOR using a small Keras network (hidden layer) | numpy, tensorflow | built-in |
| [`iris.py`](iris.py) | Iris classification, tries different learning rates / epochs | numpy, scikit-learn, tensorflow | `load_iris` |
| [`diabetes.py`](diabetes.py) | Diabetes prediction with a Keras NN (lr / epochs sweep) | pandas, scikit-learn, tensorflow | `diabetes.csv` |
| [`heart.py`](heart.py) | Heart disease prediction with a Keras NN (lr / epochs sweep) | pandas, scikit-learn, tensorflow | `heart.csv` |

### 2. Concept Learning

| File | What it does | Needs | Data |
|------|--------------|-------|------|
| [`find_s.py`](find_s.py) | Find-S algorithm, prints the final hypothesis | pandas | `enjoysports.csv` |
| [`candidate_elimination.py`](candidate_elimination.py) | Candidate Elimination (specific and general boundaries) | pandas | `enjoysports.csv` |

### 3. Naive Bayes

| File | What it does | Needs | Data |
|------|--------------|-------|------|
| [`multinomial_nb.py`](multinomial_nb.py) | Multinomial NB for text classification (CountVectorizer) | pandas, scikit-learn | `multinomial_naive_bayes_text_dataset for slip.csv` |
| [`student_nb.py`](student_nb.py) | Gaussian NB on student performance | pandas, scikit-learn | `naive_bayes_student_performance_dataset.csv` |
| [`weather_nb.py`](weather_nb.py) | Categorical NB on weather data, prints posterior probabilities | pandas, scikit-learn | `Weather.csv` |

### 4. Random Forest

| File | What it does | Needs | Data |
|------|--------------|-------|------|
| [`rf_mnist.py`](rf_mnist.py) | Random Forest on MNIST digits | scikit-learn | `fetch_openml('mnist_784')` (downloads) |
| [`rf_mentalhealth.py`](rf_mentalhealth.py) | Random Forest on mental health data | pandas, scikit-learn | `RF_MentalHealthdata.csv` |
| [`rf_customer.py`](rf_customer.py) | Customer purchase prediction with confusion matrix and classification report | pandas, scikit-learn | `CustomerPurchase.csv` |

### 5. k-Nearest Neighbours (k-NN)

| File | What it does | Needs | Data |
|------|--------------|-------|------|
| [`knn_iris.py`](knn_iris.py) | k-NN on Iris, prints accuracy | scikit-learn | `load_iris` |
| [`knn_brightness.py`](knn_brightness.py) | Classifies a colour (Red / Blue) from brightness and saturation | pandas, scikit-learn | built-in |
| [`knn_sugar.py`](knn_sugar.py) | Predicts sugar (diabetes) from BMI and age | pandas, scikit-learn | built-in |
| [`knn_student.py`](knn_student.py) | Predicts student result from study and sleep hours | pandas, scikit-learn | `StudentResult.csv` |

---

## Datasets

Files marked with a `.csv` above are **not included** in this repo. Place them in the same folder as the script before running, otherwise you'll get a `FileNotFoundError`.

| Dataset | Used by |
|---------|---------|
| `enjoysports.csv` | `find_s.py`, `candidate_elimination.py` |
| `diabetes.csv` | `diabetes.py` |
| `heart.csv` | `heart.py` |
| `multinomial_naive_bayes_text_dataset for slip.csv` | `multinomial_nb.py` |
| `naive_bayes_student_performance_dataset.csv` | `student_nb.py` |
| `Weather.csv` | `weather_nb.py` |
| `RF_MentalHealthdata.csv` | `rf_mentalhealth.py` |
| `CustomerPurchase.csv` | `rf_customer.py` |
| `StudentResult.csv` | `knn_student.py` |

## Package Cheat Sheet

| Package | Files |
|---------|-------|
| numpy | `and`, `or`, `nand_nor`, `xor`, `iris` |
| pandas | everything except `and`, `or`, `nand_nor`, `xor`, `iris`, `rf_mnist`, `knn_iris` |
| scikit-learn | `iris`, `diabetes`, `heart`, all NB, all RF, all k-NN |
| tensorflow | `xor`, `iris`, `diabetes`, `heart` |

## Files

```
gpuking/
├── and.py
├── or.py
├── nand_nor.py
├── xor.py
├── iris.py
├── diabetes.py
├── heart.py
├── find_s.py
├── candidate_elimination.py
├── multinomial_nb.py
├── student_nb.py
├── weather_nb.py
├── rf_mnist.py
├── rf_mentalhealth.py
├── rf_customer.py
├── knn_iris.py
├── knn_brightness.py
├── knn_sugar.py
├── knn_student.py
└── install_commands.txt
```
