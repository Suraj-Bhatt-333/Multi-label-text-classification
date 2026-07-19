# Multi-Label Text Classification - Toxic Comment Detection

### CODTECH Internship - Machine Learning Project

**Company** : CODTECH IT SOLUTIONS

**Name** : Suraj Bhatt

**Intern ID** : CITS6462

**Domain** : Machine Learning

**Duration** : 4 Weeks

**Mentor** : Neela Santhosh Kumar

A machine learning project for detecting toxic comments using multi-label text classification. The model can identify six types of toxicity in text: **toxic**, **severe_toxic**, **obscene**, **threat**, **insult**, and **identity_hate**.

## Project Overview

This project uses a **OneVsRestClassifier** with **LinearSVC** (Support Vector Machine) to classify text into multiple toxic categories simultaneously. Text features are extracted using **TF-IDF** (Term Frequency-Inverse Document Frequency) vectorization with unigrams and bigrams.

The dataset used is the [Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) from Kaggle.

## Project Structure

```
multi-label-text-classification/
├── app.py                      # CLI application for predictions
├── dataCleaningAnd-EDA.ipynb   # Jupyter notebook with EDA & model training
├── svm-model.pkl               # Trained SVM model
├── comment_pipeline.pkl        # TF-IDF text processing pipeline
├── numerical_columns.pkl       # Label names list
├── data/
│   └── train.csv               # Training dataset
├── .gitignore                  # Git ignore rules
└── README.md                   # Project documentation
```

## Model Details

### Text Preprocessing
- **Vectorizer**: TF-IDF (Term Frequency-Inverse Document Frequency)
- **Lowercase**: Enabled
- **N-gram Range**: (1, 2) — unigrams and bigrams
- **Min Document Frequency (min_df)**: 3
- **Max Document Frequency (max_df)**: 0.8

### Classifier
- **Algorithm**: LinearSVC (Linear Support Vector Classification)
- **Strategy**: OneVsRestClassifier — trains a separate binary classifier for each label
- **Labels**: `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Suraj-Bhatt-333/Multi-label-text-classification.git
   cd multi-label-text-classification
   ```

2. **Create and activate a virtual environment** (recommended)
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn joblib
   ```

## Usage

### Run the CLI Application

```bash
python app.py
```

The application will prompt you to enter a sentence. It will then predict and display the toxic labels associated with the input text.

**Example:**
```
Enter q to quit...
Enter a sentence: You are an idiot!
['toxic', 'insult']
Enter a sentence: Have a nice day!
[]
Enter a sentence: q
```

An empty list `[]` means the comment is predicted to be non-toxic.

### Using the Model Programmatically

```python
import joblib

# Load the model and pipeline
comment_pipeline = joblib.load("comment_pipeline.pkl")
svm = joblib.load("svm-model.pkl")
label_names = joblib.load("numerical_columns.pkl")

def predict_label(text: str):
    x_new = comment_pipeline.transform([text])
    pred_binary = svm.predict(x_new)[0]
    predicted_labels = [label_names[i] for i, val in enumerate(pred_binary) if val == 1]
    return predicted_labels

# Example usage
print(predict_label("You are an idiot!"))   # Output: ['toxic', 'insult']
print(predict_label("Have a nice day!"))    # Output: []
```

## Training the Model

To retrain the model from scratch, open and run the `dataCleaningAnd-EDA.ipynb` notebook. It covers:

1. **Data Loading** — Loads `data/train.csv`
2. **Exploratory Data Analysis (EDA)** — Checks for null values, duplicates, class distributions, and correlation heatmap
3. **Feature Engineering** — TF-IDF vectorization of comment text
4. **Model Training** — OneVsRestClassifier with LinearSVC
5. **Model Evaluation** — Predictions on test set
6. **Model Export** — Saves the trained model, pipeline, and label names as `.pkl` files

## Dataset

The dataset (`data/train.csv`) contains Wikipedia comments labeled for toxic behavior. Each comment can have multiple labels:

| Column         | Description                                      |
|----------------|--------------------------------------------------|
| `id`           | Unique comment ID                                |
| `comment_text` | The text content of the comment                  |
| `toxic`        | Binary: 1 if toxic, 0 otherwise                  |
| `severe_toxic` | Binary: 1 if severely toxic, 0 otherwise         |
| `obscene`      | Binary: 1 if obscene, 0 otherwise                |
| `threat`       | Binary: 1 if contains a threat, 0 otherwise      |
| `insult`       | Binary: 1 if insulting, 0 otherwise              |
| `identity_hate`| Binary: 1 if targets identity-based hate, 0 otherwise |

## Dependencies

- Python 3.12+
- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn
- joblib

## License

This project is for educational purposes.

## Author

**Suraj Bhatt**  
[GitHub](https://github.com/Suraj-Bhatt-333)