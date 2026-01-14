# Semantic Contradiction Detector

A Python pipeline for detecting semantic contradictions within review texts using sentence embeddings, natural language inference, and sentiment analysis.

## Overview

This pipeline analyzes text reviews to identify contradictory statements by:
- Preprocessing text into sentences
- Extracting claims using sentence embeddings
- Analyzing polarity and directional divergence
- Checking for contradictions using NLI models
- Evaluating performance on a dataset

**Note**: For detailed exploration and experimentation, refer to the `contradiction_detection.ipynb` notebook file.

## Prerequisites

- Python 3.7 or higher
- pip (Python package manager)

## Installation

### Step 1: Create a Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

### Step 2: Install Dependencies

Install the required Python packages:

```bash
pip install numpy sentence-transformers scikit-learn transformers torch vaderSentiment
```

### Step 3: Verify Installation

Ensure the dataset file (`dataset.txt`) is present in the same directory as `pipeline.py`.

## Running the Pipeline

### Basic Usage

Run the pipeline from the command line:

```bash
python pipeline.py
```

### What the Script Does

1. **Initializes the Detector**: Loads the sentence transformer model (`all-mpnet-base-v2`) and NLI model (`microsoft/deberta-large-mnli`)

2. **Loads Dataset**: Reads the test data from `dataset.txt`

3. **Tests Analysis Function**: 
   - Analyzes a single record from the dataset
   - Displays the analysis results including:
     - Whether a contradiction was detected
     - Confidence score
     - Contradicting pairs (if any)
     - Explanation

4. **Runs Evaluation**:
   - Evaluates the detector on the entire dataset
   - Computes and displays performance metrics:
     - Accuracy
     - Precision
     - Recall
     - F1 Score

### Expected Output

The script will produce output similar to:

```
============================================================
Testing analyze function:
============================================================

Analyzing text from record ID: 4
Original text: Customer service was unhelpful and rude. They resolved my issue within minutes and even gave me a discount. Worst support experience I've ever had.

Analysis Result:
  Has Contradiction: True
  Confidence: 0.9995
  Explanation: Detected 2 contradiction(s) across 3 sentences.
  Contradicting Pairs:
    Pair 1:
      Claim 1: They resolved my issue within minutes and even gave me a discount.
      Claim 2: Worst support experience I've ever had.
    Pair 2:
      Claim 1: Customer service was unhelpful and rude.
      Claim 2: They resolved my issue within minutes and even gave me a discount.
```

### Validation on dataset.txt

```
============================================================
Testing evaluate function:
============================================================

Evaluation Metrics:
  Accuracy: 1.0
  Precision: 1.0
  Recall: 1.0
  F1 Score: 1.0
```

### Tests on other examples

```
============================================================
Testing analyze function:
============================================================

Analyzing text from record ID: 101
Original text: The battery life is stellar, easily lasting 12 hours on a single charge. However, I was disappointed that it died after only 3 hours of light use. Aside from that, it's a great device.

Analysis Result:
  Has Contradiction: True
  Confidence: 0.9509
  Explanation: Detected 1 contradiction(s) across 3 sentences.
  Contradicting Pairs:
    Pair 1:
      Claim 1: The battery life is stellar, easily lasting 12 hours on a single charge.
      Claim 2: However, I was disappointed that it died after only 3 hours of light use.

============================================================
Testing analyze function:
============================================================

Analyzing text from record ID: 102
Original text: This vacuum cleaner is incredibly quiet, you can barely hear it. My only complaint is that it makes a deafening high-pitched noise that hurts my ears. It cleans carpets well.

Analysis Result:
  Has Contradiction: True
  Confidence: 0.9992
  Explanation: Detected 1 contradiction(s) across 3 sentences.
  Contradicting Pairs:
    Pair 1:
      Claim 1: This vacuum cleaner is incredibly quiet, you can barely hear it.
      Claim 2: My only complaint is that it makes a deafening high-pitched noise that hurts my ears.
```