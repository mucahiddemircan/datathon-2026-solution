# Datathon 2026 Career Success Prediction

This repository contains the machine learning pipeline developed for the Datathon 2026 competition. The goal of the competition is to predict the career success score of students (ranging from 0 to 100) based on their profiles, which consist of academic records, technical skills, project experiences, interview performance, and textual feedback from mentors.

## Project Overview

The solution implements an end-to-end regression pipeline designed to handle mixed data types: structured tabular fields and natural language feedback. The performance is evaluated using Mean Squared Error (MSE).

## Implementation Details

### 1. Data Preprocessing and Imputation
* Categorical features (department, target role, hobby, social media platform) are cleaned and encoded.
* Academic credentials (university tier) are mapped to ordinal values.
* Missing values in numeric columns (exam scores, internship duration, linkedin score, etc.) are imputed using conditional median values to reduce model variance.
* Log-transformations are applied to skewed numeric features (project counts, stars, applications, etc.) to improve model convergence.

### 2. Feature Engineering
* **Academic & Interview Metrics:** Created composite academic scores, interview averages (technical and HR), and interactions such as technical interview score multiplied by communication score.
* **Experience & Quality Indicators:** Computed indicators for client-facing projects, open source contribution ratios, github repository activity, and interview success rates.
* **Target Role Alignment:** Mapped student skills to the requirements of their target roles to compute a role-skill gap and alignment index.
* **Text Statistics:** Extracted word counts, sentence counts, average word lengths, and counts of positive and negative keywords from mentor feedback texts.

### 3. Natural Language Processing (NLP)
* **Sentiment Analysis:** Extracted positive sentiment probabilities from mentor feedback using a Turkish BERT sentiment model (`savasy/bert-base-turkish-sentiment-cased`).
* **Text Embeddings & Fine-tuning:**
  * Extracted SBERT embeddings using `emrecan/bert-base-turkish-cased-mean-nli-stsb-tr` and trained a RidgeCV model to generate out-of-fold predictions.
  * Fine-tuned a Turkish ELECTRA model (`dbmdz/electra-base-turkish-cased-discriminator`) directly on the target score with mean pooling and an MSE regression head.

### 4. Modeling and Ensembling
* Trained three gradient boosting frameworks:
  * **LightGBM**
  * **XGBoost**
  * **CatBoost**
* Validated using a 5-fold cross-validation strategy.
* Blended the out-of-fold predictions from the gradient boosted trees and language models using an optimized weighted ensemble to minimize the final MSE.

## Repository Structure

* `electra-pipeline.py`: Main executable Python script containing the full pipeline, from data preparation to model training and submission generation.
* `electra-pipeline.ipynb`: Jupyter Notebook implementation of the ELECTRA pipeline.
* `bert-128k-pipeline-1.ipynb`, `bert-128k-pipeline-2.ipynb`, `bert-128k-pipeline-3.ipynb`: Notebook iterations exploring BERT-based text feature models.
* `competition_info/`: Documentation regarding the competition description, rules, and overview.
