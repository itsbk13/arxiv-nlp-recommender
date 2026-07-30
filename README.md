# ArXiv NLP Recommender & Auto-Tagger

This is an offline Natural Language Processing application that automatically tags and recommends research papers using Machine Learning.

It performs three simultaneous NLP tasks:
1. **Keyword Extraction:** Extracts key terms using TF-IDF.
2. **Classification:** Predicts the research category using Multinomial Naive Bayes.
3. **Recommendation:** Finds the top 3 similar research papers using Cosine Similarity and FAISS.

## Features
- Fast, fully offline inference
- Built with Streamlit for a rich, interactive UI
- Trained on 1.7 Million ArXiv papers
- **Automatic Model Downloading:** Downloads the required pre-trained models from Hugging Face automatically upon the first run.

## Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/itsbk13/arxiv-nlp-recommender.git
   cd arxiv-nlp-recommender
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: ensure you have `huggingface_hub`, `streamlit`, `faiss-cpu`, `scikit-learn`, `nltk`, `pandas` installed)*

3. **Run the application:**
   ```bash
   streamlit run app.py
   ```
   *The app will automatically download the required ML models from Hugging Face to your `models/` folder during the first run.*

## Training from Scratch (Optional)

If you wish to train the models from scratch instead of using the pre-trained weights:
1. Download the `arxiv_data.json` dataset from [Kaggle's ArXiv dataset](https://www.kaggle.com/datasets/Cornell-University/arxiv).
2. Place `arxiv_data.json` in the root folder.
3. Delete the `models/` directory if it exists.
4. Run the app or `pipeline.py`. It will detect the missing models and train on the local JSON file.
