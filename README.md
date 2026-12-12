# Scam SMS Classifier

A machine learning classifier that flags spam and scam SMS messages. It compares three classical text models on the UCI SMS Spam Collection; the best one, a linear SVM on TF-IDF features, reaches a spam F1 score of 0.951 on a held-out test set.

## Results

Scores are for the spam class on the test set of 1,115 messages (149 spam, 966 genuine), which no model saw during training.

| Model | Precision | Recall | F1 | Cross-validated F1 | Spam missed | Genuine wrongly flagged |
| --- | --- | --- | --- | --- | --- | --- |
| Linear SVM | 0.986 | 0.919 | **0.951** | 0.942 | 12 | 2 |
| Logistic Regression | 1.000 | 0.812 | 0.896 | 0.860 | 28 | 0 |
| Naive Bayes | 1.000 | 0.718 | 0.836 | 0.791 | 42 | 0 |

Cross-validated F1 is the mean over 5 folds of the training data. The linear SVM was chosen on that score, so the test set played no part in picking the model.

- **Linear SVM is the best overall.** It catches 92% of spam while wrongly flagging only 2 of 966 genuine messages.
- **Logistic regression and Naive Bayes never flag a genuine message**, but they let through 19% and 28% of spam.
- **Accuracy is not the headline metric.** Only 13% of messages are spam, so a model that labels everything as genuine would already score 87% accuracy. Precision, recall and F1 on the spam class show the real picture.

## Demo

A Streamlit app lets you paste a message and see the verdict, the model's score, and the words that pushed the decision toward spam or genuine.

Live demo: _[scam-sms-classifier.streamlit.app](https://scam-sms-classifier.streamlit.app/)_

To run it locally:

```bash
streamlit run app.py
```

## Dataset

The [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) holds 5,574 English SMS messages, each labelled `ham` (genuine) or `spam`.

- **Class balance:** 86.6% genuine, 13.4% spam.
- **Length:** spam messages average 139 characters, genuine ones 71.
- **Common spam patterns:** prize and reward claims, premium-rate phone numbers, short codes, and urgency ("call now", "expires").

## How it works

1. **Split.** The data is split 80/20 into training and test sets, stratified so both keep the same share of spam.
2. **Features.** TF-IDF turns each message into a vector of word weights. A word scores higher when it is frequent in the message but rare across the dataset.
3. **Models.** Logistic regression, multinomial Naive Bayes and a linear SVM are each trained on the same features.
4. **Model selection.** Each model is scored with 5-fold cross-validation on the training data, and the best is picked on that score.
5. **Evaluation.** Each model is scored once on the test set with precision, recall, F1 and a confusion matrix.
6. **Explanation.** For a linear model, each word's contribution is its TF-IDF weight times the model's coefficient for that word. The demo shows the largest contributions.

The TF-IDF step and the classifier sit in one scikit-learn pipeline, so the vocabulary is learned from training data only and nothing leaks from the test set.

## Run it yourself

Requires Python 3.10 or later.

```bash
git clone https://github.com/AnaghaaRavi/scam-sms-classifier.git
cd scam-sms-classifier
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python explore.py   # dataset statistics and sample spam
python train.py     # trains the three models and prints the results
streamlit run app.py   # opens the demo in your browser
```

## Project structure

| File | Purpose |
| --- | --- |
| `explore.py` | Prints class balance, message lengths and sample spam |
| `train.py` | Splits the data, trains the three models, reports the metrics and saves the best model |
| `app.py` | The Streamlit demo |
| `data/SMSSpamCollection` | The dataset, one tab-separated message per line |
| `model.joblib` | The saved linear SVM pipeline, loaded by the demo |
| `requirements.txt` | Python dependencies |

## Limitations

- The messages are English only and were collected in the UK and Singapore before 2012, so the model has not seen current scam styles such as UPI, KYC or parcel-delivery fraud.
- Word-based features can be evaded by deliberate misspellings such as "fr33".

## Roadmap

- Kannada and mixed-language messages.
- Multilingual transformer models, compared against these baselines.
- Plain-language explanations of why a message was flagged.

## Acknowledgements

Dataset: Almeida, T. A., Gómez Hidalgo, J. M. and Yamakami, A. (2011), "Contributions to the Study of SMS Spam Filtering: New Collection and Results", via the UCI Machine Learning Repository.
