import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv("data/SMSSpamCollection", sep="\t", header=None,
                 names=["label", "text"], quoting=3)

# Step 3: 80/20 split. stratify keeps 13% spam in both parts.
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=42
)

# Step 4: three models, each with the same TF-IDF front end.
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(),
}

for name, clf in models.items():
    pipe = make_pipeline(TfidfVectorizer(), clf)
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    # Step 5: precision, recall, F1 and the confusion matrix.
    print(f"\n=== {name} ===")
    print(classification_report(y_test, pred, digits=3))
    print(confusion_matrix(y_test, pred, labels=["ham", "spam"]))

    if name == "Logistic Regression":
        joblib.dump(pipe, "model.joblib")  # saved for tomorrow's demo