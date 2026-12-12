import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, f1_score, make_scorer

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

# 5-fold cross-validation on the training data only. This is how the best
# model is chosen, so the test set is never used to make a decision.
spam_f1 = make_scorer(f1_score, pos_label="spam")
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, clf in models.items():
    pipe = make_pipeline(TfidfVectorizer(), clf)

    cv_scores = cross_val_score(pipe, X_train, y_train, cv=folds, scoring=spam_f1)

    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    # Step 5: precision, recall, F1 and the confusion matrix.
    print(f"\n=== {name} ===")
    print(f"Cross-validated spam F1: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")
    print(classification_report(y_test, pred, digits=3))
    print(confusion_matrix(y_test, pred, labels=["ham", "spam"]))

    if name == "Linear SVM":
        joblib.dump(pipe, "model.joblib")  # best model, used by the demo app
