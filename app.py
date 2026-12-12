import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Scam SMS Classifier", page_icon="🛡️")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


model = load_model()
vectorizer = model.named_steps["tfidfvectorizer"]
classifier = model.named_steps["linearsvc"]

EXAMPLES = {
    "Prize scam": "WINNER!! You have been selected to receive a £900 prize reward! "
                  "To claim call 09061701461. Claim code KL341. Valid 12 hours only.",
    "Free ringtone": "FREE entry into our weekly comp. Txt WIN to 80086 now to "
                     "claim your free ringtone! T&Cs apply.",
    "Genuine message": "Hey, are we still meeting for lunch tomorrow? "
                       "I'll be free after 1.",
}


def explain(text):
    """Return each known word in the message with its push toward spam."""
    weights = vectorizer.transform([text])
    words = vectorizer.get_feature_names_out()
    rows = [
        {"word": words[i], "push": weights[0, i] * classifier.coef_[0][i]}
        for i in weights.nonzero()[1]
    ]
    return pd.DataFrame(rows, columns=["word", "push"])


st.title("🛡️ Scam SMS Classifier")
st.write(
    "Paste a text message to check whether it looks like spam or a scam. "
    "The model is a linear SVM on TF-IDF word features, trained on 5,574 "
    "labelled SMS messages."
)

if "message" not in st.session_state:
    st.session_state.message = ""

st.caption("Try an example:")
for column, (label, example) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
    if column.button(label, use_container_width=True):
        st.session_state.message = example

text = st.text_area("Message", key="message", height=120)

if st.button("Check message", type="primary"):
    if not text.strip():
        st.warning("Enter a message first.")
    else:
        score = float(model.decision_function([text])[0])
        if score > 0:
            st.error("Verdict: likely SPAM / SCAM")
        else:
            st.success("Verdict: looks GENUINE")

        st.metric("Model score", f"{score:+.2f}")
        st.caption(
            "Above 0 means spam, below 0 means genuine. "
            "The further from 0, the more confident the model is."
        )

        words = explain(text)
        if words.empty:
            st.info("None of the words in this message were seen during training.")
        else:
            st.subheader("Why the model decided this")
            spam_words = words[words["push"] > 0].nlargest(8, "push")
            ham_words = words[words["push"] < 0].nsmallest(8, "push")

            left, right = st.columns(2)
            with left:
                st.write("**Words pointing to spam**")
                if spam_words.empty:
                    st.write("None")
                else:
                    st.bar_chart(spam_words.set_index("word")["push"],
                                 horizontal=True, color="#d9534f")
            with right:
                st.write("**Words pointing to genuine**")
                if ham_words.empty:
                    st.write("None")
                else:
                    st.bar_chart(ham_words.set_index("word")["push"].abs(),
                                 horizontal=True, color="#5cb85c")

st.divider()
st.caption(
    "Spam F1 of 0.951 on a held-out test set. The training messages are in "
    "English and date from before 2012, so newer scam styles can be missed. "
    "This is a learning project, not a security tool."
)
