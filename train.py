"""Optional ML style model. Needs news.csv with columns: text,label (label is fake or real)."""
import re
import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

df = pd.read_csv("news.csv").dropna(subset=["text", "label"])
df["label"] = df["label"].str.lower().str.strip()
# Remove the agency tag that gives away real articles in some datasets
df["text"] = df["text"].map(lambda t: re.sub(r"^.{0,80}\(Reuters\)\s*-\s*", "", str(t)))
df = df.drop_duplicates(subset="text")

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])
model = make_pipeline(
    TfidfVectorizer(stop_words="english", max_features=20000, ngram_range=(1, 2)),
    LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)
print(classification_report(y_test, model.predict(X_test)))
joblib.dump(model, "model.pkl")
print(f"Saved model.pkl. Put scikit-learn=={sklearn.__version__} in requirements.txt")
