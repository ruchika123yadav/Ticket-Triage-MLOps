"""Train and evaluate a reproducible text-routing baseline on BANKING77."""
from pathlib import Path
import csv
import json
import hashlib
from functools import lru_cache
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
ROOT=Path(__file__).resolve().parents[1]
def read(split):
    with (ROOT/"data"/f"{split}.csv").open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    return [r["text"] for r in rows],[r["category"] for r in rows]
def train():
    X,y=read("train")
    # Fit only on training split; test set never influences vocabulary.
    pipeline=Pipeline([("features",TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,min_df=2)),
                       ("classifier",LogisticRegression(max_iter=1000,C=6,class_weight="balanced",random_state=42))])
    pipeline.fit(X,y)
    return pipeline
@lru_cache
def get_model():return train()
def version():
    return "tfidf-logreg-"+hashlib.sha256((ROOT/"data/train.csv").read_bytes()).hexdigest()[:8]
def predict(text,threshold=.60):
    pipeline=get_model()
    probs=pipeline.predict_proba([text])[0]
    ids=np.argsort(probs)[::-1][:3]
    top=[{"intent":str(pipeline.classes_[i]),"score":round(float(probs[i]),4)} for i in ids]
    return {"route":top[0]["intent"] if probs[ids[0]]>=threshold else "human_review",
            "confidence":top[0]["score"],"candidates":top,"model_version":version(),"threshold":threshold}
def evaluate(threshold=.60):
    X,y=read("test");mdl=get_model();pred=mdl.predict(X);prob=mdl.predict_proba(X).max(axis=1)
    selected=prob>=threshold
    return {"model":version(),"train_rows":len(read("train")[0]),"test_rows":len(X),
            "accuracy":round(float(accuracy_score(y,pred)),4),
            "macro_f1":round(float(f1_score(y,pred,average="macro")),4),
            "coverage":round(float(selected.mean()),4),
            "accuracy_on_routed":round(float(accuracy_score(np.array(y)[selected],pred[selected])),4) if selected.any() else None,
            "labels":list(mdl.classes_),"confusion_matrix":confusion_matrix(y,pred,labels=mdl.classes_).tolist(),
            "per_class":classification_report(y,pred,output_dict=True,zero_division=0)}
if __name__=="__main__":
    print(json.dumps(evaluate(),indent=2))
