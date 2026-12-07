import json
import argparse
import numpy as np
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, average_precision_score, precision_score, recall_score
from common import download, save, load

SOURCE = 'https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json'
SAMPLE = 'Cancel my credit card payment'

def train():
    data = json.loads(download(SOURCE, 'clinc.json').read_text())
    tr_x, tr_y = zip(*data['train'])
    ix, iy = zip(*data['test'])
    ox, _ = zip(*data['oos_test'])
    vx, _ = zip(*(data['val'] + data['oos_val']))
    vtrue = np.array([0]*len(data['val'])+[1]*len(data['oos_val']))
    target = np.array([0]*len(ix)+[1]*len(ox))
    results = {}
    models = {
        'word_tfidf_complement_nb': make_pipeline(TfidfVectorizer(ngram_range=(1,2)), ComplementNB()),
        'word_char_logistic': make_pipeline(FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2))),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=3))]), LogisticRegression(C=10,max_iter=250))
    }
    for name, model in models.items():
        model.fit(tr_x, tr_y)
        val_s = 1-model.predict_proba(vx).max(axis=1)
        threshold = max(np.unique(np.quantile(val_s,np.linspace(0,1,101))),key=lambda t: f1_score(vtrue,val_s>=t,zero_division=0))
        prob = model.predict_proba(ix+ox)
        score = 1-prob.max(axis=1)
        guess = model.classes_[prob.argmax(axis=1)]
        results[name] = dict(accuracy=accuracy_score(iy,guess[:len(ix)]),macro_f1=f1_score(iy,guess[:len(ix)],average='macro'),oos_average_precision=average_precision_score(target,score),oos_precision=precision_score(target,score>=threshold,zero_division=0),oos_recall=recall_score(target,score>=threshold,zero_division=0),manual_review_fraction=float(np.mean(score>=threshold)),accepted_in_scope_accuracy=float(np.mean(guess[:len(ix)][score[:len(ix)]<threshold]==np.array(iy)[score[:len(ix)]<threshold])) if np.any(score[:len(ix)]<threshold) else None,threshold=float(threshold))
        if name=='word_char_logistic':
            save((model,threshold))
    return dict(train=len(tr_x),validation=len(vx),test_in_scope=len(ix),test_oos=len(ox),results=results)

def predict(text):
    model,threshold = load()
    prob = model.predict_proba([text])[0]
    return dict(route='manual_review' if 1-prob.max()>=threshold else str(model.classes_[prob.argmax()]),max_intent_score=float(prob.max()))
