from pathlib import Path
import pickle, json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler
from title_features import extract_title_features
ROOT = Path(__file__).resolve().parent
EXAMPLES = ['iphone 7 32gb gold,4,3,Apple iPhone 7 32GB','olympus e m10 mark iii geh use silber','kenwood k20mss15 solo','bosch wap28390gb 8kg 1400 spin','bosch serie 4 kgv39vl31g','smeg sbs8004po']
EXPECTED = ['Mobile Phones','Digital Cameras','Microwaves','Washing Machines','Fridge Freezers','Fridge Freezers']
def load_data():
    raw = pd.read_csv(ROOT/'products.csv'); raw.columns = raw.columns.str.strip()
    d = raw.dropna(subset=['Product Title','Category Label']).copy()
    d['Product Title'] = d['Product Title'].str.strip().str.replace(r'\s+',' ',regex=True)
    d['Category Label'] = d['Category Label'].str.strip().replace({'fridge':'Fridges','CPU':'CPUs','Mobile Phone':'Mobile Phones'})
    d = d[(d['Product Title']!='') & (d['Category Label']!='')].copy()
    d['key'] = d['Product Title'].str.lower()
    conflicts = d.groupby('key')['Category Label'].nunique(); d = d[~d.key.isin(conflicts[conflicts>1].index)]
    d = d.drop_duplicates('key').reset_index(drop=True)
    return raw,d
def candidates():
    numeric = lambda: Pipeline([("extract",FunctionTransformer(extract_title_features)),("scale",MaxAbsScaler())])
    word = lambda: TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,min_df=2)
    char = lambda: TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,sublinear_tf=True,max_features=100000)
    return {'NB words': Pipeline([('features',word()),('model',MultinomialNB(alpha=.2))]), 'SVM words':Pipeline([('features',word()),('model',LinearSVC(random_state=42))]), 'SVM characters':Pipeline([('features',char()),('model',LinearSVC(random_state=42))]), 'SVM combined':Pipeline([('features',FeatureUnion([('word',word()),('char',char())])),('model',LinearSVC(random_state=42))]), 'SVM numeric':Pipeline([('features',numeric()),('model',LinearSVC(random_state=42))]), 'SVM characters + numeric':Pipeline([('features',FeatureUnion([('char',char()),('numeric',numeric())],transformer_weights={'numeric':0.2})),('model',LinearSVC(random_state=42))])}
def run():
    raw,d=load_data(); X=d['Product Title']; y=d['Category Label']
    Xdev,Xtest,ydev,ytest=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    Xtrain,Xval,ytrain,yval=train_test_split(Xdev,ydev,test_size=.25,stratify=ydev,random_state=42)
    results=[]; models=candidates()
    for name,m in models.items():
        m.fit(Xtrain,ytrain); pred=m.predict(Xval); results.append({'model':name,'accuracy':accuracy_score(yval,pred),'macro_f1':f1_score(yval,pred,average='macro')}); print(results[-1],flush=True)
    best=max(results,key=lambda r:r['macro_f1'])['model']; model=models[best]; model.fit(Xdev,ydev); pred=model.predict(Xtest)
    report=classification_report(ytest,pred,output_dict=True,zero_division=0)
    metrics={'raw_rows':len(raw),'clean_rows':len(d),'train':len(Xtrain),'validation':len(Xval),'test':len(Xtest),'best':best,'validation_results':results,'test_accuracy':accuracy_score(ytest,pred),'test_macro_f1':f1_score(ytest,pred,average='macro'),'examples': [dict(title=t,expected=e,predicted=str(p),in_dataset=bool(d.key.eq(t.lower()).any())) for t,e,p in zip(EXAMPLES,EXPECTED,model.predict(EXAMPLES))]}
    fig,ax=plt.subplots(figsize=(10,5)); pd.DataFrame(results).set_index('model')[['accuracy','macro_f1']].plot.barh(ax=ax); ax.set_xlim(0,1); fig.tight_layout(); fig.savefig(ROOT/'model_comparison.png',dpi=130); plt.close(fig)
    (ROOT/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf8'); pd.DataFrame(report).T.to_csv(ROOT/'classification_report.csv')
    fig,ax=plt.subplots(figsize=(12,10)); ConfusionMatrixDisplay.from_predictions(ytest,pred,xticks_rotation=45,ax=ax,cmap='Blues'); fig.tight_layout(); fig.savefig(ROOT/'confusion_matrix.png',dpi=130); plt.close(fig)
    with open(ROOT/'product_model.pkl','wb') as f: pickle.dump(model,f)
    print(json.dumps(metrics,indent=2)); return metrics
if __name__=='__main__': run()
