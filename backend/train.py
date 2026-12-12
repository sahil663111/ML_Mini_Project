"""Reproducible training: python -m backend.train. No test-set model selection."""
import hashlib
import json
import platform
import time
from pathlib import Path
from datetime import datetime, timezone
import warnings
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, StratifiedGroupKFold, cross_val_score
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans, DBSCAN, SpectralClustering, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif, SequentialFeatureSelector, SelectFromModel
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, mean_absolute_error, mean_squared_error, r2_score,
    silhouette_score, homogeneity_score, completeness_score)
from backend.learning import concept_lab, apriori, q_learning

ROOT = Path(__file__).resolve().parents[1]
NUMERIC = ['DISTANCE', 'FREQUENCY', 'DESIBEL', 'AIRFLOW']
CATEGORY = ['FUEL', 'SIZE']
FEATURES = NUMERIC + CATEGORY
REG = ['DISTANCE', 'FREQUENCY', 'DESIBEL']
SEED = 42


def read_data():
    frame = pd.read_excel(ROOT / 'data/acoustic.xlsx')
    frame.columns = frame.columns.str.upper().str.strip()
    assert not frame.isna().any().any(), 'Dataset contains missing values'
    assert not frame.duplicated().any(), 'Dataset contains duplicated trials'
    frame['SIZE'] = frame.SIZE.astype(str)
    frame['FUEL'] = frame.FUEL.str.lower()
    assert set(frame.STATUS.unique()) == {0, 1}
    assert frame.groupby(['DISTANCE', 'FREQUENCY'])[['DESIBEL', 'AIRFLOW']].nunique().le(1).all().all()
    frame['setting_id'] = frame.groupby(['DISTANCE', 'FREQUENCY']).ngroup()
    return frame


def split_data(frame):
    ids = np.sort(frame.setting_id.unique())
    train, held = train_test_split(ids, test_size=.4, random_state=SEED)
    valid, test = train_test_split(held, test_size=.5, random_state=SEED)
    return [frame[frame.setting_id.isin(part)].copy() for part in (train, valid, test)]


def prep(scale=True, nonnegative=False):
    scaler = MinMaxScaler(clip=True) if nonnegative else StandardScaler() if scale else 'passthrough'
    return ColumnTransformer([('numeric', scaler, NUMERIC),
        ('categories', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORY)])


def classifiers():
    specs = [
        ('Majority baseline', DummyClassifier(strategy='most_frequent'), False, False),
        ('Logistic regression', LogisticRegression(max_iter=1500), True, False),
        ('Logistic + PCA', make_pipeline(PCA(n_components=.95), LogisticRegression(max_iter=1500)), True, False),
        ('KNN unscaled', KNeighborsClassifier(n_neighbors=7), False, False),
        ('KNN scaled', KNeighborsClassifier(n_neighbors=7), True, False),
        ('Gaussian Naive Bayes', GaussianNB(), True, False),
        ('Multinomial Naive Bayes', MultinomialNB(), True, True),
        *[(f'SVM {k}', SVC(kernel=k, C=5, probability=False, random_state=SEED), True, False)
          for k in ['linear', 'poly', 'rbf', 'sigmoid']],
        ('Decision tree', DecisionTreeClassifier(max_depth=10, min_samples_leaf=4, random_state=SEED), False, False),
        ('Bagging', BaggingClassifier(n_estimators=35, random_state=SEED, n_jobs=1), False, False),
        ('Random forest', RandomForestClassifier(n_estimators=120, min_samples_leaf=2, random_state=SEED, n_jobs=1), False, False),
        ('AdaBoost', AdaBoostClassifier(n_estimators=70, random_state=SEED), False, False),
        ('Gradient boosting', GradientBoostingClassifier(n_estimators=100, random_state=SEED), False, False),
        ('Neural network', MLPClassifier(hidden_layer_sizes=(48,24), max_iter=350, random_state=SEED), True, False),
    ]
    return {name: make_pipeline(prep(scale, nonnegative), model) for name, model, scale, nonnegative in specs}


def continuous_score(model, x):
    return model.predict_proba(x)[:, 1] if hasattr(model, 'predict_proba') else model.decision_function(x)


def class_metrics(model, data):
    x, y = data[FEATURES], data.STATUS
    pred, scores = model.predict(x), continuous_score(model, x)
    fpr, tpr, _ = roc_curve(y, scores)
    indices = np.linspace(0, len(fpr)-1, min(100, len(fpr))).astype(int)
    return dict(accuracy=accuracy_score(y,pred), precision=precision_score(y,pred,zero_division=0),
        recall=recall_score(y,pred,zero_division=0), f1=f1_score(y,pred,zero_division=0),
        auc=roc_auc_score(y,scores), confusion=confusion_matrix(y,pred,labels=[0,1]).tolist(),
        roc=[[float(fpr[i]),float(tpr[i])] for i in indices])


def clean(value):
    if isinstance(value, dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def train():
    started = time.perf_counter()
    frame = read_data()
    tr, va, te = split_data(frame)
    dev = pd.concat([tr,va])
    ROOT.joinpath('artifacts').mkdir(exist_ok=True)
    candidates, rows, models = classifiers(), [], {}
    # Validation-only tuning for selected families. Every candidate is recorded.
    candidates.update({f'KNN tuned k={k}':make_pipeline(prep(), KNeighborsClassifier(n_neighbors=k)) for k in [3,11,17]})
    candidates.update({f'Tree tuned depth={d}':make_pipeline(prep(False),DecisionTreeClassifier(max_depth=d,min_samples_leaf=4,random_state=SEED)) for d in [4,7,14]})
    best_name, best_f1 = None, -1
    for name, model in candidates.items():
        tick = time.perf_counter()
        model.fit(tr[FEATURES],tr.STATUS)
        validation_f1 = f1_score(va.STATUS, model.predict(va[FEATURES]))
        train_f1 = f1_score(tr.STATUS, model.predict(tr[FEATURES]))
        if validation_f1 > best_f1:
            best_name, best_f1 = name, validation_f1
        final = clone(model).fit(dev[FEATURES],dev.STATUS)
        models[name] = final
        rows.append(dict(name=name, validation_f1=validation_f1, train_f1=train_f1,
                         seconds=time.perf_counter()-tick, **class_metrics(final,te)))
        print(f'{name}: validation F1={validation_f1:.4f}', flush=True)
    # Winner fixed before cross-validation/test interpretation.
    folds = StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED)
    cv = cross_val_score(clone(candidates[best_name]),dev[FEATURES],dev.STATUS,
                         groups=dev.setting_id,cv=folds,scoring='f1',n_jobs=1)
    champion = models[best_name]
    # Importance must use a model that has not fitted validation observations.
    explainer = clone(candidates[best_name]).fit(tr[FEATURES],tr.STATUS)
    importance = permutation_importance(explainer,va[FEATURES],va.STATUS,scoring='f1',n_repeats=4,random_state=SEED)
    reg_models = {'Mean baseline':DummyRegressor(), 'Linear regression':LinearRegression(),
        **{f'Polynomial degree {d}':make_pipeline(StandardScaler(),PolynomialFeatures(d,include_bias=False),LinearRegression()) for d in [2,3,4]},
        'KNN regression':make_pipeline(StandardScaler(),KNeighborsRegressor(5)),
        'Decision tree regression':DecisionTreeRegressor(max_depth=12,random_state=SEED),
        **{f'SVR {k}':make_pipeline(StandardScaler(),SVR(kernel=k,C=10)) for k in ['linear','poly','rbf']}}
    rt,rv,re = [part.drop_duplicates('setting_id') for part in [tr,va,te]]
    reg_rows, fitted_reg = [], {}
    for name, model in reg_models.items():
        model.fit(rt[REG],rt.AIRFLOW)
        valid_rmse = np.sqrt(mean_squared_error(rv.AIRFLOW,model.predict(rv[REG])))
        model = clone(model).fit(pd.concat([rt,rv])[REG],pd.concat([rt,rv]).AIRFLOW)
        pred = model.predict(re[REG])
        reg_rows.append(dict(name=name,validation_rmse=valid_rmse,mae=mean_absolute_error(re.AIRFLOW,pred),
            rmse=np.sqrt(mean_squared_error(re.AIRFLOW,pred)),r2=r2_score(re.AIRFLOW,pred),
            residuals=[[float(a),float(b-a)] for a,b in zip(re.AIRFLOW,pred)]))
        fitted_reg[name] = model
    settings = frame.drop_duplicates('setting_id').sort_values('setting_id')
    z = StandardScaler().fit_transform(settings[NUMERIC])
    pca = PCA(2).fit(z)
    points = pca.transform(z)
    cluster_rows, cluster_labels, elbows = [], {}, []
    for k in range(1,9):
        km = KMeans(k,n_init=10,random_state=SEED).fit(z)
        elbows.append(dict(k=k,inertia=km.inertia_,silhouette=silhouette_score(z,km.labels_) if k>1 else None))
    k = max(elbows[1:], key=lambda r:r['silhouette'])['k']
    cluster_specs = {'K-means':KMeans(k,n_init=10,random_state=SEED),'DBSCAN':DBSCAN(eps=.55,min_samples=8),
        'Spectral':SpectralClustering(k,affinity='nearest_neighbors',random_state=SEED),
        'Agglomerative Ward':AgglomerativeClustering(k),
        'Hierarchical complete':AgglomerativeClustering(k,linkage='complete')}
    # Ground truth is a descriptive majority outcome per setting, never used to fit clusters.
    truth = (frame.groupby('setting_id').STATUS.mean().reindex(settings.setting_id).to_numpy() >= .5).astype(int)
    for name, cluster in cluster_specs.items():
        labels = cluster.fit_predict(z)
        cluster_labels[name] = labels.tolist()
        mask = labels != -1
        count = len(set(labels[mask]))
        profiles = settings.assign(cluster=labels).groupby('cluster')[NUMERIC].mean().reset_index().to_dict('records')
        cluster_rows.append(dict(name=name,clusters=count,noise=int((~mask).sum()),
            silhouette=silhouette_score(z[mask],labels[mask]) if count>1 and count<mask.sum() else None,
            homogeneity=homogeneity_score(truth,labels),completeness=completeness_score(truth,labels),profiles=profiles))
    # Feature selection wrappers use grouped folds on training data only.
    x = tr[NUMERIC]
    numeric_model = make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
    group_cv = list(StratifiedGroupKFold(3,shuffle=True,random_state=SEED).split(x,tr.STATUS,tr.setting_id))
    selections = {}
    for direction in ['forward','backward']:
        selector = SequentialFeatureSelector(numeric_model,n_features_to_select=2,direction=direction,cv=group_cv,scoring='f1').fit(x,tr.STATUS)
        selections[direction] = list(x.columns[selector.get_support()])
    embedded = SelectFromModel(RandomForestClassifier(n_estimators=80,random_state=SEED)).fit(x,tr.STATUS)
    selections['embedded'] = list(x.columns[embedded.get_support()])
    selections['mutual_information'] = dict(zip(NUMERIC,mutual_info_classif(x,tr.STATUS,random_state=SEED)))
    split_manifest = {name:sorted(part.setting_id.unique().tolist()) for name,part in zip(['train','validation','test'],[tr,va,te])}
    report = dict(project='SONIC',generated_at=datetime.now(timezone.utc).isoformat(),
        dataset=dict(rows=len(frame),settings=len(settings),positive_rate=frame.STATUS.mean(),
            fuels=sorted(frame.FUEL.unique()),sizes=sorted(frame.SIZE.unique()),
            size_by_fuel={fuel:sorted(group.SIZE.unique()) for fuel,group in frame.groupby('FUEL')},
            ranges={c:dict(min=float(frame[c].min()),max=float(frame[c].max())) for c in NUMERIC},
            sample=dev.head(15).to_dict('records'),fuel_counts=frame.groupby('FUEL').STATUS.agg(['count','mean']).reset_index().to_dict('records'),
            correlation=settings[NUMERIC].corr().to_dict(),missing=int(frame.isna().sum().sum()),duplicates=int(frame.duplicated().sum())),
        protocol=dict(seed=SEED,splits={name:dict(rows=len(part),settings=part.setting_id.nunique()) for name,part in zip(['train','validation','test'],[tr,va,te])},
            group_key=['DISTANCE','FREQUENCY'],cv=cv.tolist(),winner=best_name,
            dataset_sha256=hashlib.sha256((ROOT/'data/acoustic.xlsx').read_bytes()).hexdigest()),
        classification=sorted(rows,key=lambda r:r['validation_f1'],reverse=True),
        regression=sorted(reg_rows,key=lambda r:r['validation_rmse']),
        clustering=dict(results=cluster_rows,points=points.tolist(),labels=cluster_labels,elbow=elbows,pca_variance=pca.explained_variance_ratio_.tolist()),
        importance=[dict(feature=f,mean=m,std=s) for f,m,s in zip(FEATURES,importance.importances_mean,importance.importances_std)],
        selection=selections,concept=concept_lab(tr),rules=apriori(tr),rl=q_learning(tr),
        environment=dict(python=platform.python_version(),sklearn=sklearn.__version__,pandas=pd.__version__,numpy=np.__version__),
        training_seconds=time.perf_counter()-started)
    (ROOT/'artifacts/report.json').write_text(json.dumps(clean(report),indent=2,allow_nan=False),encoding='utf-8')
    (ROOT/'artifacts/splits.json').write_text(json.dumps(split_manifest,indent=2),encoding='utf-8')
    joblib.dump(dict(classifiers=models,regressors=fitted_reg,champion=best_name),ROOT/'artifacts/models.joblib',compress=3)
    print(f'Finished in {time.perf_counter()-started:.1f}s. Champion selected by validation: {best_name}',flush=True)


if __name__ == '__main__':
    train()
