"""Local research API and frontend host. Run with python -m uvicorn backend.app:app."""
import csv
import io
import json
import os
import sqlite3
import tempfile
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict
from backend.train import ROOT, FEATURES, REG, NUMERIC, read_data, split_data

state = {}


def history_db_path():
    artifacts = ROOT / 'artifacts'
    if not os.environ.get('VERCEL') and artifacts.exists() and os.access(artifacts, os.W_OK):
        return artifacts / 'history.sqlite'
    return Path(tempfile.gettempdir()) / 'sonic-history.sqlite'


def connect():
    connection = sqlite3.connect(history_db_path())
    connection.row_factory = sqlite3.Row
    return connection


def ensure_history_table(db):
    db.execute('CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY, created TEXT, inputs TEXT, output TEXT)')


@asynccontextmanager
async def lifespan(app):
    if (ROOT/'artifacts/report.json').exists() and (ROOT/'artifacts/models.joblib').exists():
        state['report'] = json.loads((ROOT/'artifacts/report.json').read_text(encoding='utf-8'))
        state['models'] = joblib.load(ROOT/'artifacts/models.joblib')
        frame = read_data()
        train, validation, _ = split_data(frame)
        state['development'] = pd.concat([train,validation])
        with connect() as db:
            ensure_history_table(db)
    yield


app = FastAPI(title='SONIC Acoustic Intelligence API',version='1.0.0',lifespan=lifespan)


def ready():
    if 'models' not in state:
        raise HTTPException(503,'Train models first: python -m backend.train')


class Trial(BaseModel):
    model_config = ConfigDict(extra='forbid',allow_inf_nan=False)
    distance: float = Field(ge=0,le=500)
    frequency: float = Field(gt=0,le=500)
    desibel: float = Field(ge=0,le=180)
    airflow: float = Field(ge=0,le=100)
    fuel: str
    size: str
    threshold: float = Field(default=.5,ge=.05,le=.95)


class RegressionTrial(BaseModel):
    model_config = ConfigDict(extra='forbid',allow_inf_nan=False)
    distance: float = Field(ge=0,le=500)
    frequency: float = Field(gt=0,le=500)
    desibel: float = Field(ge=0,le=180)


def trial_frame(trial):
    report = state['report']['dataset']
    if trial.fuel not in report['fuels'] or trial.size not in report['size_by_fuel'].get(trial.fuel,[]):
        raise HTTPException(422,'Choose a fuel/size combination represented in the dataset.')
    return pd.DataFrame([{key: getattr(trial,key.lower()) for key in FEATURES}])


def predict_all(x, threshold=.5):
    results = []
    for name,model in state['models']['classifiers'].items():
        if hasattr(model,'predict_proba'):
            probability = float(model.predict_proba(x)[0,1])
            results.append(dict(name=name,probability=probability,prediction=int(probability>=threshold),score_type='probability'))
        else:
            margin = float(model.decision_function(x)[0])
            results.append(dict(name=name,probability=None,margin=margin,prediction=int(model.predict(x)[0]),score_type='margin'))
    return results


@app.get('/api/health')
def health():
    return {'status':'ready' if 'models' in state else 'not_trained'}


@app.get('/api/report')
def report():
    ready()
    return state['report']


@app.post('/api/predict')
def predict(trial: Trial):
    ready()
    x = trial_frame(trial)
    votes = predict_all(x,trial.threshold)
    champion = next(v for v in votes if v['name']==state['models']['champion'])
    ranges = state['report']['dataset']['ranges']
    out_of_range = [c for c in NUMERIC if not ranges[c]['min']<=float(x.iloc[0][c])<=ranges[c]['max']]
    # Numerical distance from the nearest development trial is an evidence cue,
    # not an uncertainty interval or guarantee of joint support.
    dev = state['development']
    compatible = dev[(dev.FUEL==trial.fuel)&(dev.SIZE==trial.size)]
    spread = dev[NUMERIC].std().replace(0,1)
    distances = (((compatible[NUMERIC]-x.iloc[0][NUMERIC].astype(float))/spread)**2).sum(axis=1)
    idx = distances.idxmin()
    nearest = compatible.loc[idx]
    reg_name = state['report']['regression'][0]['name']
    airflow = float(state['models']['regressors'][reg_name].predict(x[REG])[0])
    output = dict(champion=champion,models=votes,agreement=sum(v['prediction']==champion['prediction'] for v in votes)/len(votes),
        airflow_estimate=airflow,airflow_model=reg_name,out_of_range=out_of_range,
        nearest_trial={k:(nearest[k].item() if isinstance(nearest[k],np.generic) else nearest[k]) for k in FEATURES+['STATUS']},
        nearest_distance=float(np.sqrt(distances.loc[idx])),threshold=trial.threshold,
        note='Experimental estimate within one apparatus; classifier probabilities are not calibrated. Airflow regression is shown separately and does not replace the entered measurement.')
    with connect() as db:
        ensure_history_table(db)
        cursor = db.execute('INSERT INTO predictions(created,inputs,output) VALUES (?,?,?)',
            (datetime.now(timezone.utc).isoformat(),trial.model_dump_json(),json.dumps(output)))
        output['id'] = cursor.lastrowid
    return output


@app.post('/api/predict/regression')
def predict_regression(trial: RegressionTrial):
    ready()
    x = pd.DataFrame([{key: getattr(trial,key.lower()) for key in REG}])
    ranges = state['report']['dataset']['ranges']
    out_of_range = [c for c in REG if not ranges[c]['min']<=float(x.iloc[0][c])<=ranges[c]['max']]
    models = [dict(name=row['name'],prediction=float(state['models']['regressors'][row['name']].predict(x)[0]),validation_rmse=row['validation_rmse']) for row in state['report']['regression']]
    dev_settings = state['development'].drop_duplicates('setting_id')
    spread = dev_settings[REG].std().replace(0,1)
    distances = (((dev_settings[REG]-x.iloc[0][REG].astype(float))/spread)**2).sum(axis=1)
    idx = distances.idxmin()
    nearest = dev_settings.loc[idx]
    output = dict(task='regression',champion=models[0],models=models,
        nearest_setting={k:(nearest[k].item() if isinstance(nearest[k],np.generic) else nearest[k]) for k in REG+['AIRFLOW']},
        nearest_distance=float(np.sqrt(distances.loc[idx])),out_of_range=out_of_range,
        note='Setting-level airflow estimate from DISTANCE, FREQUENCY, and DESIBEL. Independent inputs may represent an unsupported apparatus combination.')
    with connect() as db:
        ensure_history_table(db)
        cursor = db.execute('INSERT INTO predictions(created,inputs,output) VALUES (?,?,?)',
            (datetime.now(timezone.utc).isoformat(),trial.model_dump_json(),json.dumps(output)))
        output['id'] = cursor.lastrowid
    return output


class Search(BaseModel):
    model_config = ConfigDict(extra='forbid')
    fuel: str
    size: str
    max_distance: float = Field(default=200,ge=1,le=500)


@app.post('/api/search')
def search(query: Search):
    ready()
    if query.size not in state['report']['dataset']['size_by_fuel'].get(query.fuel,[]):
        raise HTTPException(422,'Unsupported fuel/size combination')
    dev = state['development']
    candidates = dev[(dev.FUEL==query.fuel)&(dev.SIZE==query.size)&(dev.DISTANCE<=query.max_distance)][FEATURES].drop_duplicates()
    if candidates.empty:
        return {'candidates':[],'note':'No development settings satisfy the constraint.'}
    scorer_name = state['models']['champion']
    model = state['models']['classifiers'][scorer_name]
    note_prefix = f'Ranked development-set settings using {scorer_name}'
    if not hasattr(model,'predict_proba'):
        scorer_name = next((r['name'] for r in state['report']['classification'] if hasattr(state['models']['classifiers'][r['name']],'predict_proba')),None)
        if scorer_name is None:
            raise HTTPException(409,'No probability-scoring classifier is available for setting search.')
        model = state['models']['classifiers'][scorer_name]
        note_prefix = f'Ranked development-set settings using {scorer_name} (top validation classifier with probabilities; champion uses decision margins)'
    candidates = candidates.copy()
    candidates['probability'] = model.predict_proba(candidates[FEATURES])[:,1]
    candidates = candidates.sort_values(['probability','DESIBEL'],ascending=[False,True]).head(8)
    return {'candidates':candidates.to_dict('records'),
        'note':f'{note_prefix}; optimistic in-sample scores, not independent verification. Instrument readings co-vary and cannot be controlled independently.'}


@app.get('/api/history')
def history():
    ready()
    with connect() as db:
        ensure_history_table(db)
        rows = db.execute('SELECT * FROM predictions ORDER BY id DESC LIMIT 30').fetchall()
    return [dict(id=r['id'],created=r['created'],inputs=json.loads(r['inputs']),output=json.loads(r['output'])) for r in rows]


@app.get('/api/export/{kind}')
def export(kind: Literal['classification','regression','report']):
    ready()
    if kind=='report':
        return FileResponse(ROOT/'artifacts/report.json',filename='sonic-experiment-report.json')
    rows = state['report'][kind]
    keys = [k for k,v in rows[0].items() if not isinstance(v,(list,dict))]
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream,fieldnames=keys,extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
    return Response(stream.getvalue(),media_type='text/csv',headers={'Content-Disposition':f'attachment; filename="sonic-{kind}.csv"'})


app.mount('/',StaticFiles(directory=ROOT/'frontend',html=True),name='frontend')
