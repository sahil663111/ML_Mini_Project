import json
import sqlite3
import pytest
from fastapi.testclient import TestClient
from backend.app import app, state
from backend.train import ROOT, read_data, split_data, FEATURES


@pytest.fixture(scope='module')
def client(tmp_path_factory):
    # Keep test history isolated from the demonstration database.
    import backend.app as module
    test_db = tmp_path_factory.mktemp('db')/'history.sqlite'
    def connect():
        db = sqlite3.connect(test_db)
        db.row_factory = sqlite3.Row
        return db
    original = module.connect
    module.connect = connect
    with TestClient(app) as client:
        yield client
    module.connect = original


def payload(client):
    row = state['development'].iloc[0]
    return {key.lower():str(row[key]) if key in ['SIZE','FUEL'] else float(row[key]) for key in FEATURES}


def test_group_splits_and_manifest():
    frame = read_data()
    parts = split_data(frame)
    groups = [set(p.setting_id) for p in parts]
    assert not (groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    assert sum(map(len,parts))==len(frame)
    manifest = json.loads((ROOT/'artifacts/splits.json').read_text())
    for name, group in zip(['train','validation','test'],groups):
        assert set(manifest[name])==group


def test_report_and_champion_selection(client):
    report = client.get('/api/report').json()
    winner = max(report['classification'],key=lambda r:r['validation_f1'])
    assert winner['name']==report['protocol']['winner']
    assert len(report['classification'])>=17
    assert not {'concept', 'rules', 'rl'} & report.keys()
    assert sum(map(sum,winner['confusion']))==report['protocol']['splits']['test']['rows']
    assert client.get('/api/health').json()['status']=='ready'


def test_predict_consistency_and_history(client):
    p = payload(client)
    response = client.post('/api/predict',json=p)
    assert response.status_code==200, response.text
    result = response.json()
    assert len(result['models'])==len(state['models']['classifiers'])
    assert 0<=result['agreement']<=1
    champion = result['champion']
    if champion['score_type'] == 'probability':
        assert champion['prediction']==int(champion['probability']>=.5)
    else:
        assert champion['probability'] is None
        assert champion['prediction']==int(champion['margin']>=0)
    assert result['out_of_range']==[]
    history = client.get('/api/history').json()
    assert history[0]['inputs']['fuel']==p['fuel']


def test_predict_regression_endpoint_and_validation(client):
    p = payload(client)
    reg_payload = {k: p[k] for k in ['distance', 'frequency', 'desibel']}
    response = client.post('/api/predict/regression', json=reg_payload)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['task'] == 'regression'
    assert len(result['models']) == len(state['models']['regressors'])
    assert result['champion']['name'] == state['report']['regression'][0]['name']
    assert result['out_of_range'] == []
    assert client.post('/api/predict/regression', json={**reg_payload, 'frequency': 0}).status_code == 422
    assert client.post('/api/predict/regression', json={**reg_payload, 'fuel': 'gasoline'}).status_code == 422
    history = client.get('/api/history').json()
    assert history[0]['output']['task'] == 'regression'


def test_threshold_and_margins(client):
    p = payload(client)
    lo = client.post('/api/predict',json={**p,'threshold':.05}).json()
    hi = client.post('/api/predict',json={**p,'threshold':.95}).json()
    for left,right in zip(lo['models'],hi['models']):
        if left['score_type']=='probability':
            assert left['probability']==right['probability']
            assert left['prediction']>=right['prediction']
        else:
            assert left['probability'] is None
            assert left['prediction']==right['prediction']


def test_input_validation(client):
    p = payload(client)
    for change in [{'fuel':'unknown'},{'size':'7','fuel':'gasoline'},{'frequency':0},{'airflow':-1},{'threshold':1.1},{'distance':501}]:
        assert client.post('/api/predict',json={**p,**change}).status_code==422
    assert client.post('/api/predict',json={**p,'unexpected':'x'}).status_code==422


def test_search_only_development_settings(client):
    p = payload(client)
    response = client.post('/api/search',json={'fuel':p['fuel'],'size':p['size'],'max_distance':200})
    assert response.status_code==200
    candidates = response.json()['candidates']
    assert candidates
    dev=state['development']
    for candidate in candidates:
        matches=dev[(dev.FUEL==candidate['FUEL'])&(dev.SIZE==candidate['SIZE'])]
        assert ((matches[['DISTANCE','FREQUENCY']]==[candidate['DISTANCE'],candidate['FREQUENCY']]).all(axis=1)).any()


def test_exports_and_frontend(client):
    assert 'text/csv' in client.get('/api/export/classification').headers['content-type']
    assert client.get('/api/export/report').json()['project']=='SONIC'
    for route in ['/','/app.js','/style.css','/docs']:
        assert client.get(route).status_code==200


def test_vercel_entrypoint_and_temp_history_path(monkeypatch):
    import tempfile
    import tomllib
    from pathlib import Path
    from backend.app import history_db_path

    config = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    assert config['tool']['vercel']['entrypoint'] == 'backend.app:app'
    deps = ' '.join(config['project']['dependencies'])
    for pkg in ['fastapi', 'scikit-learn', 'pandas', 'numpy', 'openpyxl', 'joblib']:
        assert pkg in deps
    assert (ROOT / '.python-version').read_text(encoding='utf-8').strip() == '3.12'

    monkeypatch.delenv('VERCEL', raising=False)
    assert history_db_path() == ROOT / 'artifacts' / 'history.sqlite'

    monkeypatch.setenv('VERCEL', '1')
    assert history_db_path() == Path(tempfile.gettempdir()) / 'sonic-history.sqlite'



