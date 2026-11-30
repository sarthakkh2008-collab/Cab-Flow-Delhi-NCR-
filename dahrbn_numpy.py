"""Dependency-light DA-HRBN inference for exported GRU/BiLSTM weights."""
from __future__ import annotations
import json
import numpy as np


def _sigmoid(x):
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def _gru(seq, w_ih, w_hh, b_ih, b_hh):
    hidden = w_hh.shape[1]
    h = np.zeros(hidden, dtype=np.float64)
    for x in seq:
        gx = x @ w_ih.T + b_ih
        gh = h @ w_hh.T + b_hh
        xr, xz, xn = np.split(gx, 3)
        hr, hz, hn = np.split(gh, 3)
        r = _sigmoid(xr + hr)
        z = _sigmoid(xz + hz)
        n = np.tanh(xn + r * hn)
        h = (1.0 - z) * n + z * h
    return h


def _lstm_direction(seq, w_ih, w_hh, b_ih, b_hh, reverse=False):
    hidden = w_hh.shape[1]
    h = np.zeros(hidden, dtype=np.float64)
    c = np.zeros(hidden, dtype=np.float64)
    iterator = seq[::-1] if reverse else seq
    for x in iterator:
        gates = x @ w_ih.T + h @ w_hh.T + b_ih + b_hh
        i, f, g, o = np.split(gates, 4)
        i, f, o = _sigmoid(i), _sigmoid(f), _sigmoid(o)
        g = np.tanh(g)
        c = f * c + i * g
        h = o * np.tanh(c)
    return h


def model_predict(model, seq):
    """Return normalized target for one (sequence_length, features) sequence."""
    seq = np.asarray(seq, dtype=np.float64)
    if model['kind'] == 'gru':
        h = _gru(seq, model['w_ih'], model['w_hh'], model['b_ih'], model['b_hh'])
    elif model['kind'] == 'bilstm':
        hf = _lstm_direction(seq, model['w_ih_f'], model['w_hh_f'], model['b_ih_f'], model['b_hh_f'])
        hb = _lstm_direction(seq, model['w_ih_b'], model['w_hh_b'], model['b_ih_b'], model['b_hh_b'], reverse=True)
        h = np.concatenate([hf, hb])
    else:
        raise ValueError('Unknown model type: ' + str(model['kind']))
    return float(h @ model['w_out'].reshape(-1) + model['b_out'].reshape(-1)[0])


def load_ensemble(path):
    archive = np.load(path, allow_pickle=False)
    metadata = json.loads(str(archive['metadata'].item()))
    models = []
    for i, spec in enumerate(metadata['models']):
        prefix = f'm{i}_'
        m = {'kind': spec['kind']}
        for key in spec['arrays']:
            m[key] = archive[prefix + key]
        models.append(m)
    return {
        'metadata': metadata,
        'models': models,
        'weights': archive['weights'].astype(float),
        'demand_mean': float(metadata['demand_mean']),
        'demand_std': float(metadata['demand_std']),
        'seq_len': int(metadata['seq_len']),
    }


def make_features(counts, timestamps, demand_mean, demand_std):
    """Features: normalized log-count + cyclic hour/day-of-week."""
    counts = np.asarray(counts, dtype=float)
    timestamps = list(timestamps)
    logd = (np.log1p(np.maximum(counts, 0)) - demand_mean) / (demand_std or 1.0)
    rows = []
    for val, ts in zip(logd, timestamps):
        hour = ts.hour + ts.minute / 60.0
        dow = ts.weekday()
        rows.append([val, np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24),
                     np.sin(2*np.pi*dow/7), np.cos(2*np.pi*dow/7)])
    return np.asarray(rows, dtype=float)


def predict_sequence(ensemble, counts, timestamps):
    """Predict the next hour count for a zone."""
    meta = ensemble['metadata']
    seq_len = ensemble['seq_len']
    if len(counts) < seq_len:
        raise ValueError(f'Need at least {seq_len} hourly observations')
    feats = make_features(counts[-seq_len:], timestamps[-seq_len:], ensemble['demand_mean'], ensemble['demand_std'])
    normalized = np.array([model_predict(m, feats) for m in ensemble['models']])
    norm_prediction = float(np.dot(ensemble['weights'], normalized))
    log_prediction = norm_prediction * ensemble['demand_std'] + ensemble['demand_mean']
    return max(0.0, float(np.expm1(np.clip(log_prediction, -8, 8))))


def forecast_many(ensemble, counts, timestamps, hours=24):
    """Autoregressive multi-step forecast, appending predicted counts as history."""
    counts = list(map(float, counts))
    timestamps = list(timestamps)
    if not timestamps:
        raise ValueError('No timestamps supplied')
    last = timestamps[-1]
    out = []
    for step in range(1, int(hours)+1):
        target_ts = last + __import__('datetime').timedelta(hours=step)
        pred = predict_sequence(ensemble, counts, timestamps)
        out.append({'timestamp': target_ts.isoformat(), 'predicted_demand': round(pred, 3)})
        counts.append(pred)
        timestamps.append(target_ts)
    return out
