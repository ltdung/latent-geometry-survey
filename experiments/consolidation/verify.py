"""Independent re-aggregation. Read sample-level files instead of evaluation JSON."""
from collections import defaultdict
import csv
import gzip
import itertools
from pathlib import Path
import math
import numpy as np

if not __debug__:
    raise RuntimeError('Run without -O to keep all consistency checks enabled.')

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / 'neural/runs/ae_baseline_20261003'
AUDIT = HERE.parent / 'semantic_audit/results_20261004'
MODELS = ('mlp','cnn','transformer')
METHODS = ('identity','procrustes','affine','shuffled_affine','constant_code')
SEEDS = (11,23,37,51,71)
DIRECTIONS = list(itertools.permutations(MODELS,2))


def indexed(name, fields, expected):
    with (HERE/name).open(encoding='utf8',newline='') as f:
        records = list(csv.DictReader(f))
    bykey = {tuple(r[k] for k in fields):r for r in records}
    assert len(bykey)==len(records)==expected
    return bykey


def compare(number, saved):
    if not math.isclose(number, float(saved), rel_tol=3e-7, abs_tol=1e-12):
        raise AssertionError((number,saved))


def errors(path, col, expected_ids):
    per_case = defaultdict(list)
    with gzip.open(path,'rt',encoding='utf8',newline='') as f:
        data = csv.reader(f)
        pos = next(data).index(col)
        for line in data:
            if line[1]=='baseline':
                continue
            seq = per_case[tuple(line[1:4])]
            assert int(line[0])==expected_ids[len(seq)]
            seq.append(float(line[pos]))
    assert len(per_case)==33 and all(len(x)==len(expected_ids) for x in per_case.values())
    return {k:math.fsum(v)/len(v) for k,v in per_case.items()}


key = ['dataset','width','seed']
singles = indexed('encoders.csv',key+['encoder'],60)
directions = key+['source','destination']
transfers = indexed('transfers.csv',directions+['method'],600)
paired = indexed('paired.csv',directions,120)
excess = indexed('affine_excess.csv',directions,120)
totals = {}
for dataset, width in itertools.product(('mnist','etth1'),('8','32')):
    sensor = dataset=='etth1'
    counts=[]
    for seed in SEEDS:
        group = (dataset,width,str(seed))
        folder = Path(dataset)/('d'+width)/('seed'+str(seed))
        with np.load(RUN/folder/'codes.npz', allow_pickle=False) as z:
            ids = z['ids_test'].astype(int)
        base = errors(RUN/folder/'reconstruction_per_sample.csv.gz','mse',ids)
        if sensor:
            prediction = errors(RUN/folder/'forecast_per_origin.csv.gz','mae_raw',range(11520,14305))
        with np.load(AUDIT/folder/'per_sample_mse.npz',allow_pickle=False) as archive:
            sem = {k:math.fsum(archive[k])/len(ids) for k in archive.files}
        for model in MODELS:
            row = singles[group+(model,)]
            compare(base[model,model,'native'],row['reconstruction_mse'])
            compare(sem['native__'+model],row['native_target_mse'])
            if sensor:
                compare(prediction[model,model,'native'],row['forecast_mae'])
        for src,dst in DIRECTIONS:
            pair = group+(src,dst)
            loss = {}
            for method in METHODS:
                row=transfers[pair+(method,)]
                r=base[src,dst,method]
                v=sem[src+'__to__'+dst+'__'+method]
                compare(r,row['cross_mse'])
                compare(r/base[dst,dst,'native'],row['reconstruction_ratio'])
                compare(v,row['semantic_mse'])
                compare(v-sem['native__'+dst],row['semantic_excess'])
                loss[method] = [r,v]
                if sensor:
                    forecast=prediction[src,dst,method]
                    compare(forecast,row['forecast_mae'])
                    compare(forecast/prediction[dst,dst,'native'],row['forecast_ratio'])
                    loss[method].append(forecast)
                else:
                    assert not row['forecast_mae'] and not row['forecast_ratio']
            results=[]
            terms = excess[pair]
            compare(loss['affine'][1]-sem['native__'+dst],terms['excess'])
            compare(float(terms['disagreement'])+float(terms['interaction']),terms['excess'])
            for k,aff,orth in zip(['cross_mse_ratio','semantic_mse_ratio','forecast_mae_ratio'],
                                  loss['affine'],loss['procrustes']):
                compare(aff/orth,paired[pair][k])
                results.append(aff<orth)
            counts.append(results+[all(results)])
    totals[dataset,width]=np.sum(counts,axis=0).tolist()
    print(dataset,width,'lower error counts including joint',totals[dataset,width])
assert totals=={('mnist','8'):[30,30,30],('mnist','32'):[30,30,30],
               ('etth1','8'):[29,17,13,10],('etth1','32'):[30,15,17,10]}
print('Matched 60 encoders, 600 transfers, 300 forecasts and 120 paired comparisons.')
