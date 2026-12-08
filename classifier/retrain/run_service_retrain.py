"""Service-label classifier revision, isolated from all frozen prior experiments.

The original 1068-request workload is a regression set, never new training data.
Only validation selects feature order, checkpoints, seeds and feature budget.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
sys.dont_write_bytecode = True

import lightgbm as lgb
import numpy as np
from sklearn.preprocessing import StandardScaler

import ranked_mlp
import trainer as training
import utilities as common

ROOT = Path('runs/classifier')
BUDGETS = (4, 8, 12, 16)
SEEDS = (20261014, 20261015, 20261016)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def table(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def freeze_plan():
    assert not (ROOT / 'plan.json').exists()
    write(ROOT / 'plan.json', dict(
        purpose='Align request classifier with the cache service class and fix long-system ordinary coverage',
        label_1='Existing verified Agent trajectories OR request with advertised tools or visible historical tool interaction',
        label_0='Ordinary dialogue or document-grounded dialogue without tool/Agent evidence',
        label_change='Only legacy label0 with actual tool evidence is promoted; source name alone never changes a label',
        new_tool_evidence=['has_tools', 'has_tool_calls', 'has_tool_role', 'n_function_messages'],
        raw_label_retained=True,
        features='The same 16 structural/length features; exclude constant n_function_messages, retain chars AND tokens',
        split='Keep original task-group split; supplemental document/conversation components have separate frozen splits',
        regression='1068 already inspected requests are not training or validation data; Hermes may share earlier corpus identities, so no unseen claim',
        supplemental_test='New RAG document-group test; evaluate only after validation selection',
        selection='One LightGBM validation importance ranking, fixed top4/8/12/16, same three-seed MLP protocol',
        no_deployment=True, no_frozen_input_mutation=True,
        training=dict(hidden=[32,16], dropout=.05, batch_size=4096, epochs_max=150, patience=25,
                      optimizer='Adam', learning_rate=.002, weight_decay=.0001, seeds=list(SEEDS)),
        weights='Recompute from corrected labels: equal source mass then ordinary3/7 Agent4/7, preserve raw within-source weights',
        runner_sha256=sha(__file__)))


def load_raw():
    manifest = read(ROOT / 'data/manifest.json')
    assert sha(ROOT / 'data/data.npz') == manifest['data_sha256']
    assert sha(ROOT / 'data/split_indices.npz') == manifest['split_sha256']
    d = dict(np.load(ROOT / 'data/data.npz', allow_pickle=False))
    splits = dict(np.load(ROOT / 'data/split_indices.npz', allow_pickle=False))
    assert d['features'].shape[1] == 16
    assert np.array_equal(np.sort(np.concatenate(list(splits.values()))), np.arange(len(d['labels'])))
    for a, b in itertools.combinations(splits, 2):
        assert not set(d['groups'][splits[a]]) & set(d['groups'][splits[b]])
    weights = {}
    for split, ids in splits.items():
        sources, y = d['sources'][ids], d['labels'][ids]
        w = d['row_weights'][ids].astype(np.float64).copy()
        for source in np.unique(sources):
            mask = sources == source
            w[mask] *= len(ids) / len(set(sources)) / w[mask].sum()
        if set(np.unique(y)) != {0, 1}:
            raise ValueError(f"{split} needs examples of both service classes")
        for label, mass in ((0, 3/7), (1, 4/7)):
            mask = y == label
            w[mask] *= len(ids) * mass / w[mask].sum()
        assert np.isclose(w[y == 1].sum() / w.sum(), 4/7)
        weights[split] = w
    return d, splits, weights


def prepare_data(base_data, supplement):
    assert (ROOT / 'plan.json').exists()
    out = ROOT / 'data'
    oldpath = base_data / 'data.npz'
    old = dict(np.load(oldpath, allow_pickle=False))
    olds = dict(np.load(base_data / 'split_indices.npz', allow_pickle=False))
    suppath = supplement / 'supplement.npz'
    sup = dict(np.load(suppath, allow_pickle=False))
    sups = dict(np.load(supplement / 'split_indices.npz', allow_pickle=False))
    names17 = old['feature_names'].tolist()
    assert sup['feature_names'].tolist() == names17
    names = [n for n in names17 if n != 'n_function_messages']
    assert len(names) == 16
    cols = [names17.index(n) for n in names]
    y = old['labels'].copy()
    evidence = np.zeros(len(y), dtype=bool)
    for n in read(ROOT / 'plan.json')['new_tool_evidence']:
        evidence |= old['features'][:, names17.index(n)] > 0
    changed = (y == 0) & evidence
    y[changed] = 1
    # No source-only relabeling; existing positive Agent trajectory labels remain.
    assert np.array_equal(y[~changed], old['labels'][~changed])
    assert not np.asarray(sup['labels']).any(), 'This supplement is ordinary RAG only'
    nold = len(y)
    merged = dict(features=np.concatenate((old['features'][:, cols], sup['features'][:, cols])),
        feature_names=np.asarray(names), labels=np.concatenate((y, sup['labels'])),
        original_labels=np.concatenate((old['labels'], sup['labels'])),
        relabeled=np.concatenate((changed, np.zeros(len(sup['labels']), dtype=bool))),
        row_origin=np.asarray(['legacy']*nold + ['supplement_rag']*len(sup['labels'])))
    for key in ('groups', 'sources', 'row_weights', 'is_augmented', 'augmentation'):
        merged[key] = np.concatenate((old[key], sup[key]))
    splits = {s: np.concatenate((olds[s], sups[s] + nold)) for s in olds}
    groups = [set(merged['groups'][ids]) for ids in splits.values()]
    if any(a & b for a, b in itertools.combinations(groups, 2)):
        raise ValueError('A group occurs in more than one split across the input datasets')
    if any(set(np.unique(merged['labels'][ids])) != {0, 1} for ids in splits.values()):
        raise ValueError('Each merged split needs examples of both service classes')
    out.mkdir(exist_ok=False)
    np.savez_compressed(out / 'data.npz', **merged)
    np.savez_compressed(out / 'split_indices.npz', **splits)
    rows = []
    for source in np.unique(merged['sources']):
        for split, ids in splits.items():
            mask = merged['sources'][ids] == source
            yy = merged['labels'][ids][mask]
            rows.append(dict(source=str(source), split=split, records=int(mask.sum()),
                             agent=int(yy.sum()), ordinary=int((yy == 0).sum()),
                             relabeled=int(merged['relabeled'][ids][mask].sum())))
    table(out / 'source_counts.csv', rows)
    inputs = [oldpath, base_data/'split_indices.npz', suppath,
              supplement/'split_indices.npz', ROOT/'plan.json']
    write(out / 'manifest.json', dict(rows=len(merged['labels']), legacy_rows=nold,
        supplemental_rows=len(sup['labels']), features=names, changed_labels=int(changed.sum()),
        changes_by_source={str(s):int((changed & (old['sources'] == s)).sum()) for s in np.unique(old['sources'])},
        split_counts={k:len(v) for k,v in splits.items()},
        old_features_unchanged=True, old_splits_unchanged=True,
        inputs={str(p):sha(p) for p in inputs}, data_sha256=sha(out/'data.npz'), split_sha256=sha(out/'split_indices.npz')))
    load_raw()
    print(json.dumps(read(out/'manifest.json'), ensure_ascii=False), flush=True)


def weighted_loss(y, p, w):
    p = np.clip(p, np.finfo(float).eps, 1-np.finfo(float).eps)
    return float(np.average(-(y*np.log(p)+(1-y)*np.log1p(-p)), weights=w))


def rank():
    out = ROOT / 'lightgbm'
    out.mkdir(exist_ok=False)
    d, splits, weights = load_raw()
    names = d['feature_names'].tolist()
    tr, va = splits['train'], splits['validation']
    params = dict(objective='binary', n_estimators=400, learning_rate=.05,
        num_leaves=15, min_child_samples=20, subsample=.8, colsample_bytree=.8,
        random_state=0, verbose=-1, n_jobs=8)
    write(out/'protocol.json', dict(parameters=params, early_stopping=40, repeats=40,
        metric='validation single-feature permutation delta weighted LogLoss',
        data_sha256=sha(ROOT/'data/data.npz'), split_sha256=sha(ROOT/'data/split_indices.npz'),
        ranking_frozen_before_mlp=True))
    model = lgb.LGBMClassifier(**params)
    model.fit(d['features'][tr], d['labels'][tr], sample_weight=weights['train'],
        eval_set=[(d['features'][va], d['labels'][va])], eval_sample_weight=[weights['validation']],
        eval_metric='binary_logloss', callbacks=[lgb.early_stopping(40, verbose=False)])
    model.booster_.save_model(str(out/'model.txt'))
    x = d['features'][va].copy()
    base = weighted_loss(d['labels'][va], model.predict_proba(x)[:,1], weights['validation'])
    used = model.booster_.feature_importance(importance_type='split', iteration=model.best_iteration_) > 0
    records = []
    for j, name in enumerate(names):
        rng = np.random.default_rng(10000 + 2*j)
        deltas = []
        for _ in range(40):
            if used[j]:
                altered = x.copy(); altered[:, j] = x[rng.permutation(len(x)), j]
                delta = weighted_loss(d['labels'][va], model.predict_proba(altered)[:,1], weights['validation'])-base
            else:
                delta = 0.
            deltas.append(delta)
        records.append(dict(feature=name, importance=float(np.mean(deltas)), std=float(np.std(deltas, ddof=1)), original_index=j))
        print(json.dumps(dict(stage='ranking',feature=name,importance=records[-1]['importance']),ensure_ascii=False),flush=True)
    records.sort(key=lambda r:(-r['importance'],r['original_index']))
    table(out/'feature_ranking.csv', [dict(rank=i+1,**r) for i,r in enumerate(records)])
    write(out/'summary.json', dict(best_iteration=model.best_iteration_, validation_weighted_logloss=base,
        ordered_features=[r['feature'] for r in records], records=records))


def prepare_training():
    assert not (ROOT/'protocol.json').exists()
    d, splits, weights = load_raw()
    rank_protocol = read(ROOT/'lightgbm/protocol.json')
    assert rank_protocol['data_sha256'] == sha(ROOT/'data/data.npz')
    assert rank_protocol['split_sha256'] == sha(ROOT/'data/split_indices.npz')
    names = read(ROOT/'lightgbm/summary.json')['ordered_features']
    assert len(names) == len(set(names)) == 16
    assert set(names) == set(d['feature_names'].tolist())
    cols = [d['feature_names'].tolist().index(n) for n in names]
    x = d['features'][:, cols].astype(np.float64)
    median = np.nanmedian(x[splits['train']], axis=0)
    filled = np.where(np.isnan(x), median, x)
    scaler = StandardScaler().fit(filled[splits['train']])
    np.savez_compressed(ROOT/'shared_preprocessing.npz', median=median, mean=scaler.mean_, scale=scaler.scale_,
        feature_names=np.asarray(names), train_indices=splits['train'], validation_indices=splits['validation'],
        train_weights=weights['train'].astype(np.float32), validation_weights=weights['validation'])
    inputs = [ROOT/'data/data.npz', ROOT/'data/split_indices.npz', ROOT/'data/manifest.json',
        ROOT/'lightgbm/feature_ranking.csv', ROOT/'lightgbm/model.txt', ROOT/'lightgbm/summary.json',
        ROOT/'lightgbm/protocol.json', ROOT/'shared_preprocessing.npz',
        ROOT/'plan.json',Path(training.__file__),Path(common.__file__),Path(__file__)]
    inputs.append(Path(ranked_mlp.__file__))
    p = dict(status='frozen_before_training', ordered_features=names,
        feature_sets={str(k):names[:k] for k in BUDGETS}, split_counts={s:len(v) for s,v in splits.items()},
        seeds=list(SEEDS), architecture='k->32->16->1',parameters={str(k):32*k+577 for k in BUDGETS},
        training=read(ROOT/'plan.json')['training'], no_deployment=True,
        test_role='Legacy test is development holdout; supplemental RAG test is component-isolated; 1068 workload is regression only',
        inputs={str(path):sha(path) for path in inputs})
    for src, dest in ((training.__file__,'trainer_snapshot.py'),(common.__file__,'utilities_snapshot.py')):
        shutil.copyfile(src,ROOT/dest)
    write(ROOT/'protocol.json',p)
    print(json.dumps(p['feature_sets'],ensure_ascii=False),flush=True)


def dataset():
    p=read(ROOT/'protocol.json')
    for name,digest in p['inputs'].items():
        assert sha(name)==digest,name
    d,splits,weights=load_raw()
    prep=dict(np.load(ROOT/'shared_preprocessing.npz',allow_pickle=False))
    assert prep['feature_names'].tolist()==p['ordered_features']
    cols=[d['feature_names'].tolist().index(n) for n in p['ordered_features']]
    raw=d['features'][:,cols].astype(np.float64)
    x=np.where(np.isnan(raw),prep['median'],raw)
    assert np.isfinite(x).all()
    return p,d,splits,weights,prep,x


def export_logits(artifact, raw):
    x=np.asarray(raw,dtype=np.float64)
    x=np.where(np.isnan(x),np.asarray(artifact['impute_median']),x)
    for i,layer in enumerate(artifact['layers']):
        x=x@np.asarray(layer['weight']).T+np.asarray(layer['bias'])
        if i<len(artifact['layers'])-1:x=np.maximum(x,0)
    return x[:,0]


def regression(trace):
    assert (ROOT/'analysis_selection.json').exists()
    out=ROOT/'regression';out.mkdir(exist_ok=False)
    from flexkv_vllm.classifier_assets import structural
    from flexkv_vllm.classifier_assets.derived_input import DerivedInputExtractor
    extractor = DerivedInputExtractor()
    p=read(ROOT/'protocol.json');names=p['ordered_features']
    raw=[];meta=[];token_deltas=[]
    with trace.open() as f:
        for line in f:
            row=json.loads(line);body=row['body']
            structural_values=dict(zip(structural.FEATURE_NAMES,structural.extract_features(body,0).tolist()))
            prompt,_=extractor.render(body,'chat')
            structural_values['tokenized.input_text']=len(prompt)
            token_count=len(extractor.tokenizer.encode(prompt,add_special_tokens=False).ids)
            structural_values['tokenized.input_ids']=token_count
            token_deltas.append(token_count-row['expected_prompt_tokens'])
            raw.append([structural_values[n] for n in names])
            meta.append(dict(request_id=row['request_id'],group=row['session_id'],source=row['source_family'],
                truth=1 if row['region']=='agent' else 0))
    x=np.asarray(raw,dtype=np.float64)
    chosen=read(ROOT/'analysis_selection.json')['chosen_seeds']
    records=[];predictions={}
    for k in BUDGETS:
        seed=chosen[str(k)];artifact=read(ROOT/f'runs/budget_{k}/seed_{seed}/model.json')
        z=export_logits(artifact,x[:,:k]);pred=z>=0
        predictions[str(k)]=pred
        for source in ['overall']+sorted({r['source'] for r in meta}):
            mask=np.asarray([source=='overall' or r['source']==source for r in meta])
            y=np.asarray([r['truth'] for r in meta])[mask];pp=pred[mask]
            records.append(dict(budget=k,seed=seed,source=source,records=int(mask.sum()),
                accuracy=float((y==pp).mean()),errors=int((y!=pp).sum()),
                agent_as_ordinary=int(((y==1)&~pp).sum()),ordinary_as_agent=int(((y==0)&pp).sum())))
    np.savez_compressed(out/'inputs_predictions.npz',features=x,feature_names=np.asarray(names),
        request_ids=np.asarray([r['request_id'] for r in meta]),reconstructed_minus_native_token_count=np.asarray(token_deltas),
        **{f'budget_{k}':v for k,v in predictions.items()})
    table(out/'metrics.csv',records)
    write(out/'summary.json',dict(status='complete',records=records,trace_sha256=sha(trace),
        feature_names=names,token_reconstruction=dict(
            convention='Same DerivedInputExtractor as training; not native captured token counts',
            different_count_requests=int(np.count_nonzero(token_deltas)),
            min_delta=int(min(token_deltas)),max_delta=int(max(token_deltas))),
        interpretation='Already inspected regression workload; not unseen test or selection input'))
    print(json.dumps(records,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze-plan', 'prepare-data', 'rank', 'prepare-training',
                                         'train', 'evaluate', 'regression'))
    parser.add_argument('--run-dir', type=Path, default=ROOT)
    parser.add_argument('--base-data', type=Path, help='Directory with data.npz and split_indices.npz')
    parser.add_argument('--supplement', type=Path, help='Directory with supplement.npz and split_indices.npz')
    parser.add_argument('--budget', type=int, choices=BUDGETS)
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument('--device', default='cpu', help='PyTorch device for training, e.g. cpu or cuda:0')
    devices.add_argument('--physical-gpu', type=int, help='GPU selected through CUDA_VISIBLE_DEVICES')
    parser.add_argument('--trace', type=Path, help='Held-out regression workload JSONL')
    args = parser.parse_args()
    ROOT = args.run_dir.resolve()
    if args.mode == 'freeze-plan':
        ROOT.mkdir(parents=True, exist_ok=True)
        freeze_plan()
    elif args.mode == 'prepare-data':
        if not (args.base_data and args.supplement):
            parser.error('prepare-data requires --base-data and --supplement')
        prepare_data(args.base_data.resolve(), args.supplement.resolve())
    elif args.mode == 'rank':
        rank()
    elif args.mode == 'prepare-training':
        prepare_training()
    elif args.mode == 'train':
        if args.budget is None:
            parser.error('train requires --budget')
        if args.physical_gpu is not None:
            if os.environ.get('CUDA_VISIBLE_DEVICES') != str(args.physical_gpu):
                parser.error('set CUDA_VISIBLE_DEVICES to the selected --physical-gpu index')
            args.device = 'cuda:0'
        ranked_mlp.train(ROOT, dataset(), args.budget, args.device)
    elif args.mode == 'evaluate':
        ranked_mlp.evaluate(ROOT, dataset())
    elif args.mode == 'regression':
        if not args.trace:
            parser.error('regression requires --trace')
        regression(args.trace)
