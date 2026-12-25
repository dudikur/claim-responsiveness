"""Numbers quoted in the text of the Results that no table in results/ holds directly.

Run from the repository root, after notebooks/reproduce.ipynb:  python -X utf8 scripts/text_numbers.py
Uses only saved files (data/ and results/); no texts and no GPU are needed. Prints to the screen and writes results/text_numbers.csv.
"""
import json
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score

SEED, N_BOOT = 20261221, 1000                     # the values used in the notebook
T = json.load(open('results/decision.json'))['thresholds']
e = pd.read_csv('results/errors_B.csv', encoding='utf-8-sig')
key = pd.concat([pd.read_csv(f'data/samples/{s}_key.csv', encoding='utf-8-sig', dtype={'Post_ID': str}).assign(tset=s) for s in ('test1', 'test2', 'test3')])
key['w'] = key.groupby('tset').weight.transform(lambda w: w / w.sum() * len(w))
e = e.merge(key[['label_id', 'Post_ID', 'page_bloc', 'post_key', 'w']], on='label_id', validate='1:1').reset_index(drop=True)
e = e.merge(pd.read_csv('data/pairs_meta.csv', encoding='utf-8-sig', usecols=['pair_id', 'n_words']), on='pair_id', validate='1:1')
AL = pd.read_csv('data/labels/author_labels.csv')
b = AL[(AL.version == 'before_corrections') & AL['sample'].str.startswith('test')]
b = b.assign(B0=(b.t_post_content.eq(1) & b.condA.eq(1) & b.condB.eq(1)).astype(int))[['label_id', 'B0']]
no = AL[(AL.version == 'final') & AL['sample'].str.startswith('test')][['label_id', 't_no_one']]
e = e.merge(b, on='label_id', validate='1:1').merge(no, on='label_id', validate='1:1')
out = []
def say(name, value): out.append({'quantity': name, 'value': value}); print(f'{name}: {value}')

gold, flag, cats = e.B.eq(1), e.p_tfidf >= T['tfidf|B'], [c for c in e if c.startswith('cat_')]
say('gold test pairs', len(e)); say('claim-responsive cross-bloc gold pairs', int((gold & e.cross.eq(1)).sum()))
say('pairs flagged, TF-IDF classifier', int(flag.sum())); say('pairs flagged, DictaBERT', int((e.p_bert >= T['bert|B']).sum()))
for n, m in {'claim-responsive': gold, 'not claim-responsive': ~gold, 'false positives': flag & ~gold, 'correctly left out': ~flag & ~gold,
             'missed': ~flag & gold, 'found': flag & gold}.items():
    say(f'median words, {n}', float(e.n_words[m].median()))
say('false positives', int((flag & ~gold).sum())); say('false positives in no text category', int((~e[flag & ~gold][cats].any(axis=1)).sum()))
say('share directed at no one, weighted', round(float(np.average(e.t_no_one, weights=e.w)), 4))
types = pd.read_csv('data/captions.csv').set_index('post_key').post_type; c = e.post_key.map(types).eq('ceremonial')
say('ceremonial gold pairs', int(c.sum())); say('ceremonial gold posts', e[c].post_key.nunique()); say('ceremonial gold pairs, claim-responsive', int((c & gold).sum()))

# DictaBERT minus the TF-IDF classifier for B, with each version of the gold labels (same bootstrap as the notebook)
e['tset'] = e.tset.astype(str); e['unit'] = e.tset + '|' + e.Post_ID
g = e.groupby(['tset', 'page_bloc']).unit.unique(); rows = e.groupby('unit').indices; r = np.random.default_rng(SEED)
boot = [np.concatenate([rows[p] for u in g for p in r.choice(u, len(u))]) for _ in range(N_BOOT)]
def diff(y, i): return np.nan if y[i].sum() == 0 else average_precision_score(y[i], e.p_bert.to_numpy()[i], sample_weight=e.w.to_numpy()[i]) - average_precision_score(y[i], e.p_tfidf.to_numpy()[i], sample_weight=e.w.to_numpy()[i])
for n, y in (('final labels', e.B.to_numpy()), ('labels before the review', e.B0.to_numpy())):
    lo, hi = np.nanpercentile([diff(y, i) for i in boot], [2.5, 97.5])
    say(f'PR-AUC difference for B, DictaBERT minus TF-IDF, {n}', f'{diff(y, np.arange(len(e))):.3f} [{lo:.3f}, {hi:.3f}]')
pd.DataFrame(out).to_csv('results/text_numbers.csv', index=False)
