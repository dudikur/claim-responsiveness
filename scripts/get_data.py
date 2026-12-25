"""Download the comment and caption texts from ILElectionData and add them to the analysis table.

The repository holds the analysis table without any text (data/pairs_meta.csv, data/posts_meta.csv).
This script fetches the public ILElectionData corpus (GPL-3.0) and writes data/pairs.csv and data/posts.csv,
which the notebook reads. Texts are cleaned exactly as in scripts/build_pairs.py (whitespace collapsed, ends stripped).

Usage (from the repository root):
    python -X utf8 scripts/get_data.py                      # clones ILElectionData into ./ILElectionData (about 400 MB)
    python -X utf8 scripts/get_data.py PATH/TO/ILElectionData   # use a copy you already have
"""
import os, re, subprocess, sys, zipfile
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'ILElectionData')
URL = 'https://github.com/jschler/ILElectionData.git'
WS = re.compile(r'\s+')
# the comment files that cover the outcome window (1 February to 1 March 2020)
FILES = ['comments_2020_01', 'comments_2020_02_part1', 'comments_2020_02_part2', 'comments_2020_03_part1', 'comments_2020_03_part2', 'comments_2020_03_part3']


def clean(s):
    return s.fillna('').str.replace(WS, ' ', regex=True).str.strip()


def main():
    if not os.path.exists(os.path.join(SRC, 'dataset')):
        print('cloning', URL); subprocess.run(['git', 'clone', '--depth', '1', URL, SRC], check=True)
    pm = pd.read_csv(os.path.join(ROOT, 'data', 'pairs_meta.csv'), dtype=str)
    po = pd.read_csv(os.path.join(ROOT, 'data', 'posts_meta.csv'), dtype=str)
    want = set(pm.Comment_ID)

    parts = []
    cdir = os.path.join(SRC, 'dataset', 'comments')
    for f in FILES:
        z = [x for x in os.listdir(cdir) if x.startswith(f) and x.endswith('.zip')][0]
        with zipfile.ZipFile(os.path.join(cdir, z)) as zf:
            for fn in zf.namelist():
                if fn.lower().endswith('.csv') and '__MACOSX' not in fn:
                    d = pd.read_csv(zf.open(fn), dtype=str, usecols=['Comment_ID', 'Data'])
                    parts.append(d[d.Comment_ID.isin(want)])
    C = pd.concat(parts).drop_duplicates('Comment_ID')       # the first row of a Comment_ID, as in build_pairs.py
    C['comment'] = clean(C.Data)
    pairs = pm.merge(C[['Comment_ID', 'comment']], on='Comment_ID', how='left')
    missing = int(pairs.comment.isna().sum())
    cols = ['pair_id', 'post_key', 'Post_ID', 'Comment_ID', 'comment_date', 'page', 'page_bloc', 'hashed_user', 'user_bloc', 'cross',
            'comment', 'n_words', 'long_band', 'truncated', 'dup_cluster', 'dup_cluster_size']
    pairs[cols].to_csv(os.path.join(ROOT, 'data', 'pairs.csv'), index=False, encoding='utf-8-sig')

    with zipfile.ZipFile(os.path.join(SRC, 'dataset', 'posts', 'AllPosts201811_202003.csv.zip')) as zf:
        fn = [x for x in zf.namelist() if x.lower().endswith('.csv') and '__MACOSX' not in x][0]
        P = pd.read_csv(zf.open(fn), dtype=str, usecols=['Post_ID', 'Data']).drop_duplicates('Post_ID')
    P['caption'] = clean(P.Data)
    posts = po.merge(P[['Post_ID', 'caption']], on='Post_ID', how='left')
    posts['caption'] = posts.caption.fillna('')
    posts[['post_key', 'Post_ID', 'page', 'page_bloc', 'post_date', 'n_comments', 'n_in', 'n_cross', 'media_only', 'cap_words', 'caption']] \
        .to_csv(os.path.join(ROOT, 'data', 'posts.csv'), index=False, encoding='utf-8-sig')
    print(f'pairs.csv: {len(pairs):,} pairs, {missing} without text | posts.csv: {len(posts):,} posts')
    if missing: sys.exit('some comments were not found in the corpus files')


if __name__ == '__main__':
    main()
