"""Step 3: draw the gold test set first, before any other set.

Run:  python -X utf8 draw_test.py [PAIRS_DIR] [DEV_POSTS_CSV] [OUT_DIR]
Design (Methods 3.3): about 200 pairs from at least 50 posts, stratified by page bloc and comment type,
comments of 10 or more words oversampled, selection probabilities recorded.
  Stage 1: 25 posts per page bloc, simple random sample within bloc (codebook-development posts excluded).
  Stage 2: in each drawn post, 4 pairs: one per cell (in-bloc/cross-bloc x under 10 / 10+ words).
           An empty cell is replaced by the other length band of the same comment type.
  Selection probability of a pair = P(post) x P(pair | post).
Outputs:
  test_key.csv        pairs with bloc, comment type and probabilities (do NOT open while labelling)
  test_to_label.xlsx  blind labelling file: no bloc, no comment type, shuffled
  test_exclusions.csv posts, commenters and duplicate clusters that no other set may use
"""
import os
import sys

import numpy as np
import pandas as pd

SEED = 20261202
POSTS_PER_BLOC = 25
HERE = os.path.dirname(os.path.abspath(__file__))
PAIRS_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "step1_pairs")
DEV = sys.argv[2] if len(sys.argv) > 2 else r"C:\studies\text analysis seminal\assignment3\data_audit\pilot_posts.csv"
OUT = sys.argv[3] if len(sys.argv) > 3 else HERE


def main():
    rng = np.random.default_rng(SEED)
    pairs = pd.read_csv(os.path.join(PAIRS_DIR, "pairs.csv"), dtype={"Post_ID": str, "Comment_ID": str})
    posts = pd.read_csv(os.path.join(PAIRS_DIR, "posts.csv"), dtype={"Post_ID": str})
    dev_ids = set(pd.read_csv(DEV, dtype=str)["post_id"])
    eligible = posts[~posts["Post_ID"].isin(dev_ids)]
    n_dev_removed = len(posts) - len(eligible)

    drawn = []
    for bloc, g in eligible.groupby("page_bloc"):
        g = g.sort_values("post_key")
        idx = rng.choice(len(g), size=POSTS_PER_BLOC, replace=False)
        d = g.iloc[np.sort(idx)].copy()
        d["p_post"] = POSTS_PER_BLOC / len(g)
        d["n_bloc_posts"] = len(g)
        drawn.append(d)
    tp = pd.concat(drawn)

    rows = []
    for r in tp.itertuples():
        pp = pairs[pairs["Post_ID"] == r.Post_ID].sort_values("pair_id")
        for cross in (0, 1):
            cp = pp[pp["cross"] == cross]
            cells = {band: cp[cp["long_band"] == band] for band in (0, 1)}
            for band in (1, 0):
                cell = cells[band]
                used_band = band
                if len(cell) == 0:  # replace by the other band of the same comment type
                    used_band = 1 - band
                    cell = cells[used_band]
                taken = [x["pair_id"] for x in rows if x["Post_ID"] == r.Post_ID]
                cell = cell[~cell["pair_id"].isin(taken)]
                if len(cell) == 0:
                    continue
                pick = cell.iloc[rng.integers(len(cell))]
                k = 2 if len(cells[1 - used_band]) == 0 else 1  # cell drawn twice when the other band is empty
                rows.append(dict(pick, cell="%s_%s" % ("cross" if cross else "in", "long" if used_band else "short"),
                                 p_post=r.p_post, p_within=min(1.0, k / len(cells[used_band])) if len(cells[used_band]) else 1.0))
    T = pd.DataFrame(rows)
    T["p_select"] = T["p_post"] * T["p_within"]
    T["weight"] = 1 / T["p_select"]
    T = T.merge(posts[["Post_ID", "caption"]], on="Post_ID", how="left")
    T["label_id"] = ["T%03d" % i for i in rng.permutation(len(T)) + 1]
    T = T.sort_values("label_id")

    keep = ["label_id", "pair_id", "post_key", "Post_ID", "page", "page_bloc", "hashed_user", "user_bloc", "cross", "cell",
            "n_words", "long_band", "truncated", "dup_cluster", "p_post", "p_within", "p_select", "weight"]
    T[keep].to_csv(os.path.join(OUT, "test_key.csv"), index=False, encoding="utf-8-sig")

    ex = pd.concat([pd.DataFrame({"kind": "post", "value": T["Post_ID"].unique()}),
                    pd.DataFrame({"kind": "hashed_user", "value": T["hashed_user"].unique()}),
                    pd.DataFrame({"kind": "dup_cluster", "value": T["dup_cluster"].astype(str).unique()})])
    ex.to_csv(os.path.join(OUT, "test_exclusions.csv"), index=False, encoding="utf-8-sig")

    write_label_file(T, os.path.join(OUT, "test_to_label.xlsx"))

    in_other = pairs[pairs["Post_ID"].isin(set(T["Post_ID"])) | pairs["hashed_user"].isin(set(T["hashed_user"])) |
                     pairs["dup_cluster"].isin(set(T["dup_cluster"]))]
    log = ["# Test-set draw", "",
           "- Seed %d; %d posts per page bloc; codebook-development posts removed from the frame: %d." % (SEED, POSTS_PER_BLOC, n_dev_removed),
           "- Posts drawn: %d (frame: %s)." % (tp["Post_ID"].nunique(), ", ".join("%s %d" % (b, n) for b, n in eligible["page_bloc"].value_counts().sort_index().items())),
           "- Pairs drawn: %d; by cell: %s." % (len(T), ", ".join("%s %d" % kv for kv in T["cell"].value_counts().sort_index().items())),
           "- Pairs that share a post, commenter or duplicate cluster with the test set, and so leave every other set: %s of %s." % (f"{len(in_other):,}", f"{len(pairs):,}"),
           "- Files: test_key.csv (do not open while labelling), test_to_label.xlsx (blind), test_exclusions.csv."]
    open(os.path.join(OUT, "test_draw_log.md"), "w", encoding="utf-8").write("\n".join(log) + "\n")
    print("\n".join(log))


def write_label_file(T, path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "pairs"
    ws.sheet_view.rightToLeft = True
    cols = ["label_id", "page", "caption", "claims", "comment",
            "t_post_content", "t_politician", "t_other_politician", "t_other_commenter", "t_no_one",
            "condA", "claim_no", "condB", "direction", "unsure", "note"]
    ws.append(cols)
    for r in T.itertuples():
        ws.append([r.label_id, r.page, r.caption, None, r.comment] + [None] * 11)
    widths = dict(A=8, B=16, C=60, D=40, E=50, F=8, G=8, H=8, I=8, J=8, K=8, L=8, M=8, N=10, O=8, P=30)
    for c, w in widths.items():
        ws.column_dimensions[c].width = w
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDDDDD")
    fill = PatternFill("solid", fgColor="FFF6D5")
    n = ws.max_row
    for row in ws.iter_rows(min_row=2, max_row=n):
        for i in (2, 3, 4):
            row[i].alignment = Alignment(wrap_text=True, vertical="top")
        for i in range(5, 16):
            row[i].fill = fill
    ws.freeze_panes = "F2"
    yes = DataValidation(type="list", formula1='"כן"', allow_blank=True)
    yn = DataValidation(type="list", formula1='"כן,לא"', allow_blank=True)
    dr = DataValidation(type="list", formula1='"בעד,נגד,לא ברור"', allow_blank=True)
    for dv in (yes, yn, dr):
        ws.add_data_validation(dv)
    for col in "FGHIJO":
        yes.add("%s2:%s%d" % (col, col, n))
    for col in "KM":
        yn.add("%s2:%s%d" % (col, col, n))
    dr.add("N2:N%d" % n)

    g = wb.create_sheet("הוראות")
    g.sheet_view.rightToLeft = True
    g.column_dimensions["A"].width = 120
    for t in ["תיוג זוגות – לפי חלק ב בקודבוק v1.1. ממלאים רק את העמודות הצהובות.",
              "עמודת claims תתמלא אוטומטית מקובץ תיוג הכיתובים, אחרי שהכיתובים יתויגו. לא מתייגים זוגות לפני כן.",
              "שלב 1 – יעד (אפשר כמה): t_post_content תוכן הפוסט · t_politician הפוליטיקאי כאדם · t_other_politician פוליטיקאי אחר · t_other_commenter מגיב אחר · t_no_one אף אחד.",
              "אם t_post_content לא סומן – עוצרים.",
              "שלב 2 – condA: האם התגובה מצביעה על טענה מסוימת בפוסט (כן/לא). claim_no: ט1, ט2... או 'לא ברשימה' + הערה. אם 'לא' – עוצרים.",
              "שלב 3 – condB: האם יש נימוק (עובדה, דוגמה או ניסיון, היגיון) בעד או נגד הטענה שסומנה (כן/לא).",
              "direction: בעד / נגד / לא ברור (רק אם condA = כן).",
              "unsure: 'כן' כשמתלבטים, והסבר קצר ב-note. הטון לא משפיע על אף שאלה. שופטים רק לפי הטקסט הגלוי.",
              "לא פותחים את test_key.csv בזמן התיוג."]:
        g.append([t])
    g["A1"].font = Font(bold=True)
    wb.save(path)


if __name__ == "__main__":
    main()
