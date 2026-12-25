"""Step 1 of the results stage: build the analysis table of caption-comment pairs and the caption-labelling file.

Run:  python -X utf8 build_pairs.py [DATASET_DIR] [SALT_FILE] [OUT_DIR]
Defaults are the paths on the author's computer. Raw data is never modified.
Logic follows assignment3/data_audit/data_audit.py (windows, usable-text rule, 80/20 placement, >=3 pre-window comments, v2_main map),
plus the non-Hebrew filter declared in the Methods: comments with no Hebrew letters are excluded.
Outputs: funnel.csv, pairs.csv, posts.csv, captions_to_label.xlsx, build_log.md. No raw Publisher_ID or Publisher name is written.
"""
import hashlib
import json
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = sys.argv[1] if len(sys.argv) > 1 else r"C:\studies\text analysis seminal\ILElectionData\dataset"
SALT_FILE = sys.argv[2] if len(sys.argv) > 2 else r"C:\studies\text analysis seminal\assignment3\data_audit\salt.txt"
OUT = sys.argv[3] if len(sys.argv) > 3 else HERE
BLOC_MAP = os.path.join(os.path.dirname(SALT_FILE), "bloc_map.json")

FILES = ["comments_2019_09_part1", "comments_2019_09_part2", "comments_2019_10", "comments_2019_11",
         "comments_2019_12", "comments_2020_01", "comments_2020_02_part1", "comments_2020_02_part2",
         "comments_2020_03_part1", "comments_2020_03_part2", "comments_2020_03_part3"]
WS = re.compile(r"\s+")
WORD = r"[\w\u0590-\u05FF]+"
HEB = r"[\u05D0-\u05EA]"
DATE_FMT = "%b %d, %Y @ %H:%M:%S.%f"
PRE_START, PRE_END = "2019-09-01", "2020-02-01"
OUT_START, OUT_END = "2020-02-01", "2020-03-02"
MIN_COMMENTS, HI, LO = 3, 0.8, 0.2
VARIANT = "v2_main"
LONG = 10  # comment-length band: under 10 / 10 or more words


def path_join(*p):
    return os.path.join(*p)


def variant_map(cfg, v):
    spec = cfg["variants"][v]
    m = {}
    for t in spec["tiers"]:
        for p in cfg["tiers"][t]["right"]:
            m[p] = "R"
        for p in cfg["tiers"][t]["center_left"]:
            m[p] = "C"
    for p, b in spec["overrides"].items():
        if b == "seam":
            m.pop(p, None)
        else:
            m[p] = "R" if b == "right" else "C"
    return m


def load_comments():
    parts = []
    for f in FILES:
        z = [x for x in os.listdir(path_join(BASE, "comments")) if x.startswith(f) and x.endswith(".zip")][0]
        with zipfile.ZipFile(path_join(BASE, "comments", z)) as zf:
            for fn in zf.namelist():
                if fn.lower().endswith(".csv") and "__MACOSX" not in fn:
                    parts.append(pd.read_csv(zf.open(fn), dtype=str,
                                             usecols=["Date", "PageName", "Post_ID", "Comment_ID", "Publisher_ID", "Data"]))
    return pd.concat(parts, ignore_index=True)


def hash_user(pid, salt):
    return hashlib.sha256((salt + str(pid)).encode()).hexdigest()[:12]


def main():
    os.makedirs(OUT, exist_ok=True)
    salt = open(SALT_FILE).read().strip()
    cfg = json.load(open(BLOC_MAP, encoding="utf-8"))
    pm = variant_map(cfg, VARIANT)
    funnel = []

    C0 = load_comments()
    funnel.append(("Raw comment rows", len(C0)))
    C = C0.drop_duplicates("Comment_ID").copy()
    C["dt"] = pd.to_datetime(C["Date"], format=DATE_FMT, errors="coerce")
    C["Data"] = C["Data"].fillna("").str.replace(WS, " ", regex=True).str.strip()
    C = C[C["dt"].notna()]
    C["nw"] = C["Data"].str.count(WORD)
    U = C[(C["Data"] != "") & (C["Data"] != "No Text") & (C["nw"] >= 1) & C["Publisher_ID"].notna()]
    funnel.append(("Usable (text and commenter ID)", len(U)))

    # placement from the pre-window (any usable comment on a mapped page; language not used)
    PRE = U[(U["dt"] >= PRE_START) & (U["dt"] < PRE_END)]
    P = PRE.assign(b=PRE["PageName"].map(pm)).dropna(subset=["b"])
    sh = P.groupby(["Publisher_ID", "b"]).size().unstack(fill_value=0)
    for b in "RC":
        if b not in sh:
            sh[b] = 0
    sh["n"] = sh["R"] + sh["C"]
    sh["shareR"] = sh["R"] / sh["n"]
    cl = pd.Series(np.where(sh["n"] < MIN_COMMENTS, "below_min",
                            np.where(sh["shareR"] >= HI, "R", np.where(sh["shareR"] <= LO, "C", "mixed"))), index=sh.index)

    O = U[(U["dt"] >= OUT_START) & (U["dt"] < OUT_END)]
    funnel.append(("Outcome window (1 Feb to 1 Mar 2020)", len(O)))
    O = O[O["PageName"].isin(pm)].copy()
    funnel.append(("On mapped pages", len(O)))
    O["page_bloc"] = O["PageName"].map(pm)
    O["user_bloc"] = O["Publisher_ID"].map(cl)
    O = O[O["user_bloc"].isin(["R", "C"])].copy()
    funnel.append(("By placed commenters", len(O)))
    O["cross"] = (O["user_bloc"] != O["page_bloc"]).astype(int)

    # posts with both types BEFORE the language filter (should reproduce 1,183)
    pc0 = O.groupby("Post_ID")["cross"].agg(n="size", c="sum")
    both0 = pc0[(pc0["c"] > 0) & (pc0["c"] < pc0["n"])].index
    pre_lang_posts, pre_lang_comments = len(both0), int(O["Post_ID"].isin(both0).sum())

    O["has_hebrew"] = O["Data"].str.contains(HEB, regex=True)
    non_heb = O[~O["has_hebrew"]]
    O = O[O["has_hebrew"]].copy()
    funnel.append(("With Hebrew letters (non-Hebrew excluded)", len(O)))

    pc = O.groupby("Post_ID")["cross"].agg(n="size", c="sum")
    both = pc[(pc["c"] > 0) & (pc["c"] < pc["n"])].index
    A = O[O["Post_ID"].isin(both)].copy()
    funnel.append(("On posts with both in-bloc and cross-bloc comments", len(A)))
    funnel.append(("Posts with both comment types", len(both)))
    funnel.append(("Commenters in those posts", A["Publisher_ID"].nunique()))

    # pair-level fields
    A["hashed_user"] = [hash_user(x, salt) for x in A["Publisher_ID"]]
    A["n_words"] = A["nw"].astype(int)
    A["long_band"] = (A["n_words"] >= LONG).astype(int)
    A["truncated"] = A["Data"].str.lower().str.endswith("see more").astype(int)
    A["dup_cluster"] = pd.factorize(A["Data"])[0]
    dup_size = A.groupby("dup_cluster")["Data"].transform("size")
    A["dup_cluster_size"] = dup_size.astype(int)
    A = A.sort_values(["Post_ID", "dt", "Comment_ID"])
    A["pair_id"] = ["p%06d" % i for i in range(1, len(A) + 1)]

    # posts / captions
    Pst = pd.read_csv(path_join(BASE, "posts", "AllPosts201811_202003.csv", "AllPosts201811_202003.csv"), dtype=str)
    Pst = Pst.drop_duplicates("Post_ID")
    Pst["caption"] = Pst["Data"].fillna("").str.replace(WS, " ", regex=True).str.strip()
    Pst["media_only"] = Pst["caption"].isin(["", "No Text"]).astype(int)
    Pst["cap_words"] = np.where(Pst["media_only"] == 1, 0, Pst["caption"].str.count(WORD))
    Pst["post_date"] = pd.to_datetime(Pst["Date"], format=DATE_FMT, errors="coerce").dt.strftime("%Y-%m-%d")
    posts = (A.groupby("Post_ID").agg(page=("PageName", "first"), page_bloc=("page_bloc", "first"),
                                     n_comments=("cross", "size"), n_cross=("cross", "sum"))
             .reset_index())
    posts["n_in"] = posts["n_comments"] - posts["n_cross"]
    posts = posts.merge(Pst[["Post_ID", "post_date", "caption", "media_only", "cap_words"]], on="Post_ID", how="left")
    missing_cap = int(posts["caption"].isna().sum())
    posts["caption"] = posts["caption"].fillna("")
    posts = posts.sort_values(["page", "post_date", "Post_ID"]).reset_index(drop=True)
    posts["post_key"] = ["P%04d" % i for i in range(1, len(posts) + 1)]
    A = A.merge(posts[["Post_ID", "post_key"]], on="Post_ID")

    pairs = A[["pair_id", "post_key", "Post_ID", "Comment_ID", "PageName", "page_bloc", "hashed_user", "user_bloc", "cross",
               "Data", "n_words", "long_band", "truncated", "dup_cluster", "dup_cluster_size"]].rename(
        columns={"Data": "comment", "PageName": "page"})
    pairs.insert(4, "comment_date", A["dt"].dt.strftime("%Y-%m-%d %H:%M"))
    pairs.to_csv(path_join(OUT, "pairs.csv"), index=False, encoding="utf-8-sig")
    posts[["post_key", "Post_ID", "page", "page_bloc", "post_date", "n_comments", "n_in", "n_cross", "media_only", "cap_words", "caption"]] \
        .to_csv(path_join(OUT, "posts.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(funnel, columns=["step", "N"]).to_csv(path_join(OUT, "funnel.csv"), index=False, encoding="utf-8-sig")

    write_label_file(posts)

    nh_examples = int((non_heb["Data"].str.count(r"[A-Za-z]") > 0).sum())
    nh_ar = int(non_heb["Data"].str.contains(r"[\u0600-\u06FF]", regex=True).sum())
    log = ["# Build log: analysis table", "",
           "- Script: build_pairs.py; mapping %s; placement %d/%d with at least %d pre-window comments on mapped pages." % (VARIANT, HI * 100, LO * 100, MIN_COMMENTS),
           "- Non-Hebrew rule: a comment is excluded if it contains no Hebrew letter (U+05D0 to U+05EA).", "",
           "| Step | N |", "|---|---|"] + ["| %s | %s |" % (s, f"{n:,}") for s, n in funnel] + [
           "", "Check before the language filter: %s posts with both types, %s comments (Methods: 1,183 posts, 198,220 comments)." % (f"{pre_lang_posts:,}", f"{pre_lang_comments:,}"),
           "", "Excluded as non-Hebrew: %s comments by placed commenters on mapped pages; %s contain Latin letters, %s contain Arabic letters, the rest have neither (emoji, numbers, symbols)." % (f"{len(non_heb):,}", f"{nh_examples:,}", f"{nh_ar:,}"),
           "", "Pairs: %s; in-bloc %s, cross-bloc %s; 10 or more words %s; truncated %s; posts without a caption row in the posts file: %d; media-only captions: %d." % (
               f"{len(pairs):,}", f"{int((pairs['cross'] == 0).sum()):,}", f"{int(pairs['cross'].sum()):,}", f"{int(pairs['long_band'].sum()):,}",
               f"{int(pairs['truncated'].sum()):,}", missing_cap, int(posts['media_only'].sum()))]
    open(path_join(OUT, "build_log.md"), "w", encoding="utf-8").write("\n".join(log) + "\n")
    print("\n".join(log))


def write_label_file(posts):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "captions"
    ws.sheet_view.rightToLeft = True
    cols = ["post_key", "page", "post_date", "cap_words", "caption", "post_type", "other_note", "contains_claim", "claims", "unsure", "note"]
    ws.append(cols)
    for r in posts.itertuples():
        ws.append([r.post_key, r.page, r.post_date, int(r.cap_words), r.caption if r.media_only == 0 else "[אין טקסט]", None, None, None, None, None, None])
    widths = {"A": 9, "B": 18, "C": 11, "D": 8, "E": 90, "F": 14, "G": 16, "H": 12, "I": 60, "J": 8, "K": 30}
    for c, w in widths.items():
        ws.column_dimensions[c].width = w
    head = PatternFill("solid", fgColor="DDDDDD")
    fill = PatternFill("solid", fgColor="FFF6D5")
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = head
    n = ws.max_row
    for row in ws.iter_rows(min_row=2, max_row=n):
        row[4].alignment = Alignment(wrap_text=True, vertical="top")
        row[8].alignment = Alignment(wrap_text=True, vertical="top")
        for i in (5, 6, 7, 8, 9, 10):
            row[i].fill = fill
    ws.freeze_panes = "F2"
    dv1 = DataValidation(type="list", formula1='"מדיניות,טקסי,תקיפת יריב,קמפיין,אחר"', allow_blank=True)
    dv2 = DataValidation(type="list", formula1='"כן,לא"', allow_blank=True)
    dv3 = DataValidation(type="list", formula1='"כן"', allow_blank=True)
    for dv, col in ((dv1, "F"), (dv2, "H"), (dv3, "J")):
        ws.add_data_validation(dv)
        dv.add("%s2:%s%d" % (col, col, n))

    g = wb.create_sheet("הוראות")
    g.sheet_view.rightToLeft = True
    g.column_dimensions["A"].width = 120
    lines = [
        "תיוג כיתובים – לפי חלק א בקודבוק v1.1",
        "ממלאים רק את העמודות הצהובות. לא משנים את post_key.",
        "post_type – סוג הכיתוב: מדיניות / טקסי / תקיפת יריב / קמפיין / אחר.",
        "  מדיניות: עמדה, החלטה או הישג במדיניות. תקיפה דרך מהלך מדיני או כלכלי קונקרטי = מדיניות. עמדה במדיניות כדי לשכנע להצביע = מדיניות.",
        "  טקסי: מציין אירוע או רגע (זיכרון, חג, ברכה), בלי עמדה במדיניות.",
        "  תקיפת יריב: מתקפה כללית על כשירות, אמינות או אופי של יריב.",
        "  קמפיין: קריאה להצביע, שידור חי, ניוזלטר, סיסמת בחירות, הצגת המועמד והמפלגה.",
        "  אחר: כל השאר; כותבים מילה או שתיים ב-other_note.",
        "contains_claim – האם יש בכיתוב טענה (אמירה שאפשר להסכים או לא להסכים איתה): כן / לא. כיתוב '[אין טקסט]' = לא.",
        "claims – אם יש טענה: כל טענה במשפט קצר וממוספרת, שורה לכל טענה (Alt+Enter): ט1 ...  ט2 ...  בפוסט טקסי, הטענה היא האירוע, האדם או המסר.",
        "unsure – 'כן' כשמתלבטים; ב-note כותבים על מה ההתלבטות.",
        "שופטים רק לפי הטקסט הגלוי. לא משלימים מתמונה, מסרטון או מידע חיצוני.",
    ]
    for t in lines:
        g.append([t])
    g["A1"].font = Font(bold=True)
    wb.save(path_join(OUT, "captions_to_label.xlsx"))


if __name__ == "__main__":
    main()
