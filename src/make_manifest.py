"""
Step 1: build manifest.csv, the list of the 1,004 utterances used in the paper.

Usage:
  python make_manifest.py --ravdess path/to/RAVDESS --emodb path/to/EmoDB/wav \
                          [--subesco path/to/SUBESCO] [--kannada-csv kannada_labels.csv] --out manifest.csv

RAVDESS: audio-only speech files, named MM-VV-EE-II-SS-RR-AA.wav
         (modality 03, vocal channel 01 = speech; EE emotion, II intensity, RR repetition, AA actor).
EmoDB:   files named like 03a01Fa.wav (first two digits = speaker, 6th character = emotion).
SUBESCO: Bangla, files named like F_02_MONIKA_S_1_NEUTRAL_5.wav. Surprise is dropped. Take 1 only by default.
Kannada: optional. A CSV with three columns: path, speaker, emotion (one row per retained clip).
         Leave out --kannada-csv to build a RAVDESS + EmoDB manifest (982 utterances).

Writes manifest.csv and selection_check.csv. selection_check.csv lists the utterance counts per corpus and emotion:
it shows which RAVDESS intensity and repetition files were kept, per emotion.
"""
import argparse, os, sys
import pandas as pd

TARGET = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad"]
RAV_EMO = {"01": "Neutral", "03": "Happy", "04": "Sad", "05": "Angry", "06": "Fear", "07": "Disgust"}  # 02 calm, 08 surprised dropped
EMO_EMO = {"W": "Angry", "E": "Disgust", "A": "Fear", "F": "Happy", "N": "Neutral", "T": "Sad"}       # L boredom dropped
SUB_EMO = {"ANGRY": "Angry", "DISGUST": "Disgust", "FEAR": "Fear", "HAPPY": "Happy", "NEUTRAL": "Neutral", "SAD": "Sad"}  # SURPRISE dropped
EXPECTED = {"RAVDESS": 528, "EmoDB": 454, "Kannada": 22, "SUBESCO": 1200}


def take_set(take):
    """'1' -> {1}; '3' means takes 1 to 3 when written as '1-3'; '1,2' -> {1, 2}."""
    if "-" in take:
        a, b = take.split("-"); return set(range(int(a), int(b) + 1))
    return {int(t) for t in take.split(",")}


def subesco(root, take):
    """SUBESCO (Sultana et al., PLoS ONE 2021), files like F_02_MONIKA_S_1_NEUTRAL_5.wav:
    gender, speaker number, speaker name, S, sentence number, emotion, take number.
    take = "1" keeps only the first take of every sentence (no near-duplicate takes across folds).
    take = "all" keeps all five takes."""
    rows = []
    for dp, _, files in os.walk(root):
        for f in files:
            if not f.lower().endswith(".wav"):
                continue
            p = f[:-4].split("_")
            if len(p) < 7 or p[-4] != "S":
                continue
            emo = SUB_EMO.get(p[-2].upper())
            if emo is None or (take != "all" and int(p[-1]) not in take_set(take)):
                continue
            spk = f"SUB_{p[0]}{int(p[1]):02d}"
            rows.append(dict(path=os.path.join(dp, f), corpus="SUBESCO", speaker=spk, emotion=emo,
                             sentence=f"SUB_S{int(p[-3]):02d}", take=int(p[-1]),
                             item=f"{spk}|S{int(p[-3]):02d}|{emo}"))
    if not rows:
        sys.exit(f"No SUBESCO files found under {root}")
    return rows


def ravdess(root, rule):
    rows = []
    for dp, _, files in os.walk(root):
        for f in files:
            if not f.lower().endswith(".wav"):
                continue
            p = f[:-4].split("-")
            if len(p) != 7 or p[0] != "03" or p[1] != "01" or p[2] not in RAV_EMO:
                continue  # keep audio-only speech in the six target emotions
            intensity, statement, repetition, actor = p[3], p[4], p[5], p[6]
            keep = {"rep1": repetition == "01",          # repetition 01, every available intensity
                    "normal": intensity == "01",         # normal intensity, both repetitions
                    "all": True}[rule]
            if keep:
                rows.append(dict(path=os.path.join(dp, f), corpus="RAVDESS", speaker=f"RAV_{actor}",
                                 emotion=RAV_EMO[p[2]], intensity=intensity, statement=statement,
                                 repetition=repetition, take=int(repetition), sentence=f"RAV_S{statement}",
                                 item=f"RAV_{actor}|S{statement}|{RAV_EMO[p[2]]}|I{intensity}"))
    return rows


def emodb(root):
    rows = []
    for dp, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(".wav") and len(f) >= 7 and f[5] in EMO_EMO:
                rows.append(dict(path=os.path.join(dp, f), corpus="EmoDB", speaker=f"EMO_{f[:2]}",
                                 emotion=EMO_EMO[f[5]], sentence=f"EMO_{f[2:5]}", take=1,
                                 item=f"EMO_{f[:2]}|{f[2:5]}|{EMO_EMO[f[5]]}"))   # versions a, b, c of one text share an item
    return rows


def kannada(csv):
    k = pd.read_csv(csv)
    missing = {"path", "speaker", "emotion"} - set(k.columns)
    if missing:
        sys.exit(f"Kannada CSV is missing columns: {missing}")
    k["emotion"] = k.emotion.str.strip().str.capitalize()
    bad = set(k.emotion) - set(TARGET)
    if bad:
        sys.exit(f"Kannada CSV has unknown emotions: {bad}. Use {TARGET}")
    base = os.path.dirname(os.path.abspath(csv))
    k["path"] = k.path.map(lambda p: p if os.path.isabs(p) else os.path.join(base, p))
    k["corpus"] = "Kannada"
    k["sentence"] = "KAN_" + k.get("sentence", pd.Series(range(len(k)))).astype(str)
    k["take"] = 1
    k["item"] = k.path
    return k[["path", "corpus", "speaker", "emotion", "sentence", "take", "item"]].to_dict("records")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ravdess", required=True)
    ap.add_argument("--emodb", required=True)
    ap.add_argument("--kannada-csv", default=None)
    ap.add_argument("--subesco", default=None, help="folder with the SUBESCO wav files")
    ap.add_argument("--subesco-take", default="1", help='"1" (default, 1,200 utterances), "1-2", "1-3", or "all" (6,000)')
    ap.add_argument("--ravdess-rule", default="rep1", choices=["rep1", "normal", "all"])
    ap.add_argument("--out", default="manifest.csv")
    a = ap.parse_args()

    rows = ravdess(a.ravdess, a.ravdess_rule) + emodb(a.emodb)
    if a.kannada_csv:
        rows += kannada(a.kannada_csv)
    if a.subesco:
        rows += subesco(a.subesco, a.subesco_take)
    EXPECTED["SUBESCO"] = 1200 * (5 if a.subesco_take == "all" else len(take_set(a.subesco_take)))
    print("Corpora:", ", ".join(c for c, on in [("RAVDESS", 1), ("EmoDB", 1), ("Kannada", a.kannada_csv), ("SUBESCO", a.subesco)] if on))
    df = pd.DataFrame(rows).sort_values("path", kind="stable").reset_index(drop=True)   # fixed order, so folds do not depend on directory listing order
    missing = [p for p in df.path if not os.path.exists(p)]
    if missing:
        sys.exit(f"{len(missing)} files not found, first: {missing[0]}")
    df[["path", "corpus", "speaker", "emotion", "sentence", "take", "item"]].to_csv(a.out, index=False)

    check = pd.crosstab(df.corpus, df.emotion, margins=True, margins_name="Total")
    print("\nUtterances per corpus and emotion :\n", check)
    rav = df[df.corpus == "RAVDESS"]
    if len(rav):
        sel = rav.groupby(["emotion", "intensity", "repetition"]).size().reset_index(name="files")
        sel.to_csv(os.path.join(os.path.dirname(os.path.abspath(a.out)), "selection_check.csv"), index=False)
        print("\nRAVDESS files kept per actor:", (rav.groupby("speaker").size()).unique())
    for c, n in EXPECTED.items():
        if (c == "Kannada" and not a.kannada_csv) or (c == "SUBESCO" and not a.subesco):
            continue
        got = int((df.corpus == c).sum())
        print(f"{c}: {got} utterances, {df[df.corpus == c].speaker.nunique()} speakers"
              + ("" if got == n else f"   <-- expected {n}, check the selection rule"))
    print(f"Recording items (all takes of one speaker, sentence and emotion): {df['item'].nunique()}, "
          f"sentences: {df.sentence.nunique()}")
    print(f"\nWrote {a.out} with {len(df)} rows")


if __name__ == "__main__":
    main()
