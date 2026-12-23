#!/usr/bin/env python3
"""Build `src/main/assets/dictionaries/word_case_de.txt`: the list words written with a capital
in the middle of a German sentence (nouns, names, initialisms). Read by `WordCase.kt`.

The list itself stays lowercase (every lookup is lowercase); this table only says how a word is shown.

Evidence per list word:
  - hunspell de_DE_frami: accepted only Capitalised, or in both cases;
  - how often the word is capitalised in running text (never sentence-initial, after punctuation
    or in headings): UD German-GSD and UD German-HDT *train* files, and 90% of Tatoeba German.
A word valid in both cases is listed only when it is a noun and capitalised in >= 85% of its uses,
in the pooled corpora AND in Tatoeba alone (news text says `Weg`, everyday text says `bin weg`).

Inputs, in --data (not in the repo; about 250 MB):
  de_gsd-ud-{train,dev,test}.conllu         github.com/UniversalDependencies/UD_German-GSD
  de_hdt-ud-train-{a-1,a-2,b-1,b-2}.conllu, de_hdt-ud-test.conllu       .../UD_German-HDT
  deu_sentences.tsv.bz2                     downloads.tatoeba.org/exports/per_language/deu/
  de_DE_frami.aff, de_DE_frami.dic          github.com/LibreOffice/dictionaries/tree/master/de

    python3 scripts/build_word_case.py --data DIR            # report on held-out text only
    python3 scripts/build_word_case.py --data DIR --write    # and write the asset
"""
import argparse
import bz2
import collections
import hashlib
import json
import re
import struct
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "src/main/assets/dictionaries"
GSD_WEIGHT = 5            # GSD is a tenth of HDT's size but the broader text (reviews, web, wiki)
BOTH_MIN = 0.85           # capitalised share a word valid in both cases needs
CAP_ONLY_MIN = 0.5        # ... and one hunspell knows only Capitalised
TRAIN = ["de_gsd-ud-train.conllu"] + [f"de_hdt-ud-train-{p}.conllu" for p in ("a-1", "a-2", "b-1", "b-2")]
HELDOUT = {"gsd-test": "de_gsd-ud-test.conllu", "hdt-test": "de_hdt-ud-test.conllu"}
# After any of these a capital may only mark a new sentence.
OPENERS = set(".!?:;…\"„“”‚‘'»«›‹()[]-–—/*•|")
# Closed-class words: the capital is the polite form or a citation. `ss`/`sa` are not worth
# their initialisms; `grad`, `hi`, `jo`, `laden`, `top` are lowercase in chat, which no corpus here covers.
NEVER = set("""ich du er sie es wir ihr mich dich ihn uns euch mir dir ihm ihnen sich mein dein sein
unser euer meine deine seine ihre ihren ihrem ihrer ihres unsere eure der die das den dem des dessen
deren denen ein eine einen einem einer eines ss sa grad hi jo laden top""".split())
TOKEN = re.compile(r"\w+(?:['’-]\w+)*|[^\w\s]")


def lexicon() -> list:
    b = (ASSETS / "de_enhanced.bin").read_bytes()
    n, p = struct.unpack_from("<II", b, 12)
    out = []
    for _ in range(n):
        size = struct.unpack_from("<H", b, p)[0]
        out.append(b[p + 2:p + 2 + size].decode("utf-8"))
        p += size + 3
    return out


def conllu(path):
    """(surface, upos) lists per sentence; a contraction (`im`) counts as its surface form."""
    toks, skip = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line == "\n":
                if toks:
                    yield toks
                toks, skip = [], 0
                continue
            if line[0] == "#":
                continue
            c = line.split("\t", 5)
            if "-" in c[0]:
                skip = int(c[0].split("-")[1])
                toks.append((c[1], ""))
            elif "." not in c[0] and int(c[0]) > skip:
                toks.append((c[1], c[3]))
    if toks:
        yield toks


def running(toks):
    """The tokens whose capital can only come from the word itself."""
    words = [t for t, _ in toks if t[0].isalpha()]
    if len(words) < 4 or sum(w[0].isupper() for w in words) > 0.7 * len(words):
        return
    for (prev, _), (t, pos) in zip(toks, toks[1:]):
        if prev not in OPENERS and t.isalpha():
            yield t, pos


def count_conllu(path):
    forms, pos_of = collections.Counter(), collections.Counter()
    for toks in conllu(path):
        for t, pos in running(toks):
            forms[t] += 1
            if t[0].isupper():
                pos_of[t.lower(), pos] += 1
    return forms, pos_of


def count_tatoeba(path):
    forms, held = collections.Counter(), []
    with bz2.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            text = line.rstrip("\n").split("\t")[-1]
            toks = [(t, "") for t in TOKEN.findall(text)]
            out = [t for t, _ in running(toks)]
            if int(hashlib.sha1(text.encode()).hexdigest()[:8], 16) < 0.1 * 0xFFFFFFFF:
                held += out
            else:
                forms.update(out)
    return forms, held


def hunspell_accepts(data, spellings):
    proc = subprocess.run(["hunspell", "-i", "UTF-8", "-d", str(data / "de_DE_frami"), "-l"],
                          input="\n".join(spellings) + "\n", capture_output=True, text=True, check=True)
    return set(spellings) - set(proc.stdout.split())


def capital(w):
    return w[0].upper() + w[1:]


def build(words, corpora, tatoeba, pos_of, lower_ok, cap_ok, foreign, contractions):
    forms = collections.defaultdict(collections.Counter)
    for counts, weight in corpora:
        for t, n in counts.items():
            forms[t.lower()][t] += n * weight
    tags = collections.defaultdict(dict)
    for (w, p), n in pos_of.items():
        tags[w][p] = n
    share = lambda up, n: up / n if n else 0.0  # noqa: E731
    table = {}
    for w in words:
        if len(w) < 2 or not w.isalpha() or w in NEVER or w in contractions:
            continue
        c = forms.get(w, {})
        n = sum(c.values())
        up = n - c.get(w, 0)
        t_low = tatoeba.get(w, 0)
        t_all = t_low + sum(k for t, k in ((t, tatoeba.get(t, 0)) for t in c) if t != w)
        pos = tags.get(w, {})
        noun, tagged = pos.get("NOUN", 0), sum(pos.values())
        if w in cap_ok and w not in lower_ok:
            ok = (n < 5 or share(up, n) >= CAP_ONLY_MIN) and (t_all < 10 or share(t_all - t_low, t_all) >= CAP_ONLY_MIN)
        elif w in cap_ok:
            ok = (n >= 5 and share(up, n) >= BOTH_MIN and (t_all < 5 or share(t_all - t_low, t_all) >= BOTH_MIN)
                  and noun > 0 and share(noun, tagged) >= 0.5)
        elif w in lower_ok or w in foreign:
            ok = False
        else:  # unknown to hunspell: names and initialisms, by usage alone
            ok = n >= 20 and share(up, n) >= 0.9 and (tagged == 0 or share(tagged - noun - pos.get("PROPN", 0), tagged) < 0.5)
        if not ok:
            continue
        best = max((t for t in c if t != w), key=lambda t: (c[t], t), default=None)
        dominant = best and c[best] >= 20 and share(c[best], n) >= 0.8
        table[w] = best if dominant else capital(w)     # USA, GmbH, iPhone
    return table


def report(name, tokens, words, table):
    known = set(words)
    up = up_ok = low = low_bad = 0
    for t in tokens:
        w = t.lower()
        if w not in known:
            continue
        shown = table.get(w, w)
        if t == w:
            low += 1
            low_bad += shown != t
        else:
            up += 1
            up_ok += shown == t
    print(f"{name}: capitalised words right {up_ok}/{up} ({up_ok / up:.1%}), lowercase words wrongly "
          f"capitalised {low_bad}/{low} ({low_bad / low:.2%}), all {low / (low + up):.1%} -> "
          f"{(low - low_bad + up_ok) / (low + up):.1%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    words = lexicon()
    contractions = set(json.loads((ASSETS / "contractions_de.json").read_text(encoding="utf-8")))
    foreign = {ln.split("\t")[0] for ln in (ASSETS / "word_origins_de.tsv").read_text(encoding="utf-8").splitlines()
               if "\t" in ln and not ln.startswith("#")}
    caps = {capital(w): w for w in words}
    with ProcessPoolExecutor(4) as pool:
        tat = pool.submit(count_tatoeba, args.data / "deu_sentences.tsv.bz2")
        low_f = pool.submit(hunspell_accepts, args.data, words)
        cap_f = pool.submit(hunspell_accepts, args.data, list(caps))
        counted = list(pool.map(count_conllu, [args.data / f for f in TRAIN]))
        tatoeba, held = tat.result()
        lower_ok, cap_ok = low_f.result(), {caps[c] for c in cap_f.result()}
    corpora = [(c, GSD_WEIGHT if i == 0 else 1) for i, (c, _) in enumerate(counted)] + [(tatoeba, 1)]
    pos_of = sum((p for _, p in counted), collections.Counter())
    table = build(words, corpora, tatoeba, pos_of, lower_ok, cap_ok, foreign, contractions)
    print(f"{len(table)} of {len(words)} words")
    for name, f in HELDOUT.items():
        report(name, [t for s in conllu(args.data / f) for t, _ in running(s)], words, table)
    report("tatoeba-heldout", held, words, table)
    if args.write:
        out = ASSETS / "word_case_de.txt"
        head = ("# Words of the de list written with a capital mid-sentence (nouns, names, initialisms), one written\n"
                "# form per line; the list itself is lowercase. Words common in both cases are left out.\n"
                "# Generated by scripts/build_word_case.py. Read by WordCase.kt.\n")
        out.write_text(head + "".join(table[w] + "\n" for w in sorted(table)), encoding="utf-8")
        print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
