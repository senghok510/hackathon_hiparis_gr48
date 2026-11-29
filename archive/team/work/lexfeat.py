"""Lexicon-based valence/arousal features computed directly from `clean_text`.

English rows use NRC VAD v2.1 (unigrams + multi-word expressions, scores in [-1, 1]).
French rows use the French translations shipped with NRC VAD v1, mapped back to the v2.1
scores of their English source word. Corpus-frequency (SIF) weights down-weight words that
are ubiquitous in parliamentary speech ("honourable", "amendement", ...), which carry lexicon
valence but no emotion in this domain.
"""
import re, math, unicodedata
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

EXT = '/home/nucrow/W/HiParis/Hickathon/work/ext'
FR_SOURCES = {'assemblee', 'senat'}
TOKEN = re.compile(r"[a-zàâäçéèêëîïôöûùüÿœæ]+(?:-[a-zàâäçéèêëîïôöûùüÿœæ]+)*", re.I)
NEG_EN = {'not', 'no', 'never', 'nor', "n't", 'cannot', 'without', 'nothing', 'none', 'neither'}
NEG_FR = {'pas', 'jamais', 'aucun', 'aucune', 'rien', 'ni', 'sans', 'nullement', 'guère'}
SPEAKER_PREFIX = re.compile(r"^\s*(?:(?:Mr|Mrs|Ms|Miss|Dr)\.\s+[A-Z][A-Z'\-]+(?:\s+(?:of|from)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)?\.\s*)")


def load_lexicons():
    v2 = pd.read_csv(f'{EXT}/nrc_v2/NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt', sep='\t', keep_default_na=False)
    v2['term'] = v2.term.str.lower()
    en = {t: (v, a) for t, v, a in zip(v2.term, v2.valence, v2.arousal)}
    uni = {t: s for t, s in en.items() if ' ' not in t}
    mwe = {tuple(t.split()): s for t, s in en.items() if ' ' in t}
    fr_raw = pd.read_csv(f'{EXT}/nrc_v1/NRC-VAD-Lexicon/OneFilePerLanguage/French-NRC-VAD-Lexicon.txt', sep='\t', keep_default_na=False)
    acc = defaultdict(list)
    for e, f, v1v, v1a in zip(fr_raw['English Word'].str.lower(), fr_raw['French Word'].str.lower(), fr_raw.Valence, fr_raw.Arousal):
        s = en.get(e, (2 * v1v - 1, 2 * v1a - 1))
        for w in f.replace("'", ' ').split():  # keep single-word translations; MWE translations add their head words weakly
            if len(f.split()) == 1:
                acc[w].append(s)
    fr = {w: (float(np.mean([s[0] for s in l])), float(np.mean([s[1] for s in l]))) for w, l in acc.items()}
    return uni, mwe, fr


def tokenize(text, source):
    if source == 'us_congress':
        text = SPEAKER_PREFIX.sub('', text)
    text = text.replace('’', "'")
    if source in FR_SOURCES:
        text = re.sub(r"\b([cdjlmnst]|qu|jusqu|lorsqu|puisqu)'", r"\1 ", text, flags=re.I)
    else:
        text = re.sub(r"n't\b", " n't", text, flags=re.I)
    toks = [t.lower() for t in TOKEN.findall(text)]
    if source not in FR_SOURCES and "n't" in text.lower():
        toks = [t for t in toks]  # n't tokens are dropped by TOKEN; negation handled via 'not' variants below
    return toks


def corpus_word_freq(texts_sources):
    """Relative word frequencies per language group from an iterable of (text, source)."""
    cnt = {'fr': Counter(), 'en': Counter()}
    for t, s in texts_sources:
        cnt['fr' if s in FR_SOURCES else 'en'].update(tokenize(t, s))
    return {g: (c, sum(c.values())) for g, c in cnt.items()}


class LexScorer:
    def __init__(self, freqs=None, sif_a=1e-4, polar=0.33):
        self.uni, self.mwe, self.fr = load_lexicons()
        self.freqs, self.sif_a, self.polar = freqs, sif_a, polar

    def weight(self, w, grp):
        if not self.freqs:
            return 1.0
        c, n = self.freqs[grp]
        return self.sif_a / (self.sif_a + c.get(w, 0) / n)

    def features(self, text, source):
        fr = source in FR_SOURCES
        grp = 'fr' if fr else 'en'
        toks = tokenize(text or '', source)
        lex = self.fr if fr else self.uni
        neg = NEG_FR if fr else NEG_EN
        hits = []  # (v, a, weight, negated)
        i, last_neg = 0, -10
        while i < len(toks):
            t = toks[i]
            if t in neg:
                last_neg = i
            s, span = None, 1
            if not fr:
                for L in (3, 2):
                    key = tuple(toks[i:i + L])
                    if len(key) == L and key in self.mwe:
                        s, span = self.mwe[key], L
                        break
            if s is None:
                s = lex.get(t)
                if s is None and not fr and t.endswith('s'):
                    s = lex.get(t[:-1])
            if s is not None:
                hits.append((s[0], s[1], self.weight(t, grp), i - last_neg <= 3))
            i += span
        n = len(toks)
        out = {'lx_ntok': n, 'lx_nhit': len(hits)}
        if not hits:
            return {**out, **{k: np.nan for k in ('lx_v', 'lx_a', 'lx_v_sif', 'lx_a_sif', 'lx_v_polar', 'lx_a_polar', 'lx_absv', 'lx_pos', 'lx_neg', 'lx_hiA', 'lx_v_neg')}}
        v = np.array([h[0] for h in hits]); a = np.array([h[1] for h in hits]); w = np.array([h[2] for h in hits])
        ng = np.array([h[3] for h in hits])
        vneg = np.where(ng, -0.5 * v, v)
        pol = np.abs(v) > self.polar
        hiA = a > self.polar
        out.update({
            'lx_v': v.mean(), 'lx_a': a.mean(),
            'lx_v_sif': (v * w).sum() / w.sum(), 'lx_a_sif': (a * w).sum() / w.sum(),
            'lx_v_neg': (vneg * w).sum() / w.sum(),
            'lx_v_polar': v[pol].mean() if pol.any() else 0.0,
            'lx_a_polar': a[hiA].mean() if hiA.any() else 0.0,
            'lx_absv': (np.abs(v) * w).sum() / w.sum(),
            'lx_pos': (v > self.polar).sum() / max(n, 1), 'lx_neg': (v < -self.polar).sum() / max(n, 1),
            'lx_hiA': hiA.sum() / max(n, 1),
        })
        return out

    def frame(self, df):
        return pd.DataFrame([self.features(t, s) for t, s in zip(df.clean_text.fillna(''), df.source)], index=df.index)


# ---- rule layer: procedural formulas and short interjections ---------------------------------
PROC = re.compile(r"(la parole est à|quel est l'avis|avis (?:très )?(?:favorable|défavorable)|l'amendement|amendements? (?:n[o°]|identiques)|"
                  r"je mets aux voix|je vais mettre aux voix|(?:est|sont) défendus?|la séance est (?:ouverte|levée|suspendue|reprise)|"
                  r"disponible uniquement en vidéo|uniquement disponible en vidéo|rédactionnel|retiré|"
                  r"i yield|yield back|unanimous consent|i reserve the balance|the clerk will|without objection|the question is on|"
                  r"i rise (?:today )?(?:in|to)|i move|i beg to move|the question was put|rollcall|roll call|"
                  r"the amendment|the motion|the bill|the committee|madam speaker|mr\. speaker|mr\. president|"
                  r"point of order|will the (?:hon\.|right hon\.)?\s*(?:gentleman|lady|minister|member) give way|i give way)", re.I)
# Bare verdicts / chair formulas ("Défavorable.", "Sagesse.", "Même avis.", "Order."): low arousal, but they carry an
# evaluation, so unlike PROC they do not force valence to neutral.
VERDICT = re.compile(r"^\s*(?:avis\s+)?(?:très\s+|également\s+)?(?:favorable|défavorable)s?\s*[.!]?\s*$|"
                     r"^\s*(?:sagesse(?: du sénat)?|même avis|retiré|adopté|rejeté)\s*[.!]?\s*$|"
                     r"^\s*order[.!]?(?:\s*order[.!]?)?\s*$|indicated (?:assent|dissent)", re.I)


def rule_features(df):
    t = df.clean_text.fillna('')
    nw = t.str.split().str.len().clip(lower=1)
    proc_hits = t.str.count(PROC)
    return pd.DataFrame({
        'r_proc_density': proc_hits / nw,
        'r_proc_short': ((proc_hits > 0) & (nw <= 25)).astype(float),
        'r_excl': t.str.count('!') / nw,
        'r_quest': t.str.count(r'\?') / nw,
        'r_nwords_log': np.log1p(nw),
        'r_short_excl': ((nw <= 6) & t.str.contains('!')).astype(float),
        'r_upper': t.str.count(r'\b[A-ZÉÈ]{3,}\b') / nw,
        'r_verdict': t.str.contains(VERDICT).astype(float),
    }, index=df.index)
