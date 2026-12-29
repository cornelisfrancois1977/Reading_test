"""
Review Agent v1.0: relecture post-publication d'articles (modèle JVIR) avec apprentissage.
Même architecture que growth_agent.py: état JSON persistant, Gemini en sortie structurée,
bandit contextuel (Ridge par posture + exploration), signal appris sur l'écart observé, selftest, DRY_RUN.

Usage:
    python review_agent.py              # cycle normal: apprend de final/, relit articles/inbox/, met à jour stats.md
    python review_agent.py --stats      # affiche et écrit les statistiques seulement
    python review_agent.py --selftest   # tests internes (sans réseau)

Dossiers (le nom de fichier sans extension relie les trois):
    articles/inbox/<nom>.pdf|.docx PDF ou Word (.docx) à relire (supprimé après le rapport, sauf KEEP_PDF=1)
    reports/<nom>_review.txt       brouillon écrit par l'agent
    final/<nom>.txt                VOTRE relecture finale; première ligne optionnelle "DECISION: major"
    state/agent_state.json         mémoire de l'agent

Variables d'environnement:
    GEMINI_API_KEY                 (clé gratuite, aistudio.google.com)
    GEMINI_MODEL                   (défaut gemini-3.5-flash; s'il est indisponible ou si GEMINI_MODEL=auto,
                                    auto-détection du dernier Flash comme dans le bot)
    GEMINI_FALLBACK_MODEL
    CROSSREF_MAILTO                (optionnel, accès Crossref plus rapide)
    EMAIL_SENDER, EMAIL_PASSWORD, EMAIL_RECIPIENT   (optionnels, comme le bot: envoie chaque brouillon par Gmail)
    DRY_RUN=1                      (calcule et affiche, n'écrit rien, ne supprime rien)
    KEEP_PDF=1                     (ne supprime pas le PDF après le rapport)

Apprentissage, trois mécanismes:
    1. Postures de sévérité (LENIENT, BALANCED, STRICT) choisies par un bandit contextuel. Récompense = accord
       entre la recommandation de la posture et VOTRE décision. Contrefactuel exact: chaque relecture finale
       met à jour les trois postures.
    2. Biais par section: écart moyen entre votre sévérité et celle de l'agent (rétréci selon l'effectif),
       appliqué à la décision.
    3. Style: vos deux dernières relectures finales servent d'exemples de ton et de structure dans le prompt.
Le bandit ne quitte BALANCED qu'après BANDIT_MIN_EPISODES relectures finales. L'agent propose, vous décidez.
"""
import os
import sys
import re
import json
import time
import difflib
import imaplib
import email
from email.header import decode_header
import smtplib
import tempfile
import traceback
import hashlib
from datetime import datetime
from pathlib import Path
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from pypdf import PdfReader
try:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph
except ImportError:
    Document = None
from sklearn.linear_model import Ridge
from pydantic import BaseModel, Field
try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

# ==========================================
# 0. CONFIGURATION
# ==========================================
STATE_FILE = os.environ.get("STATE_FILE", "state/agent_state.json")
INBOX_DIR, REPORT_DIR, FINAL_DIR = "articles/inbox", "reports", "final"
STATS_FILE = "stats.md"
DRY_RUN = os.environ.get("DRY_RUN", "0") == "1"
KEEP_PDF = os.environ.get("KEEP_PDF", "0") == "1"
GEMINI_ENABLED = os.environ.get("GEMINI_ENABLED", "1") != "0"
GEMINI_MODEL = os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash"
MAILTO = os.environ.get("CROSSREF_MAILTO", "")
DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>]+", re.I)

DECISIONS = ["accept", "minor", "major", "reject"]
DECISION_LABEL = {"accept": "accept", "minor": "minor revision", "major": "major revision", "reject": "reject"}
SECTIONS = ["general", "title", "abstract", "introduction", "methods", "results",
            "discussion", "references", "figures", "tables"]
DISPLAY = {"general": "General impressions", "title": "Title", "abstract": "Abstract",
           "introduction": "Introduction", "methods": "Materials and Methods", "results": "Results",
           "discussion": "Discussion", "references": "References", "figures": "Figures", "tables": "Tables"}
SECTION_W = {"general": 1.0, "title": 0.5, "abstract": 1.0, "introduction": 1.0, "methods": 2.0, "results": 2.0,
             "discussion": 1.5, "references": 0.5, "figures": 0.5, "tables": 0.5}

# Seuils (accept < c0 <= minor < c1 <= major < c2 <= reject) sur la sévérité moyenne pondérée (0 à 3).
# Ce sont des a priori: le bandit apprend laquelle de ces trois postures colle à vos décisions.
ARMS = {"LENIENT": (1.0, 1.6, 2.3), "BALANCED": (0.8, 1.4, 2.1), "STRICT": (0.6, 1.1, 1.8)}
BANDIT_MIN_EPISODES = 10
BANDIT_RIDGE_ALPHA = 1.0
BANDIT_SWITCH_MARGIN = 0.05
BIAS_WINDOW, BIAS_SHRINK = 30, 5.0
EXEMPLARS_N, EXEMPLAR_CHARS = 2, 4500
MEMORY_MAX, LOG_MAX = 600, 500


# ==========================================
# 1. GEMINI (même mécanique que le bot: auto-modèle, retry, repli)
# ==========================================
_gemini_client = None
_resolved_gemini_model = None
_gemini_model_candidates = []


def get_gemini_client():
    global _gemini_client
    if not GEMINI_ENABLED or genai is None:
        return None
    if _gemini_client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            return None
        _gemini_client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=90_000)  # 90 secondes max par requête
        )
    return _gemini_client

def get_gemini_model(client):
    """Modèle préféré (GEMINI_MODEL, par défaut gemini-3.5-flash) s'il existe; sinon auto-détection du dernier Flash
    comme dans le bot. L'auto-détection remplit aussi la liste de secours utilisée en cas de 503/429."""
    global _resolved_gemini_model, _gemini_model_candidates
    if _resolved_gemini_model:
        return _resolved_gemini_model
    preferred = GEMINI_MODEL if GEMINI_MODEL and GEMINI_MODEL != "auto" else None
    if preferred:
        try:
            client.models.get(model=preferred)
            _resolved_gemini_model = preferred
        except Exception as e:
            print(f"[GEMINI] {preferred} indisponible ({e}), auto-détection.")
    try:
        excluded = ("audio", "tts", "image", "vision", "exp", "preview", "8b", "custom", "cyber", "live")
        retired = re.compile(r"(?<![\d.])(?:1\.0|1\.5|2\.0|2\.5)(?![\d])")
        candidates = []
        for m in client.models.list():
            name = (getattr(m, "name", "") or "").replace("models/", "")
            methods = getattr(m, "supported_generation_methods", None) or getattr(m, "supported_actions", None) or []
            if ("flash" in name.lower() and not any(x in name.lower() for x in excluded)
                    and not retired.search(name.lower())):
                if not methods or "generateContent" in methods:
                    candidates.append(name)
        if candidates:
            def version_key(n):
                nums = [int(x) for x in re.findall(r"\d+", n)]
                return (0 if "lite" in n.lower() else 1, tuple(nums) if nums else (0,))
            candidates.sort(key=version_key, reverse=True)
            _gemini_model_candidates = candidates
            if not _resolved_gemini_model:
                _resolved_gemini_model = candidates[0]
    except Exception as e:
        print(f"[GEMINI] Auto-détection modèle échouée ({e}), repli par défaut.")
    if not _resolved_gemini_model:
        _resolved_gemini_model = os.environ.get("GEMINI_FALLBACK_MODEL") or "gemini-3.8-flash"
    print(f"[GEMINI] Modèle retenu : {_resolved_gemini_model}")
    return _resolved_gemini_model

def gemini_generate(client, contents, config=None):
    primary = get_gemini_model(client)
    fallback = os.environ.get("GEMINI_FALLBACK_MODEL") or "gemini-3.5-flash"
    models_to_try = list(dict.fromkeys([primary] + _gemini_model_candidates + [fallback]))
    print(f"[GEMINI] Chaîne de modèles : {models_to_try}", flush=True)
    last_err = None
    for m_name in models_to_try:
        try:
            print(f"[GEMINI] Appel à {m_name}...", flush=True)
            return client.models.generate_content(model=m_name, contents=contents, config=config)
        except Exception as e:
            last_err = e
            print(f"[GEMINI] Échec sur {m_name} : {str(e)[:160]}", flush=True)
    raise last_err if last_err else RuntimeError("Gemini: aucun modèle essayé.")

def _provider_structured(provider, prompt, schema, temperature=0.2, task="reasoning"):
    import llm_router
    data = llm_router.generate_json(
        prompt,
        task=task,
        temperature=temperature,
        timeout=90 if task == "reasoning" else 45,
        schema=schema.model_json_schema(),
        provider_order=[provider],
    )
    if data is not None:
        return schema.model_validate(data)
    return None


def gemini_structured(prompt, schema, temperature=0.0, task="reasoning"):
    # Primary: cross-provider zero-wait routing (Gemini 3.5+ / Groq / OpenRouter :free)
    try:
        import llm_router
        data = llm_router.generate_json(
            prompt,
            task=task,
            temperature=temperature,
            timeout=90 if task == "reasoning" else 45,
            schema=schema.model_json_schema(),
        )
        if data is not None:
            return schema.model_validate(data)
    except Exception as e:
        print(f"[LLM_ROUTER] fallback Gemini SDK ({str(e)[:140]})", flush=True)
    client = get_gemini_client()
    if client is None:
        raise RuntimeError("Aucun provider LLM disponible (GEMINI/GROQ/OPENROUTER).")
    resp = gemini_generate(client, contents=prompt, config=types.GenerateContentConfig(
        response_mime_type="application/json", response_schema=schema, temperature=temperature))
    return schema.model_validate_json(resp.text)


def committee_review(prompt):
    """Run all 3 AI providers independently (Gemini, Groq, OpenRouter), average section severities,
    and synthesize one clean ESL review with zero dashes, zero bullets, and zero verbiage."""
    providers = ("gemini", "groq", "openrouter")
    results = []
    for prov in providers:
        try:
            rv = _provider_structured(prov, prompt, ArticleReview, temperature=0.1, task="reasoning")
            if rv is not None and rv.sections:
                results.append((prov, rv))
                print(f"[3-AI] {prov}: OK ({len(rv.sections)} sections)", flush=True)
            else:
                print(f"[3-AI] {prov}: no output", flush=True)
        except Exception as e:
            print(f"[3-AI] {prov}: failed ({str(e)[:120]})", flush=True)

    if not results:
        print("[3-AI] fallback to single routed call", flush=True)
        return gemini_structured(prompt, ArticleReview, temperature=0.1, task="reasoning"), []

    used = [p for p, _ in results]
    if len(results) == 1:
        return results[0][1], used

    # Average severity across responding providers
    avg_sev = {}
    notes_by_sec = {s: [] for s in SECTIONS}
    for prov, rv in results:
        seen = {}
        for sec in rv.sections:
            if sec.section in SECTIONS and sec.section not in seen:
                seen[sec.section] = sec
                notes_by_sec[sec.section].append(f"[{prov}] sev {sec.severity}: {sec.text}")
        for s, sec in seen.items():
            avg_sev.setdefault(s, []).append(float(np.clip(sec.severity, 0, 3)))

    synth_block = []
    for s in SECTIONS:
        if notes_by_sec[s]:
            mean_s = int(round(float(np.mean(avg_sev[s]))))
            synth_block.append(f"{s} (mean severity {mean_s}): " + " | ".join(notes_by_sec[s]))

    synth_prompt = (
        "Combine these draft reviews from multiple AI reviewers into one final review.\n"
        "Keep only verified criticisms and keep the consensus severity for each section.\n"
        "Use simple, clear ESL English. Short direct sentences. Common words only.\n"
        "NO verbiage, NO filler, NO dashes of any kind, NO hyphens used as punctuation, "
        "NO bullet points, NO numbered lists, NO markdown, NO bold.\n"
        "Write one short paragraph per section, maximum 70 words.\n"
        "Refer to the authors or the article, never you.\n"
        "Keep page citations like (p. 4) or (section 4).\n\n"
        "DRAFTS:\n" + "\n".join(synth_block)
    )
    try:
        merged = gemini_structured(synth_prompt, ArticleReview, temperature=0.0, task="reasoning")
        if merged and merged.sections:
            # Force consensus rounded mean severity so single outlier cannot skew decision
            out_secs = []
            for sec in merged.sections:
                if sec.section in avg_sev and avg_sev[sec.section]:
                    sec.severity = int(round(float(np.mean(avg_sev[sec.section]))))
                out_secs.append(sec)
            merged.sections = out_secs
            merged.study_type = results[0][1].study_type or merged.study_type
            return merged, used
    except Exception as e:
        print(f"[3-AI] synthesis fallback to first provider ({str(e)[:120]})", flush=True)
    return results[0][1], used


class SectionReview(BaseModel):
    section: str = Field(description="One of: " + ", ".join(SECTIONS))
    severity: int = Field(description="0 no issue, 1 minor issues, 2 moderate issues that lower confidence, "
                                      "3 major flaws affecting validity")
    text: str = Field(description="One short paragraph, at most 80 words, plain prose, page numbers in parentheses")


class ArticleReview(BaseModel):
    study_type: str = Field(description="Short label, e.g. retrospective cohort, randomized trial, case series, "
                                        "technical note, narrative review")
    sections: list[SectionReview]


class FinalSection(BaseModel):
    section: str = Field(description="One of: " + ", ".join(SECTIONS))
    severity: int = Field(description="How critical the reviewer is of this section: 0 not criticized or not "
                                      "mentioned, 1 minor, 2 moderate, 3 major")


class FinalAssessment(BaseModel):
    decision: str = Field(description="The reviewer's overall recommendation: accept, minor, major or reject")
    sections: list[FinalSection]


REVIEW_PROMPT = """You are an experienced interventional radiology researcher writing a critical post-publication review of a PUBLISHED article, following the JVIR reviewer template. The article text is below with markers like [Page 3] (or [Section 3] when the file carries no page information).

Return, for each of these sections, a severity and a short paragraph: general, title, abstract, introduction, methods, results, discussion, references, figures, tables.

What to assess:
general: merit, originality, significance, interest to readership.
title: concise, reflects content.
abstract: stands alone, hypothesis based purpose, design and demographics, data dense results, conclusion not overstated.
introduction: rationale, purpose, referenced background, nothing too basic, nothing that belongs in the Discussion.
methods: IRB statement, reporting guideline, registration if a trial, eligibility, intervention detail, outcome definitions, statistical methods, reproducibility.
results: match with announced endpoints, internal consistency of numbers, order, statistics, significant digits, confidence intervals, P values.
discussion: opens with key findings, comparison with literature, nothing new introduced, limitations in the penultimate paragraph, conclusion justified by the data.
references: timely, comprehensive, current, support the claims made.
figures and tables: quality, annotation, concordance with the text, sufficient number.

Severity is your honest judgment of how much each section limits the validity or the usefulness of the article. Do not inflate or deflate.

Style rules for every paragraph, strictly enforced:
Write in simple, clear ESL English. Use short sentences and common words.
Maximum 70 words per paragraph. No verbiage, no filler, no extra words.
No bullet points, no numbered lists, no dashes of any kind (no em dash, no en dash, no hyphen), no markdown, no bold.
Refer to "the authors" or "the article", never "you".
Cite the marker number for every specific criticism, for example (p. 4) for [Page 4] or (section 4) for [Section 4].
Neutral, direct tone. State the problem and the fix in plain words.
No generic praise, no summary of the article, no hedging.
Never use these words or phrases: delve, notably, it is worth noting, comprehensive, robust, underscores, highlights the importance, valuable insights, in conclusion, overall, landscape, crucial, pivotal, furthermore, moreover.
Only criticize what you can verify in the text. If a section cannot be assessed, say so in a few words and give severity 0.
{examples}
ARTICLE:
{text}
"""

FINAL_PROMPT = """Below is a reviewer's final review of a published article. Return the reviewer's overall recommendation (accept, minor, major or reject) and, for each of these sections, how critical the reviewer is: {sections}. Severity 0 means not criticized or not mentioned, 1 minor, 2 moderate, 3 major. Judge only from the review text.

REVIEW:
{text}
"""


def llm_review(prompt):
    return gemini_structured(prompt, ArticleReview, temperature=0.2, task="reasoning")


def llm_final(text):
    return gemini_structured(FINAL_PROMPT.format(sections=", ".join(SECTIONS), text=text), FinalAssessment, task="basic")


# ==========================================
# 2. TEXTE, RÉFÉRENCES
# ==========================================
def read_pdf(path):
    reader = PdfReader(path)
    marked, plain = [], []
    for i, page in enumerate(reader.pages, start=1):
        t = page.extract_text() or ""
        marked.append(f"[Page {i}]\n{t}")
        plain.append(t)
    return "\n\n".join(marked), "\n".join(plain)


def read_docx(path):
    """Texte d'un .docx (paragraphes et tableaux, dans l'ordre). Les pages viennent des sauts de page que Word
    enregistre (approximatif); sans eux, le texte est découpé en blocs d'environ 450 mots, marqués [Section n]."""
    if Document is None:
        raise RuntimeError("python-docx non installé (pip install python-docx).")
    doc = Document(path)
    use_lr = "lastRenderedPageBreak" in doc.element.xml

    def breaks(el):
        x = el.xml
        return x.count("lastRenderedPageBreak") if use_lr else x.count('w:type="page"')

    items, page = [], 1
    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            text = Paragraph(child, doc).text.strip()
        elif tag == "tbl":
            rows = []
            for row in Table(child, doc).rows:
                cells = []
                for c in row.cells:
                    t = c.text.strip()
                    if not cells or t != cells[-1]:   # cellules fusionnées: une seule fois
                        cells.append(t)
                rows.append(" | ".join(cells))
            text = "\n".join(rows)
        else:
            continue
        nb = breaks(child)
        if use_lr:
            page += nb
        if text:
            items.append((page, text))
        if not use_lr:
            page += nb
    plain = "\n".join(t for _, t in items)
    if page > 1:
        label, groups = "Page", items
    else:
        label, groups, words, sec = "Section", [], 0, 1
        for _, t in items:
            groups.append((sec, t))
            words += len(t.split())
            if words >= 450:
                sec, words = sec + 1, 0
    marked, last = [], None
    for g, t in groups:
        if g != last:
            marked.append(f"[{label} {g}]")
            last = g
        marked.append(t)
    return "\n".join(marked), plain


def clean(text):
    text = re.sub(r"\s*[\u2014\u2013\u2012\u2015]\s*", ", ", text)
    text = re.sub(r"(?m)^\s*[-*\u2022\u00b7]+\s+", "", text)
    text = re.sub(r"(?m)^\s*\d+[\.\)]\s+", "", text)
    text = re.sub(r"\s+-\s+", ", ", text)
    text = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", " ", text)
    text = re.sub(r"\*\*|__|`|\*", "", text)
    text = re.sub(r"(?m)^#+\s*", "", text)
    text = re.sub(r"[ \t]+,", ",", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_references(text, by_paragraph=False):
    heads = list(re.finditer(r"(?im)^\s*(references|reference list|bibliography)\s*$", text))
    if not heads:
        return []
    parts = re.split(r"(?m)^\s*\[?(\d{1,3})[\.\]\)]\s+", text[heads[-1].end():])
    refs, expected = [], 1
    for i in range(1, len(parts) - 1, 2):
        n, body = int(parts[i]), " ".join(parts[i + 1].split())
        if n == expected:
            refs.append([n, body])
            expected += 1
        elif refs:
            refs[-1][1] += f" {n}. {body}"
    if by_paragraph and len(refs) < 3:   # Word: numérotation automatique absente du texte, un paragraphe par référence
        lines = [l.strip() for l in text[heads[-1].end():].split("\n") if len(l.strip()) > 20]
        refs = [[i + 1, l] for i, l in enumerate(lines)]
    return refs


def overlap(title, ref):
    words = [w for w in re.findall(r"[a-z0-9]+", title.lower()) if len(w) > 3]
    return sum(w in ref.lower() for w in words) / len(words) if words else 0.0


def crossref(url, params=None):
    params = dict(params or {})
    if MAILTO:
        params["mailto"] = MAILTO
    try:
        r = requests.get(url, params=params, timeout=8)
        if r.status_code == 200:
            return r.json().get("message")
    except requests.RequestException:
        pass
    return None


def check_reference(n, ref):
    m = DOI_RE.search(ref)
    if m:
        doi = m.group(0).rstrip(".,;)")
        item = crossref(f"https://api.crossref.org/works/{doi}")
        if item is None:
            return f"Reference {n}: DOI {doi} was not found in Crossref."
    else:
        items = (crossref("https://api.crossref.org/works",
                          {"query.bibliographic": ref[:300], "rows": 1}) or {}).get("items", [])
        item = items[0] if items else None
        if item is None:
            return f"Reference {n}: no matching record found, verify manually."
    title = (item.get("title") or [""])[0]
    problems = []
    if overlap(title, ref) < 0.6:
        problems.append(f"the matched record is titled \"{title[:90]}\", which does not fit the citation")
    for upd in item.get("updated-by", []) or []:
        if str(upd.get("type", "")).lower() in ("retraction", "withdrawal", "removal"):
            problems.append("Crossref reports a retraction or withdrawal notice")
    return f"Reference {n}: " + "; ".join(problems) + "." if problems else None


def reference_check(plain, by_paragraph=False):
    refs = split_references(plain, by_paragraph)
    print(f"[CROSSREF] Vérification de {len(refs)} références...", flush=True)
    flags = []
    for idx, (n, ref) in enumerate(refs, 1):
        if idx % 10 == 0 or idx == len(refs):
            print(f"[CROSSREF] {idx}/{len(refs)} traitées...", flush=True)
        msg = check_reference(n, ref)
        if msg:
            flags.append(msg)
        time.sleep(0.2)
    return len(refs), flags

# ==========================================
# 3. ÉTAT
# ==========================================
def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            state = json.load(f)
    else:
        state = {}
    state.setdefault("pending", {})          # relectures écrites, en attente de votre version finale
    state.setdefault("learned", [])          # relectures finales déjà apprises
    state.setdefault("section_log", [])      # sévérités agent (brutes) vs vos sévérités
    state.setdefault("decision_log", [])     # décision agent vs votre décision
    state.setdefault("edit_log", [])         # similarité brouillon/final
    state.setdefault("bandit_memory", [])
    state.setdefault("last_arm", "BALANCED")
    state.setdefault("last_preds", {})
    return state


def save_state(state):
    if DRY_RUN:
        print("[DRY-RUN] État non sauvegardé.")
        return
    state["section_log"] = state["section_log"][-LOG_MAX:]
    state["decision_log"] = state["decision_log"][-LOG_MAX:]
    state["edit_log"] = state["edit_log"][-LOG_MAX:]
    state["bandit_memory"] = state["bandit_memory"][-MEMORY_MAX:]
    os.makedirs(os.path.dirname(STATE_FILE) or ".", exist_ok=True)
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_FILE)


def write_text(path, text):
    if DRY_RUN:
        print(f"[DRY-RUN] Non écrit: {path}")
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")


# ==========================================
# 4. APPRENTISSAGE
# ==========================================
def agreement(a, b):
    d = abs(DECISIONS.index(a) - DECISIONS.index(b))
    return 1.0 if d == 0 else 0.5 if d == 1 else 0.0


def weighted_score(sev):
    return sum(SECTION_W[s] * sev.get(s, 0.0) for s in SECTIONS) / sum(SECTION_W.values())


def decide(score, arm):
    return DECISIONS[sum(score >= c for c in ARMS[arm])]


def section_bias(state):
    """Écart moyen (votre sévérité moins celle de l'agent), rétréci par n/(n+5), borné à +-1."""
    log = state.get("section_log", [])[-BIAS_WINDOW:]
    out = {}
    for s in SECTIONS:
        d = [e["user"][s] - e["agent"][s] for e in log if s in e["user"] and s in e["agent"]]
        n = len(d)
        out[s] = float(np.clip(np.mean(d) * n / (n + BIAS_SHRINK), -1.0, 1.0)) if n else 0.0
    return out


def build_context(words, n_refs, flag_rate, score, study_type):
    is_trial = 1.0 if re.search(r"random|trial", study_type or "", re.I) else 0.0
    return [min(words / 10000.0, 3.0), min(n_refs / 60.0, 3.0), float(flag_rate), float(score), is_trial]


def choose_arm_from_memory(memory, ctx, prev_arm, rng):
    """Ridge par posture + bruit proportionnel à l'erreur standard + marge anti-va-et-vient (glouton perturbé,
    pas un vrai Thompson sampling)."""
    if len({m["id"] for m in memory}) < BANDIT_MIN_EPISODES:
        return "BALANCED", {}
    X_all = np.array([m["context"] for m in memory], dtype=float)
    mu, sd = X_all.mean(axis=0), X_all.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    z_ctx = np.clip((np.array(ctx, dtype=float) - mu) / sd, -3.0, 3.0)
    preds = {}
    for arm in ARMS:
        d = [m for m in memory if m["arm"] == arm]
        if not d:
            preds[arm] = 0.0
            continue
        y = np.array([m["reward"] for m in d], dtype=float)
        if len(d) < 4:
            preds[arm] = float(y.mean())
            continue
        X = np.clip((np.array([m["context"] for m in d], dtype=float) - mu) / sd, -3.0, 3.0)
        model = Ridge(alpha=BANDIT_RIDGE_ALPHA).fit(X, y)
        se = max(float((y - model.predict(X)).std()), 1e-3) / np.sqrt(len(d))
        preds[arm] = float(model.predict(z_ctx.reshape(1, -1))[0]) + float(rng.normal(0.0, se))
    best = max(preds, key=preds.get)
    if prev_arm in preds and best != prev_arm and preds[best] - preds[prev_arm] < BANDIT_SWITCH_MARGIN:
        best = prev_arm
    return best, preds


def pick_exemplars(state):
    out = []
    for stem in reversed(state.get("learned", [])):
        f = Path(FINAL_DIR) / f"{stem}.txt"
        if f.exists():
            out.append(f.read_text(encoding="utf-8")[:EXEMPLAR_CHARS])
        if len(out) >= EXEMPLARS_N:
            break
    return out

def promote_decided_reports():
    """Déplace automatiquement vers final/ tout brouillon de reports/ contenant une ligne DECISION: ..."""
    rdir = Path(REPORT_DIR)
    if not rdir.exists():
        return
    for f in sorted(rdir.glob("*_review.txt")):
        text = f.read_text(encoding="utf-8")
        if re.search(r"(?im)^\s*decision\s*:\s*(accept|minor|major|reject)\b", text):
            stem = f.name[:-len("_review.txt")]
            dest = Path(FINAL_DIR) / f"{stem}.txt"
            if not dest.exists():
                write_text(str(dest), text)
                print(f"[PROMOTE] {f.name} -> {dest}", flush=True)

def learn(state, today):
    """Compare chaque relecture finale (final/<nom>.txt) au brouillon de l'agent et met à jour toute la mémoire."""
    d = Path(FINAL_DIR)
    learned_now = []
    if not d.exists():
        return learned_now
    for f in sorted(d.glob("*.txt")):
        stem = f.stem
        if stem in state["learned"]:
            continue
        p = state["pending"].get(stem)
        if not p:
            print(f"[LEARN] {stem}: aucun brouillon de l'agent correspondant, ignoré.")
            continue
        text = f.read_text(encoding="utf-8")
        try:
            fa = llm_final(text)
        except Exception as e:
            print(f"[LEARN] {stem}: extraction impossible ({e}), reportée.")
            continue
        user_sev = {s.section: float(np.clip(s.severity, 0, 3)) for s in fa.sections if s.section in SECTIONS}
        m = re.search(r"(?im)^\s*decision\s*:\s*(accept|minor|major|reject)\b", text)
        user_dec = m.group(1).lower() if m else fa.decision.strip().lower()
        if user_dec not in DECISIONS:
            print(f"[LEARN] {stem}: décision illisible ({fa.decision}), reportée. Ajoutez une ligne 'DECISION: major'.")
            continue

        state["section_log"].append({"id": stem, "agent": p["agent_raw"], "user": user_sev})
        state["decision_log"].append({"id": stem, "date": today, "agent": p["decision"], "user": user_dec,
                                      "arm": p["arm"], "score": p["score"]})
        for arm in ARMS:   # contrefactuel exact: chaque posture aurait donné une décision à partir du même score
            state["bandit_memory"].append({"id": stem, "date": today, "context": p["context"], "arm": arm,
                                           "reward": agreement(decide(p["score"], arm), user_dec)})
        draft = Path(REPORT_DIR) / f"{stem}_review.txt"
        if draft.exists():
            a, b = draft.read_text(encoding="utf-8").split(), text.split()
            sim = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
            state["edit_log"].append({"id": stem, "sim": round(sim, 3), "len_ratio": round(len(a) / max(len(b), 1), 2)})
        state["learned"].append(stem)
        learned_now.append(stem)
        del state["pending"][stem]
        if draft.exists() and not DRY_RUN:
            draft.unlink()
            print(f"[CLEAN] {draft.name} supprimé après apprentissage.", flush=True)
        print(f"[LEARN] {stem}: agent {p['decision']} ({p['arm']}), vous {user_dec}, accord {agreement(p['decision'], user_dec):.1f}", flush=True)
    return learned_now


# ==========================================
# 5. RELECTURE
# ==========================================
def build_prompt(marked, exemplars):
    ex = ""
    if exemplars:
        ex = ("\nEXAMPLES of this reviewer's own final reviews of other articles. Match their voice, structure, "
              "length, directness and level of detail. Never copy their sentences or reuse their specifics.\n"
              + "\n---\n".join(exemplars) + "\n---\n")
    return REVIEW_PROMPT.format(examples=ex, text=marked)


def review_article(state, marked, plain, stem, today, is_docx=False):
    n_refs, flags = reference_check(plain, by_paragraph=is_docx)
    if len(marked) > 95000:
        prompt_text = marked[:80000] + "\n\n[... milieu du document tronqué pour limite de contexte ...]\n\n" + marked[-15000:]
    else:
        prompt_text = marked
    rv, used_providers = committee_review(build_prompt(prompt_text, pick_exemplars(state)))
    sev_raw, texts = {}, {}
    for s in rv.sections:
        if s.section in SECTIONS and s.section not in texts:
            sev_raw[s.section] = float(np.clip(s.severity, 0, 3))
            texts[s.section] = s.text
    bias = section_bias(state)
    adj = {s: float(np.clip(sev_raw.get(s, 0.0) + bias[s], 0.0, 3.0)) for s in SECTIONS}
    score = weighted_score(adj)
    words = len(plain.split())
    flag_rate = len(flags) / n_refs if n_refs else 0.0
    ctx = build_context(words, n_refs, flag_rate, score, rv.study_type)
    arm, preds = choose_arm_from_memory(state["bandit_memory"], ctx, state.get("last_arm", "BALANCED"),
                                        np.random.default_rng())
    decision = decide(score, arm)

    body = "\n\n".join(f"{DISPLAY[s]}: {clean(texts[s])}" for s in SECTIONS if texts.get(s))
    if n_refs:
        refs = f"Reference check: {n_refs} references parsed, {len(flags)} flagged."
        refs += ("\n" + "\n".join(flags)) if flags else " No problem detected."
    else:
        refs = "Reference check: the reference list could not be parsed automatically."
    ai_providers = ", ".join(used_providers) if used_providers else "unknown"
    ai_line = f"AI reviewers: {ai_providers}."
    report = f"{body}\n\n{refs}\n\n{ai_line}\nSuggested recommendation: {DECISION_LABEL[decision]}.\n"

    state["pending"][stem] = {"date": today, "study_type": rv.study_type, "agent_raw": sev_raw, "score": round(score, 3),
                              "arm": arm, "decision": decision, "context": ctx, "refs": n_refs, "flagged": len(flags)}
    state["last_arm"], state["last_preds"] = arm, preds
    print(f"[REVIEW] {stem}: score {score:.2f}, posture {arm}, recommandation {decision}", flush=True)
    return report

def review_inbox(state, today):
    done = []
    inbox = Path(INBOX_DIR)
    if not inbox.exists():
        return done
    for old in sorted(inbox.glob("*.doc")):
        print(f"[REVIEW] {old.name}: format .doc non pris en charge, enregistrez en .docx ou PDF.", flush=True)
    seen_stems = set()
    seen_hashes = {v.get("hash") for v in state.get("pending", {}).values() if v.get("hash")}
    force_retry = os.environ.get("FORCE_RETRY", "0") == "1"
    for pdf in sorted(list(inbox.glob("*.pdf")) + list(inbox.glob("*.docx"))):
        stem = pdf.stem
        if pdf.name.startswith("~$") or stem in seen_stems:
            continue
        seen_stems.add(stem)
        if stem in state["learned"] and not force_retry:
            print(f"[REVIEW] {stem}: déjà appris, ignoré.", flush=True)
            continue
        draft_path = Path(REPORT_DIR) / f"{stem}_review.txt"
        if stem in state["pending"] and draft_path.exists() and not force_retry:
            print(f"[REVIEW] {stem}: brouillon déjà généré, reprise sans recalcul.", flush=True)
            done.append((pdf, draft_path.read_text(encoding="utf-8")))
            continue
        try:
            is_docx = pdf.suffix.lower() == ".docx"
            marked, plain = read_docx(str(pdf)) if is_docx else read_pdf(str(pdf))
            if len(plain.strip()) < 2000:
                print(f"[REVIEW] {stem}: peu de texte extrait (PDF scanné?), ignoré.", flush=True)
                continue
            text_hash = hashlib.sha256(plain.strip().encode("utf-8")).hexdigest()[:16]
            if text_hash in seen_hashes and not force_retry:
                print(f"[REVIEW] {pdf.name}: contenu identique à un article déjà traité (doublon), ignoré.", flush=True)
                done.append((pdf, None))
                continue
            print(f"[INBOX] Lecture de {pdf.name} ({len(plain)} caractères)...", flush=True)
            report = review_article(state, marked, plain, stem, today, is_docx)
            state["pending"][stem]["hash"] = text_hash
            seen_hashes.add(text_hash)
        except Exception as e:
            print(f"[REVIEW] {stem}: échec ({e}), le fichier est conservé pour relance.", flush=True)
            continue
        write_text(os.path.join(REPORT_DIR, f"{stem}_review.txt"), report)
        save_state(state)
        done.append((pdf, report))
        time.sleep(2)
    return done



# ==========================================
# 6. STATS
# ==========================================
def compute_stats(state):
    L = []
    dl, sl, el = state["decision_log"], state["section_log"], state["edit_log"]
    n = len(dl)
    L.append(f"Reviews learned: {n}. Drafts waiting for your final version: {len(state['pending'])}.")
    if n:
        ag = [agreement(e["agent"], e["user"]) for e in dl]
        exact = sum(a == 1.0 for a in ag)
        L.append(f"Decision agreement, all: exact {exact}/{n} ({exact / n:.0%}), mean score {np.mean(ag):.2f} "
                 f"(1 exact, 0.5 one level apart, 0 otherwise).")
        if n >= 6:
            L.append(f"Last 5: mean score {np.mean(ag[-5:]):.2f}, before that {np.mean(ag[:-5]):.2f}.")
        m = np.zeros((4, 4), int)
        for e in dl:
            m[DECISIONS.index(e["agent"]), DECISIONS.index(e["user"])] += 1
        L.append("")
        L.append("Agent (rows) vs your decision (columns):")
        L.append(f"{'':<8}" + "".join(f"{d:>8}" for d in DECISIONS))
        for i, d in enumerate(DECISIONS):
            L.append(f"{d:<8}" + "".join(f"{v:>8}" for v in m[i]))
        L.append("")
        L.append("Per section, your severity minus agent severity (positive: you are stricter), n, correlation:")
        bias = section_bias(state)
        for s in SECTIONS:
            pairs = [(e["agent"][s], e["user"][s]) for e in sl if s in e["agent"] and s in e["user"]]
            raw = np.mean([u - a for a, u in pairs]) if pairs else float("nan")
            corr = "n/a"
            if len(pairs) >= 5:
                x, y = np.array(pairs).T
                if x.std() > 0 and y.std() > 0:
                    corr = f"{np.corrcoef(x, y)[0, 1]:+.2f}"
            L.append(f"{DISPLAY[s]:<24} raw {raw:+.2f}  applied {bias[s]:+.2f}  n {len(pairs):<3} corr {corr}")
    if el:
        sims = [e["sim"] for e in el]
        L.append("")
        L.append(f"Draft to final similarity (1 means you changed nothing): mean {np.mean(sims):.2f}"
                 + (f", last 5 {np.mean(sims[-5:]):.2f}, before that {np.mean(sims[:-5]):.2f}" if len(sims) >= 6 else "")
                 + f". Draft length over final length: {np.mean([e['len_ratio'] for e in el]):.2f}.")
    mem = state["bandit_memory"]
    if mem:
        L.append("")
        L.append("Counterfactual agreement per posture, all reviews: "
                 + ", ".join(f"{a} {np.mean([m['reward'] for m in mem if m['arm'] == a]):.2f}" for a in ARMS) + ".")
    eps = len({m["id"] for m in mem})
    if eps < BANDIT_MIN_EPISODES:
        L.append(f"Learning status: {eps}/{BANDIT_MIN_EPISODES} final reviews needed before the posture can move off BALANCED.")
    else:
        L.append(f"Learning status: posture {state.get('last_arm')}, predicted agreement "
                 + ", ".join(f"{k} {v:.2f}" for k, v in state.get("last_preds", {}).items()) + ".")
    return L


def write_stats(state):
    text = "\n".join(compute_stats(state)) + "\n"
    print("\n" + text)
    write_text(STATS_FILE, text)


# ==========================================
# 7. EMAIL ET CYCLE
# ==========================================
def send_email(subject, body, attachments=()):
    """Même mécanique que le bot: SMTP Gmail avec mot de passe d'application. Sans variables, ne fait rien."""
    if DRY_RUN:
        return
    sender, password, recipient = (os.environ.get(k) for k in ("EMAIL_SENDER", "EMAIL_PASSWORD", "EMAIL_RECIPIENT"))
    if not (sender and password and recipient):
        return
    try:
        msg = MIMEMultipart()
        msg["From"], msg["To"], msg["Subject"] = sender, recipient, subject
        msg.attach(MIMEText(body, "plain", "utf-8"))
        for name, text in attachments:
            part = MIMEApplication(text.encode("utf-8"), Name=name)
            part["Content-Disposition"] = f'attachment; filename="{name}"'
            msg.attach(part)
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(sender, password)
            server.sendmail(sender, [r.strip() for r in recipient.split(",")], msg.as_string())
        print(f"[EMAIL] Envoyé: {subject}")
    except Exception as e:
        print(f"[EMAIL] Échec d'envoi ({e}), le rapport reste dans reports/.")

def _gdrive_access_token():
    cid = (os.environ.get("G_CLIENT_ID") or os.environ.get("GDRIVE_CLIENT_ID") or "").strip()
    csec = (os.environ.get("G_CLIENT_SECRET") or os.environ.get("GDRIVE_CLIENT_SECRET") or "").strip()
    rtok = (os.environ.get("G_REFRESH_TOKEN") or os.environ.get("GDRIVE_REFRESH_TOKEN") or "").strip()
    if not (cid and csec and rtok):
        return None
    r = requests.post(
        "https://oauth2.googleapis.com/token",
        data={"client_id": cid, "client_secret": csec, "refresh_token": rtok, "grant_type": "refresh_token"},
        timeout=20,
    )
    if not r.ok:
        print(f"[GDRIVE] Token error ({r.status_code}): {r.text[:140]}", flush=True)
        return None
    return r.json().get("access_token")


def pull_gdrive_inbox(state):
    folder_id = (os.environ.get("GDRIVE_INBOX_ID") or "").strip()
    if not folder_id or DRY_RUN:
        return 0
    token = _gdrive_access_token()
    if not token:
        print("[GDRIVE] Missing G_CLIENT_ID/SECRET/REFRESH_TOKEN (or GDRIVE_*), skipping Drive pull.", flush=True)
        return 0
    headers = {"Authorization": f"Bearer {token}"}
    q = f"'{folder_id}' in parents and trashed=false"
    resp = requests.get(
        "https://www.googleapis.com/drive/v3/files",
        headers=headers,
        params={"q": q, "fields": "files(id,name,mimeType)", "pageSize": 100},
        timeout=25,
    )
    if not resp.ok:
        print(f"[GDRIVE] List error ({resp.status_code}): {resp.text[:140]}", flush=True)
        return 0
    files = resp.json().get("files", [])
    os.makedirs(INBOX_DIR, exist_ok=True)
    downloaded = 0
    for f in files:
        name = f.get("name", "")
        if not name.lower().endswith((".pdf", ".docx")) or name.startswith("~$"):
            continue
        stem = Path(name).stem
        if stem in state.get("learned", []) or stem in state.get("pending", {}):
            continue
        dest = Path(INBOX_DIR) / name
        if dest.exists():
            continue
        dl = requests.get(
            f"https://www.googleapis.com/drive/v3/files/{f['id']}",
            headers=headers,
            params={"alt": "media"},
            timeout=60,
        )
        if dl.ok and dl.content:
            dest.write_bytes(dl.content)
            downloaded += 1
            print(f"[GDRIVE] Downloaded {name} ({len(dl.content)} bytes)", flush=True)
        else:
            print(f"[GDRIVE] Download failed for {name} ({dl.status_code})", flush=True)
    print(f"[GDRIVE] Checked folder {folder_id}: {len(files)} file(s), {downloaded} new.", flush=True)
    return downloaded


def parse_decision_reply(body_text):
    """Extract DECISION: ACCEPT|MINOR|MAJOR|REJECT from the top lines of a user reply email."""
    for raw in (body_text or "").splitlines()[:8]:
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            break
        m = re.match(r"(?i)^decision\s*:\s*(accept|minor|major|reject)\b", line)
        if m:
            return m.group(1).lower()
        if line.lower().startswith("on ") and "wrote:" in line.lower():
            break
    return None


def _decode_mime_str(val):
    if not val:
        return ""
    parts = decode_header(val)
    out = []
    for txt_part, enc in parts:
        if isinstance(txt_part, bytes):
            out.append(txt_part.decode(enc or "utf-8", errors="ignore"))
        else:
            out.append(str(txt_part))
    return "".join(out)


def _extract_email_plain(msg):
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition") or "")
            if ctype == "text/plain" and "attachment" not in disp.lower():
                payload = part.get_payload(decode=True) or b""
                return payload.decode(part.get_content_charset() or "utf-8", errors="ignore")
        return ""
    payload = msg.get_payload(decode=True) or b""
    return payload.decode(msg.get_content_charset() or "utf-8", errors="ignore")


def poll_gmail_decisions(state):
    """Check Gmail via IMAP for replies to 'Review draft: <stem>' with DECISION: ... at the top."""
    if DRY_RUN or not state.get("pending"):
        return 0
    sender, password = os.environ.get("EMAIL_SENDER"), os.environ.get("EMAIL_PASSWORD")
    if not (sender and password):
        return 0
    matched = 0
    try:
        mail = imaplib.IMAP4_SSL("imap.gmail.com", 993)
        mail.login(sender, password)
        mail.select("INBOX")
        for stem in list(state["pending"].keys()):
            if (Path(FINAL_DIR) / f"{stem}.txt").exists():
                continue
            status, data = mail.search(None, f'(SUBJECT "{stem}")')
            if status != "OK" or not data or not data[0]:
                continue
            ids = data[0].split()[-10:]
            for msg_id in reversed(ids):
                st, msg_data = mail.fetch(msg_id, "(RFC822)")
                if st != "OK" or not msg_data or not msg_data[0]:
                    continue
                msg = email.message_from_bytes(msg_data[0][1])
                subj = _decode_mime_str(msg.get("Subject", ""))
                if f"review draft: {stem}".lower() not in subj.lower():
                    continue
                body = _extract_email_plain(msg)
                dec = parse_decision_reply(body)
                if dec:
                    write_text(str(Path(FINAL_DIR) / f"{stem}.txt"), f"DECISION: {dec.upper()}\n\n{body.strip()}\n")
                    print(f"[GMAIL] Captured DECISION: {dec.upper()} for {stem}", flush=True)
                    matched += 1
                    break
        mail.logout()
    except Exception as e:
        print(f"[GMAIL] IMAP check skipped ({str(e)[:120]})", flush=True)
    return matched


def run_cycle():
    state = load_state()
    today = datetime.now(ZoneInfo("UTC")).strftime("%Y-%m-%d")
    poll_gmail_decisions(state)
    promote_decided_reports()
    learned = learn(state, today)
    pull_gdrive_inbox(state)
    done = review_inbox(state, today)
    write_stats(state)
    save_state(state)
    for pdf, report in done:
        if report:
            header = (
                "Reply to this email with DECISION: ACCEPT, DECISION: MINOR, "
                "DECISION: MAJOR, or DECISION: REJECT on the first line.\n\n"
            )
            send_email(f"Review draft: {pdf.stem}", header + report, [(f"{pdf.stem}_review.txt", report)])
    if learned:
        send_email("Review agent: learning update", "\n".join(compute_stats(state)))
    if not DRY_RUN and not KEEP_PDF:
        for pdf, _ in done:
            pdf.unlink()
            print(f"[CLEAN] {pdf.name} supprimé.")
    
# ==========================================
# 8. SELFTEST (sans réseau)
# ==========================================
def selftest():
    global STATE_FILE, INBOX_DIR, REPORT_DIR, FINAL_DIR, STATS_FILE, reference_check, llm_review, llm_final, committee_review
    assert clean("- point\u2014 deux\n**gras**\n\n\n\nfin") == "point, deux\ngras\n\nfin"
    assert "-" not in clean("one - two and follow-up test")
    assert parse_decision_reply("DECISION: MINOR\n\n> quoted") == "minor"
    assert parse_decision_reply("Reply with DECISION: ACCEPT on the first line") is None
    refs = split_references("Text\nReferences\n1. Smith A. Title one. 2019.\n2. Doe B. Title two. 2020\n12. suite\n3. X. Y.")
    assert [r[0] for r in refs] == [1, 2, 3] and "suite" in refs[1][1]
    assert decide(0.1, "BALANCED") == "accept" and decide(3.0, "BALANCED") == "reject"
    assert DECISIONS.index(decide(1.0, "STRICT")) >= DECISIONS.index(decide(1.0, "LENIENT"))
    assert agreement("major", "major") == 1.0 and agreement("minor", "major") == 0.5 and agreement("accept", "reject") == 0.0
    sb = {"section_log": [{"agent": {"methods": 1.0}, "user": {"methods": 2.0}} for _ in range(10)]}
    assert abs(section_bias(sb)["methods"] - 10 / 15) < 1e-9 and section_bias(sb)["results"] == 0.0
    rng = np.random.default_rng(0)
    mem = [{"id": f"a{i}", "date": "2026-01-01", "context": [0.1 * i, 0.5, 0.0, 1.0, 0.0], "arm": a,
            "reward": 1.0 if a == "STRICT" else 0.0} for i in range(12) for a in ARMS]
    assert choose_arm_from_memory(mem[:9], [0.5, 0.5, 0.0, 1.0, 0.0], "BALANCED", rng)[0] == "BALANCED"
    assert choose_arm_from_memory(mem, [0.5, 0.5, 0.0, 1.0, 0.0], "BALANCED", rng)[0] == "STRICT"

    # cycle complet avec un faux Gemini
    old = (STATE_FILE, INBOX_DIR, REPORT_DIR, FINAL_DIR, STATS_FILE, reference_check, llm_review, llm_final, committee_review, os.getcwd())
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        STATE_FILE, INBOX_DIR, REPORT_DIR, FINAL_DIR, STATS_FILE = "state/s.json", "inbox", "reports", "final", "stats.md"
        reference_check = lambda plain, **k: (3, ["Reference 2: no matching record found, verify manually."])
        llm_review = lambda prompt: ArticleReview(study_type="retrospective cohort", sections=[
            SectionReview(section=s, severity=2, text="Issue (p. 3) - fix.") for s in SECTIONS])
        committee_review = lambda prompt: (llm_review(prompt), ["gemini", "groq", "openrouter"])
        llm_final = lambda text: FinalAssessment(decision="minor", sections=[
            FinalSection(section=s, severity=1) for s in SECTIONS])
        d = Document()
        d.add_paragraph("Alpha " * 20)
        d.add_page_break()
        d.add_paragraph("Beta " * 20)
        tb = d.add_table(rows=1, cols=2)
        tb.rows[0].cells[0].text, tb.rows[0].cells[1].text = "n", "42"
        d.save("t.docx")
        mk, pl = read_docx("t.docx")
        assert "[Page 2]" in mk and "n | 42" in pl and mk.index("Beta") > mk.index("[Page 2]")
        d2 = Document()
        for _ in range(6):
            d2.add_paragraph("word " * 100)
        d2.save("u.docx")
        assert "[Section 2]" in read_docx("u.docx")[0]
        assert [r[0] for r in split_references("References\n" + "Smith A. foo bar baz qux. 2019\n" * 4, True)] == [1, 2, 3, 4]
        st = load_state()
        rep = review_article(st, "[Page 1]\nx", "x " * 3000, "paperA", "2026-11-29")
        assert "Suggested recommendation:" in rep and "1 flagged" in rep and "paperA" in st["pending"]
        assert st["pending"]["paperA"]["decision"] == "major"      # sévérité 2 partout, posture BALANCED
        write_text("reports/paperA_review.txt", rep)
        write_text("final/paperA.txt", "DECISION: minor\n" + rep.replace("Issue", "Problem"))
        assert learn(st, "2026-11-30") == ["paperA"]
        send_email("x", "y")   # sans variables: aucun effet
        assert st["learned"] == ["paperA"] and not st["pending"]
        assert len(st["bandit_memory"]) == len(ARMS) and st["decision_log"][0]["user"] == "minor"
        assert st["edit_log"][0]["sim"] > 0.5
        assert abs(section_bias(st)["methods"] - (-1.0) * 1 / 6) < 1e-9
        save_state(st)
        assert len(load_state()["decision_log"]) == 1
        assert any("agreement" in x for x in compute_stats(st))
        os.chdir(old[9])
    STATE_FILE, INBOX_DIR, REPORT_DIR, FINAL_DIR, STATS_FILE, reference_check, llm_review, llm_final, committee_review = old[:9]
    print("selftest OK")


if __name__ == "__main__":
    try:
        if "--selftest" in sys.argv:
            selftest()
        elif "--stats" in sys.argv:
            write_stats(load_state())
        else:
            run_cycle()
    except Exception:
        print("\n" + "=" * 50)
        print("ERREUR CRITIQUE DANS LE CYCLE:")
        traceback.print_exc()
        print("=" * 50 + "\n")
        sys.exit(1)
