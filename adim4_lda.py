# -*- coding: utf-8 -*-
"""
STEP 4 — BANK-SPECIFIC LDA AND EXPLAINED, GROUPED VISUALIZATIONS
=================================================================
Thesis: Online banking complaints, January–August 2026.

METHOD:
1) Read Step 3 controlled banking concepts (lda_concepts). full_text is NOT
   used to train LDA; it is retained for semantic interpretation.
2) Fit a separate LDA for each bank for K=2,...,8 using three random seeds.
3) Compare c_v coherence, matched Jaccard stability, topic diversity and
   dominant-topic prevalence. Pareto screening does NOT choose final K.
4) Review candidate topic concepts and representative complaints. Then set
   FINAL_K_BY_BANK and rerun to generate final results.
5) Compare resolved/unresolved complaints AFTER fitting LDA. Resolution is
   never used as a model input. Step 4 is descriptive, not inferential.

CHART DESIGN:
- Each important metric gets its own large, readable figure; all three banks are compared together.
- Each chart contains its own definition, calculation and reading guide.
- Topic IDs are bank-specific and must not be directly compared by number.
- Smallest/largest topic diagnostics remain in CSV and Pareto calculation but are not plotted.
- Percentages explicitly state their denominators.

Install: pip install pandas numpy matplotlib scipy gensim
Run from project root: python step4_lda_improved.py
"""
from pathlib import Path
from itertools import combinations
import ast
import json
import re
import textwrap
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.optimize import linear_sum_assignment
from gensim.corpora import Dictionary
from gensim.models import LdaModel
from gensim.models.coherencemodel import CoherenceModel

warnings.filterwarnings('ignore', category=FutureWarning)

# 1. CONFIGURATION — change final K only after inspecting candidate outputs.
INPUT_FILE = Path('results/step3/step3_lda_dataset.csv')
OUT = Path('results/step4')
CHARTS = OUT / 'charts'
MODELS = OUT / 'models'
CANDIDATES = MODELS / 'candidate_models'
for p in (OUT, CHARTS, MODELS, CANDIDATES):
    p.mkdir(parents=True, exist_ok=True)

BANKS = ['VakıfBank', 'İş Bankası', 'Kuveyt Türk']
STATUSES = ['Çözülmedi', 'Çözüldü']
COLORS = {'Çözülmedi': '#C85C54', 'Çözüldü': '#268D83'}
BANK_COLORS = {'VakıfBank': '#3274A1', 'İş Bankası': '#B47727', 'Kuveyt Türk': '#6B5B95'}
K_VALUES = list(range(2, 9))
SEEDS = [42, 52, 62]
FINAL_SEED = 42
TOP_N = 10
PASSES = 20
ITERATIONS = 300
MIN_PREVALENCE_WARNING = 3.0  # descriptive threshold, NOT significance
REPRESENTATIVES = 5
MIN_CONCEPTS = 2
FINAL_K_BY_BANK = {'VakıfBank': None, 'İş Bankası': None, 'Kuveyt Türk': None}

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': 'white', 'savefig.facecolor': 'white'})

# 2. HELPERS — file names, parsing, saving and explanatory chart footer.
def slug(s):
    s = str(s).translate(str.maketrans('ıİşŞğĞüÜöÖçÇ', 'iIsSgGuUoOcC'))
    return re.sub(r'[^a-z0-9]+', '_', s.lower()).strip('_')


def parse_concepts(value):
    if isinstance(value, list):
        obj = value
    elif value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    else:
        s = str(value).strip()
        if not s or s.lower() in {'nan', 'none', 'null', '[]'}:
            return []
        try:
            obj = json.loads(s)
        except (ValueError, TypeError):
            try:
                obj = ast.literal_eval(s)
            except (ValueError, SyntaxError):
                obj = s.split()
    if not isinstance(obj, (list, tuple)):
        return []
    return [str(x).strip() for x in obj if str(x).strip()]


def csv(df, filename):
    df.to_csv(OUT / filename, index=False, encoding='utf-8-sig')


def chart(fig, filename, explanation, bottom=0.17):
    """Keep a readable explanation INSIDE the exported image."""
    fig.subplots_adjust(bottom=bottom, top=0.87, left=0.09, right=0.96,
                        hspace=0.35, wspace=0.26)
    fig.text(0.035, 0.035, explanation, ha='left', va='bottom', fontsize=9,
             linespacing=1.45, bbox=dict(boxstyle='round,pad=0.7',
             facecolor='#F3F5F7', edgecolor='#D5DDE2'))
    fig.savefig(CHARTS / filename, dpi=220, bbox_inches='tight')
    plt.close(fig)


def model_fit(corpus, dictionary, k, seed):
    return LdaModel(corpus=corpus, id2word=dictionary, num_topics=k,
                    random_state=seed, chunksize=2000, passes=PASSES,
                    iterations=ITERATIONS, alpha='auto', eta='auto',
                    eval_every=None, minimum_probability=0.0)


def coherence(model, texts, dictionary):
    return float(CoherenceModel(model=model, texts=texts, dictionary=dictionary,
                               coherence='c_v', topn=TOP_N, processes=1).get_coherence())


def top_sets(model):
    return [set(w for w, _ in model.show_topic(i, topn=TOP_N))
            for i in range(model.num_topics)]


def diversity(model):
    words = [w for s in top_sets(model) for w in s]
    # Every topic has TOP_N terms if vocabulary >= TOP_N; actual positions
    # are counted, not an assumed K * TOP_N.
    return len(set(words)) / len(words) if words else np.nan


def stability(a, b):
    aa, bb = top_sets(a), top_sets(b)
    mat = np.array([[len(x & y) / len(x | y) if x | y else 0.0
                     for y in bb] for x in aa])
    r, c = linear_sum_assignment(-mat)
    return float(mat[r, c].mean())


def assignments_for(model, corpus):
    rows = []
    for bow in corpus:
        probs = np.zeros(model.num_topics)
        for topic, probability in model.get_document_topics(bow, minimum_probability=0.0):
            probs[topic] = probability
        best = int(np.argmax(probs))
        row = {'dominant_topic': best + 1,
               'dominant_topic_probability': float(probs[best])}
        row.update({f'topic_{i+1}_probability': float(p) for i, p in enumerate(probs)})
        rows.append(row)
    return pd.DataFrame(rows)


def prevalence(assignments, k):
    counts = assignments['dominant_topic'].value_counts().reindex(range(1, k+1), fill_value=0)
    pct = counts * 100 / len(assignments)
    return counts, pct


def evaluate_k(texts, corpus, dictionary, k):
    models, cv, dv, mins, maxs = [], [], [], [], []
    for seed in SEEDS:
        m = model_fit(corpus, dictionary, k, seed)
        models.append(m)
        cv.append(coherence(m, texts, dictionary))
        dv.append(diversity(m))
        _, p = prevalence(assignments_for(m, corpus), k)
        mins.append(float(p.min()))
        maxs.append(float(p.max()))
    stab = [stability(a, b) for a, b in combinations(models, 2)]
    return {'k': k, 'coherence_cv_mean': float(np.mean(cv)),
            'coherence_cv_sd': float(np.std(cv, ddof=1)),
            'stability_mean_jaccard': float(np.mean(stab)),
            'topic_diversity_mean': float(np.mean(dv)),
            'topic_diversity_sd': float(np.std(dv, ddof=1)),
            'minimum_topic_prevalence_percent_mean': float(np.mean(mins)),
            'maximum_topic_prevalence_percent_mean': float(np.mean(maxs))}


def pareto(frame):
    metrics = ['coherence_cv_mean', 'stability_mean_jaccard',
               'topic_diversity_mean', 'minimum_topic_prevalence_percent_mean']
    vals = frame[metrics].to_numpy(dtype=float)
    flags = []
    for i, v in enumerate(vals):
        dominated = any(j != i and np.all(other >= v) and np.any(other > v)
                        for j, other in enumerate(vals))
        flags.append(not dominated)
    out = frame.copy()
    out['pareto_candidate'] = flags
    out['selection_status'] = np.where(out['pareto_candidate'],
                                       'Quantitative candidate', 'Dominated candidate')
    return out


def concept_table(model, bank, k):
    return pd.DataFrame([{'bank': bank, 'k': k, 'topic_id': t + 1,
                          'rank': rank, 'concept': word, 'weight': float(weight)}
                         for t in range(k)
                         for rank, (word, weight) in enumerate(model.show_topic(t, topn=TOP_N), 1)])


def signatures(concepts):
    rows = []
    for (bank, k, topic), g in concepts.groupby(['bank', 'k', 'topic_id']):
        rows.append({'bank': bank, 'k': k, 'topic_id': topic,
                     'topic_signature': ' | '.join(g.sort_values('rank').head(5)['concept'].str.replace('_', ' ', regex=False))})
    return pd.DataFrame(rows)


def enrich(assignments, bank_df, bank, sig):
    a = assignments.reset_index(drop=True).copy()
    for col in ['id', 'date', 'title', 'full_text', 'resolution', 'lda_concepts']:
        if col in bank_df:
            a[col] = bank_df[col].to_numpy()
    a['bank'] = bank
    a['topic_signature'] = a['dominant_topic'].map(sig)
    return a


def representative_table(a, bank, k):
    rows = []
    for t in range(1, k+1):
        sub = a[a.dominant_topic == t].sort_values('dominant_topic_probability', ascending=False).head(REPRESENTATIVES)
        for rank, (_, r) in enumerate(sub.iterrows(), 1):
            rows.append({'bank': bank, 'k': k, 'topic_id': t,
                         'topic_signature': r.get('topic_signature', ''),
                         'representative_rank': rank, 'id': r.get('id', ''),
                         'dominant_topic_probability': r['dominant_topic_probability'],
                         'resolution': r.get('resolution', ''),
                         'full_text': r.get('full_text', ''),
                         'lda_concepts': r.get('lda_concepts', '')})
    return pd.DataFrame(rows)


def topic_prevalence_table(a, bank, k):
    n, pct = prevalence(a, k)
    sig = a.drop_duplicates('dominant_topic').set_index('dominant_topic')['topic_signature'].to_dict()
    return pd.DataFrame([{'bank': bank, 'k': k, 'topic_id': t,
                          'topic_signature': sig.get(t, ''),
                          'dominant_complaint_n': int(n.loc[t]),
                          'dominant_complaint_percent': float(pct.loc[t]),
                          'small_topic_warning': bool(pct.loc[t] < MIN_PREVALENCE_WARNING)}
                         for t in range(1, k+1)])


def resolution_table(a, bank, k):
    # Unknown resolution is not silently assigned to Çözülmedi.
    rows = []
    for t in range(1, k+1):
        sub = a[a.dominant_topic == t]
        known = sub[sub.resolution.isin(STATUSES)]
        for status in STATUSES:
            n = int((known.resolution == status).sum())
            rows.append({'bank': bank, 'selected_k': k, 'topic_id': t,
                         'topic_signature': sub['topic_signature'].iloc[0] if len(sub) else '',
                         'resolution': status, 'count': n,
                         'topic_total': len(known),
                         'unknown_resolution_n': len(sub) - len(known),
                         'percent_within_topic': n * 100 / len(known) if len(known) else np.nan})
    return pd.DataFrame(rows)

# 3. CHARTS — ONE IMPORTANT METRIC PER IMAGE, THREE BANKS TOGETHER.
# Each figure has a large explanation area and a prominent DATA-DRIVEN result.
# Note: small/largest-topic metrics are STILL calculated for Pareto screening,
# but deliberately omitted from figures to keep the presentation focused.

def metric_figure(diag, col, title, filename, meaning, calculation, reading, impact, caution):
    fig = plt.figure(figsize=(15, 12), facecolor='white')
    ax = fig.add_axes([.09, .43, .84, .43])
    for bank in BANKS:
        g = diag[diag.bank == bank].sort_values('k')
        if g.empty:
            continue
        ax.plot(g.k, g[col], marker='o', markersize=9, lw=2.7,
                label=bank, color=BANK_COLORS[bank])
        for row in g.itertuples():
            val = float(getattr(row, col))
            ax.annotate(f'{val:.3f}', (row.k, val), xytext=(0, 9),
                        textcoords='offset points', ha='center', fontsize=9,
                        color=BANK_COLORS[bank])
    ax.set_xticks(K_VALUES)
    ax.set_xlabel('K — Konu (topic) sayısı', fontsize=13, labelpad=10)
    ax.set_ylabel(title, fontsize=13)
    ax.grid(alpha=.22)
    ax.legend(loc='best', fontsize=11, frameon=True)
    ax.margins(y=.19)
    fig.suptitle(title + ' | K=2–8, üç banka karşılaştırması',
                 fontsize=20, fontweight='bold', y=.965)
    results = []
    for bank in BANKS:
        g = diag[diag.bank == bank]
        if not g.empty:
            best = g.loc[g[col].idxmax()]
            results.append(f'{bank}: en yüksek K={int(best.k)} (değer {best[col]:.3f})')
    fig.text(.075, .358, 'GRAFİKTEN ELDE EDİLEN SONUÇ', fontsize=15,
             fontweight='bold', color='#174C70')
    fig.text(.075, .315, '   |   '.join(results), fontsize=12,
             fontweight='bold', color='#174C70')
    notes = [('NE ÖLÇER?', meaning), ('NASIL HESAPLANIR?', calculation),
             ('NASIL OKUNUR?', reading), ('K SEÇİMİNE ETKİSİ', impact),
             ('DİKKAT', caution)]
    y = .265
    for label, content in notes:
        fig.text(.075, y, label, fontsize=11.5, fontweight='bold', va='top')
        fig.text(.27, y, content, fontsize=11.2, va='top')
        y -= .048
    fig.text(.075, .012, 'SONUÇ NOTU: Her göstergenin maksimum K değeri tek başına nihai K değildir. '
             'Pareto ve şikâyet örneklerinin anlamsal incelemesi gerekir.',
             fontsize=10.5, color='#7B3830')
    fig.savefig(CHARTS / filename, dpi=240, bbox_inches='tight')
    plt.close(fig)


def plot_k_comparison(diag):
    metric_figure(
        diag, 'coherence_cv_mean', 'c_v Coherence', '01_coherence_three_banks.png',
        'Aynı konu içindeki önemli bankacılık kavramlarının birlikte ne kadar tutarlı göründüğünü ölçer.',
        'Her K için 42/52/62 seed ile 3 LDA kurulur; Gensim c_v skorlarının aritmetik ortalaması alınır.',
        'X: K (konu sayısı); Y: ortalama c_v. Yüksek değer, kavram birlikteliği açısından olumlu sinyaldir.',
        'Yüksek c_v yorumlanabilirliği destekler; çok yakın değerler tek başına kesin tercih oluşturmaz.',
        'Evrensel başarı eşiği değildir; farklı bankalardaki mutlak skorları doğrudan kalite sırası saymayın.')
    metric_figure(
        diag, 'stability_mean_jaccard', 'Topic Stability (Jaccard)', '02_stability_three_banks.png',
        'Aynı K için modeli farklı rastgele başlangıçlarla çalıştırınca benzer konu yapıları oluşuyor mu?',
        'Her konunun ilk 10 kavramı karşılaştırılır: J=|kesişim|/|birleşim|; Hungarian eşleştirmesi '
        'sonrası 3 seed çifti üzerinden ortalama alınır.',
        'X: K; Y: 0–1 arası ortalama Jaccard. Yüksek değer = tekrarlanabilir konu-kavram grupları.',
        'Düşük kararlılık, konu sayısı büyüdükçe çözümün rastgele başlangıca duyarlı olabileceğini gösterir.',
        'Kararlılık kavramların tekrarlanabilirliğidir; konuların anlamsal olarak iyi olduğu kanıtı değildir.')
    metric_figure(
        diag, 'topic_diversity_mean', 'Topic Diversity', '03_diversity_three_banks.png',
        'Farklı konuların ilk 10 kavram listelerinde ne ölçüde aynı kavramların tekrarlandığını gösterir.',
        'Tekil kavram sayısı / tüm ilk-10 kavram konumlarının sayısı; 3 seed sonucunun ortalaması.',
        'X: K; Y: 0–1 arası çeşitlilik. 1’e yakın değer = listeler arasında daha az kavram tekrarı.',
        'K arttıkça çeşitliliğin düşmesi, konuların gereksiz parçalanma/tekrar riskini artırabilir.',
        'Farklı kelimeler eşanlamlı olabilir; gerçek konu ayrımını şikâyet örnekleriyle de doğrulayın.')


def plot_k_pareto(diag):
    fig = plt.figure(figsize=(15, 9))
    ax = fig.add_axes([.10, .39, .83, .43])
    width = .23
    for i, bank in enumerate(BANKS):
        g = diag[diag.bank == bank].set_index('k')
        vals = [int(g.loc[k, 'pareto_candidate']) if k in g.index else 0 for k in K_VALUES]
        ax.bar(np.arange(len(K_VALUES)) + (i-1)*width, vals, width,
               color=BANK_COLORS[bank], label=bank)
    ax.set_xticks(np.arange(len(K_VALUES)), [str(k) for k in K_VALUES])
    ax.set_yticks([0, 1], ['Elenen', 'Pareto adayı'])
    ax.set_ylim(-.08, 1.18)
    ax.set_xlabel('K — Konu sayısı', fontsize=13)
    ax.legend(ncol=3, fontsize=11)
    ax.set_title('Pareto taraması: hangi K değerleri anlamsal incelemeye kalıyor?',
                 fontsize=17, fontweight='bold', pad=20)
    lines = []
    for bank in BANKS:
        g = diag[(diag.bank == bank) & (diag.pareto_candidate)]
        lines.append(f'{bank}: ' + ', '.join('K='+str(int(x)) for x in g.k))
    fig.text(.08, .315, 'GRAFİKTEN ELDE EDİLEN SONUÇ', fontsize=15,
             fontweight='bold', color='#174C70')
    fig.text(.08, .275, '   |   '.join(lines), fontsize=12, fontweight='bold', color='#174C70')
    fig.text(.08, .21, 'HESAPLAMA: Bir K, coherence + stability + diversity + en küçük konu payı '
             'ölçütlerinin tümünde başka bir K tarafından geçiliyorsa elenir.', fontsize=11)
    fig.text(.08, .16, 'OKUMA: 1 = Pareto adayı; 0 = diğer bir çözüm tarafından baskılanmış. '
             'Bu bir istatistiksel anlamlılık testi değildir.', fontsize=11)
    fig.text(.08, .11, 'ETKİ: Aday K değerleri; üst kavramlar, konu dağılımları ve gerçek şikâyet '
             'örnekleriyle karşılaştırılır. Son K araştırmacı tarafından seçilir.', fontsize=11)
    fig.text(.08, .055, 'NOT: En küçük konu payı grafikte gösterilmese de önceki kodla '
             'AYNI Pareto hesabında kullanılmaktadır.', fontsize=10.5, color='#7B3830')
    fig.savefig(CHARTS / '04_pareto_candidates_three_banks.png', dpi=240, bbox_inches='tight')
    plt.close(fig)


def plot_final_topic_dashboard(bank, prev, res):
    g = prev.sort_values('topic_id')
    r = res.copy()
    if g.empty:
        return
    k = int(g.k.iloc[0])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, max(7, k*.72+4)))
    yy = np.arange(k)
    labels = [f'T{int(t)}: {str(s).split(" | ")[0][:28]}'
              for t, s in zip(g.topic_id, g.topic_signature)]
    vals = g.dominant_complaint_percent.to_numpy()
    bars = ax1.barh(yy, vals, color=BANK_COLORS[bank])
    ax1.set_yticks(yy, labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(10, vals.max()*1.25))
    ax1.set_xlabel('% of ALL eligible LDA complaints')
    ax1.set_title('A. Dominant-topic prevalence', fontweight='bold')
    for bar, row in zip(bars, g.itertuples()):
        ax1.text(bar.get_width()+.3, bar.get_y()+bar.get_height()/2,
                 f'{row.dominant_complaint_percent:.1f}% (n={row.dominant_complaint_n:,})',
                 va='center', fontsize=9)
    # grouped horizontal bars: resolved and unresolved side-by-side for each topic
    for i, status in enumerate(STATUSES):
        sub = r[r.resolution == status].set_index('topic_id').reindex(g.topic_id)
        values = sub.percent_within_topic.to_numpy(dtype=float)
        counts = sub['count'].fillna(0).to_numpy(dtype=int)
        positions = yy + (i-.5)*.37
        bars = ax2.barh(positions, np.nan_to_num(values), height=.34,
                        color=COLORS[status], label=status)
        for bar, v, n in zip(bars, values, counts):
            if np.isfinite(v):
                ax2.text(v+1, bar.get_y()+bar.get_height()/2,
                         f'{v:.1f}% (n={n:,})', va='center', fontsize=8)
    ax2.set_yticks(yy, [f'T{int(t)}' for t in g.topic_id])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 125)
    ax2.set_xlabel('% WITHIN topic, known resolution only')
    ax2.set_title('B. Resolved vs unresolved by topic', fontweight='bold')
    ax2.legend(loc='lower right')
    fig.suptitle(f'{bank} — Final LDA model (K={k})', fontsize=17, fontweight='bold')
    chart(fig, f'04_final_topic_and_resolution_{slug(bank)}.png',
          'A: topic prevalence = dominant-topic complaints / ALL eligible LDA complaints in this bank x 100; A sums to 100%.\n'
          'B: status % = complaints of that status in a topic / complaints in that topic WITH KNOWN resolution x 100.\n'
          'READING: compare red (unresolved) and green (resolved) for the SAME topic; both sum to 100% if status is known.\n'
          'LIMIT: unknown resolution is excluded from B, never reclassified as unresolved. These are descriptive, not causal or significant results.\n'
          'Topic labels are automatic 5-concept signatures; verify their meaning against representative complaints.', bottom=.25)


# 4. MAIN — Windows-safe entrypoint prevents multiprocessing import problems.
def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f'Step 3 input not found: {INPUT_FILE.resolve()}')
    df = pd.read_csv(INPUT_FILE, encoding='utf-8-sig', low_memory=False)
    needed = {'id', 'bank', 'full_text', 'lda_concepts', 'resolution'}
    missing = sorted(needed - set(df.columns))
    if missing:
        raise ValueError(f'Missing required columns: {missing}')
    df['parsed'] = df.lda_concepts.apply(parse_concepts)
    df['lda_concept_count_step4'] = df.parsed.apply(len)
    eligibility = df.groupby('bank', dropna=False).agg(
        all_complaints=('id', 'size'), eligible=('lda_concept_count_step4',
        lambda x: int((x >= MIN_CONCEPTS).sum()))).reset_index()
    eligibility['eligible_percent'] = 100*eligibility.eligible/eligibility.all_complaints
    csv(eligibility, 'step4_eligibility_by_bank.csv')
    df = df[df.lda_concept_count_step4 >= MIN_CONCEPTS].copy()
    if df.empty:
        raise ValueError('No LDA-eligible documents after filtering.')
    containers = {key: [] for key in ['diag', 'cand_concepts', 'cand_signatures',
        'cand_prevalence', 'cand_reps', 'final_concepts', 'final_signatures',
        'final_assignments', 'final_prevalence', 'final_resolution', 'final_reps', 'final_summary']}
    for bank in BANKS:
        b = df[df.bank == bank].reset_index(drop=True)
        if b.empty:
            print(f'SKIP {bank}: no eligible complaints')
            continue
        texts = b.parsed.tolist()
        dictionary = Dictionary(texts)
        if len(dictionary) < TOP_N or len(texts) <= min(K_VALUES):
            print(f'SKIP {bank}: insufficient documents/concept vocabulary')
            continue
        corpus = [dictionary.doc2bow(x) for x in texts]
        if any(len(x) == 0 for x in corpus):
            raise ValueError(f'{bank}: empty bag-of-words found')
        safe = slug(bank)
        dictionary.save(str(MODELS / f'{safe}_dictionary.dict'))
        rows = []
        for k in K_VALUES:
            if k >= len(dictionary) or k >= len(texts):
                continue
            print(f'{bank}: evaluating K={k}...', flush=True)
            rows.append({'bank': bank, **evaluate_k(texts, corpus, dictionary, k)})
        if not rows:
            continue
        d = pareto(pd.DataFrame(rows))
        containers['diag'].append(d)
        candidates = d.loc[d.pareto_candidate, 'k'].astype(int).tolist()
        print(f'{bank}: Pareto candidates = {candidates}')
        for k in candidates:
            m = model_fit(corpus, dictionary, k, FINAL_SEED)
            m.save(str(CANDIDATES / f'{safe}_k{k}_lda.model'))
            ct = concept_table(m, bank, k)
            st = signatures(ct)
            sig = dict(zip(st.topic_id, st.topic_signature))
            a = enrich(assignments_for(m, corpus), b, bank, sig)
            containers['cand_concepts'].append(ct)
            containers['cand_signatures'].append(st)
            containers['cand_prevalence'].append(topic_prevalence_table(a, bank, k))
            containers['cand_reps'].append(representative_table(a, bank, k))
        k = FINAL_K_BY_BANK.get(bank)
        if k is None:
            print(f'{bank}: final K not yet selected; inspect candidate CSVs/charts.')
            continue
        k = int(k)
        if k not in d.k.values:
            raise ValueError(f'{bank}: final K={k} not among evaluated K values')
        if k not in candidates:
            print(f'WARNING: {bank} K={k} is not Pareto; document semantic justification.')
        m = model_fit(corpus, dictionary, k, FINAL_SEED)
        m.save(str(MODELS / f'{safe}_final_lda.model'))
        ct = concept_table(m, bank, k)
        st = signatures(ct)
        sig = dict(zip(st.topic_id, st.topic_signature))
        a = enrich(assignments_for(m, corpus), b, bank, sig)
        prev = topic_prevalence_table(a, bank, k)
        res = resolution_table(a, bank, k)
        containers['final_concepts'].append(ct)
        containers['final_signatures'].append(st)
        containers['final_assignments'].append(a)
        containers['final_prevalence'].append(prev)
        containers['final_resolution'].append(res)
        containers['final_reps'].append(representative_table(a, bank, k))
        row = d[d.k == k].iloc[0]
        containers['final_summary'].append(pd.DataFrame([{
            'bank': bank, 'n_valid_complaints': len(b),
            'n_unique_concepts': len(dictionary), 'selected_k': k,
            'selected_k_is_pareto_candidate': k in candidates,
            'final_coherence_cv': coherence(m, texts, dictionary),
            'final_stability_mean_jaccard': float(row.stability_mean_jaccard),
            'final_topic_diversity': diversity(m),
            'minimum_topic_prevalence_percent': float(prev.dominant_complaint_percent.min()),
            'maximum_topic_prevalence_percent': float(prev.dominant_complaint_percent.max())}]))
        plot_final_topic_dashboard(bank, prev, res)

    filenames = {
        'diag': 'step4_k_diagnostics.csv',
        'cand_concepts': 'step4_candidate_topic_concepts.csv',
        'cand_signatures': 'step4_candidate_topic_signatures.csv',
        'cand_prevalence': 'step4_candidate_topic_prevalence.csv',
        'cand_reps': 'step4_candidate_representative_complaints.csv',
        'final_concepts': 'step4_final_topic_concepts.csv',
        'final_signatures': 'step4_final_topic_signatures.csv',
        'final_assignments': 'step4_final_document_topic_assignments.csv',
        'final_prevalence': 'step4_final_topic_prevalence.csv',
        'final_resolution': 'step4_final_topic_by_resolution.csv',
        'final_reps': 'step4_final_representative_complaints.csv',
        'final_summary': 'step4_final_model_summary.csv'}
    for key, frames in containers.items():
        if frames:
            csv(pd.concat(frames, ignore_index=True), filenames[key])
    if not containers['diag']:
        raise ValueError('No bank had enough valid data to evaluate LDA.')
    diag = pd.concat(containers['diag'], ignore_index=True)
    csv(diag[diag.pareto_candidate].sort_values(['bank', 'k']),
        'step4_k_candidate_comparison.csv')
    plot_k_comparison(diag)
    plot_k_pareto(diag)
    descriptions = [
        ('c_v Coherence', 'Gensim c_v; mean across seeds', 'Higher generally means more coherent top concepts', 'Not a universal quality cutoff'),
        ('Topic Stability', 'Optimal one-to-one Hungarian matching of top-10 Jaccard sets; mean across seed pairs', 'Higher means more reproducible topic vocabulary', 'Not proof of semantic usefulness'),
        ('Topic Diversity', 'Unique concepts across all top-N lists / number of top-concept positions', 'Higher means less repeated vocabulary', 'Not a direct semantic separation measure'),
        ('Topic Prevalence', 'Dominant-topic complaint count / all eligible complaints x 100', 'Shows share of eligible complaints per topic', 'Not share of all words'),
        ('Resolution within topic', 'Status count / known-status complaints in topic x 100', 'Red vs green in each topic', 'Unknown statuses excluded; no causal or significance claim'),
        ('Pareto screening', 'Non-dominated across coherence, stability, diversity, minimum prevalence', 'Candidate K requires semantic review', 'Not automatic final K')]
    csv(pd.DataFrame(descriptions, columns=['metric', 'how_calculated', 'how_to_read', 'limitation']),
        'step4_statistics_and_chart_explanations.csv')
    config = {'input': str(INPUT_FILE), 'lda_input': 'lda_concepts',
              'candidate_k_values': K_VALUES, 'seeds': SEEDS, 'final_seed': FINAL_SEED,
              'top_n': TOP_N, 'passes': PASSES, 'iterations': ITERATIONS,
              'min_concepts': MIN_CONCEPTS, 'minimum_prevalence_warning_percent': MIN_PREVALENCE_WARNING,
              'final_k_by_bank': FINAL_K_BY_BANK,
              'resolution_used_in_training': False, 'hypothesis_testing': False,
              'k_selection': 'Pareto screening followed by researcher semantic review'}
    (OUT / 'step4_config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\nSTEP 4 COMPLETE. See results/step4/ and results/step4/charts/.')
    print('Select FINAL_K_BY_BANK after examining candidate tables and charts, then rerun.')

if __name__ == '__main__':
    main()

# YOU WOULD FIND THE RESULT IN THE FOLLOWING FILES:
# results/step4/step4_eligibility_by_bank.csv
# results/step4/step4_k_diagnostics.csv
# results/step4/step4_k_candidate_comparison.csv
# results/step4/step4_candidate_topic_concepts.csv
# results/step4/step4_candidate_topic_signatures.csv
# results/step4/step4_candidate_topic_prevalence.csv
# results/step4/step4_candidate_representative_complaints.csv
# results/step4/charts/01_coherence_three_banks.png
# results/step4/charts/02_stability_three_banks.png
# results/step4/charts/03_diversity_three_banks.png
# results/step4/charts/04_pareto_candidates_three_banks.png
# AFTER FINAL_K_BY_BANK IS SET AND SCRIPT IS RERUN:
# results/step4/step4_final_model_summary.csv
# results/step4/step4_final_topic_concepts.csv
# results/step4/step4_final_topic_signatures.csv
# results/step4/step4_final_document_topic_assignments.csv
# results/step4/step4_final_topic_prevalence.csv
# results/step4/step4_final_topic_by_resolution.csv
# results/step4/step4_final_representative_complaints.csv
# results/step4/charts/04_final_topic_and_resolution_[BANK].png

# OTHER: results/step4/step4_statistics_and_chart_explanations.csv
#        results/step4/step4_config.json
#        results/step4/models/
