# -*- coding: utf-8 -*-

"""
=====================================================================
MERKEZİ PROJE YAPILANDIRMASI
=====================================================================

Bankacılık Şikayet Analizi

Veri Kaynağı:
    Şikayetvar

Veri Dönemi:
    01.01.2026 – 31.08.2026

Bankalar:
    VakıfBank
    İş Bankası
    Kuveyt Türk
=====================================================================
"""


# =====================================================================
# GENEL
# =====================================================================

RANDOM_STATE = 42


# =====================================================================
# ANALİZ DÖNEMİ
# =====================================================================

ANALIZ_BASLANGIC = "2026-01-01"

ANALIZ_BITIS = "2026-08-31"

ANALIZ_DONEMI = "Ocak–Ağustos 2026"


# =====================================================================
# HAM VERİ DOSYALARI
# =====================================================================

# Yalnızca "_new.csv" veri setleri kullanılacaktır.

VERI_DOSYALARI = {

    "VakifBank":
        "data/raw/vakifbank_2026_new.csv",

    "IsBank":
        "data/raw/is-bankasi_2026_new.csv",

    "KuveytTurk":
        "data/raw/kuveyt-turk_2026_new.csv",
}


BIRLESIK_HAM_VERI = (
    "data/processed/"
    "veri_ham_birlesmis.csv"
)


EDA_VERI = (
    "data/processed/"
    "veri_eda.csv"
)


TEMIZ_VERI = (
    "data/processed/"
    "veri_temiz.csv"
)


LDA_VERI = (
    "data/processed/"
    "veri_lda.csv"
)


# =====================================================================
# BANKA TANIMLARI
# =====================================================================

BANKA_ADLARI = {

    "VakifBank":
        "VakıfBank",

    "IsBank":
        "İş Bankası",

    "KuveytTurk":
        "Kuveyt Türk",
}


BANKA_SIRASI = [

    "VakifBank",
    "IsBank",
    "KuveytTurk",
]


# =====================================================================
# TEMEL DEĞİŞKENLER
# =====================================================================

ID_COLUMN = "id"

DATE_COLUMN = "date"

TEXT_COLUMN = "full_text"

TITLE_COLUMN = "title"

TARGET_COLUMN = "is_resolved"

SATISFACTION_COLUMN = "satisfaction"

VIEW_COLUMN = "view_count"

REPLY_COLUMN = "company_reply"

KEYWORD_COLUMN = "keywords"


# =====================================================================
# HEDEF DEĞİŞKEN
# =====================================================================

POSITIVE_CLASS = "Çözüldü"

NEGATIVE_CLASS = "Çözülmedi"


TARGET_MAP = {

    "Çözülmedi": 0,

    "Çözüldü": 1,
}


# =====================================================================
# SATISFACTION
# =====================================================================

SATISFACTION_MIN = 1

SATISFACTION_MAX = 5


# Satisfaction ordinal 1–5 değişkenidir.
# Ana betimleyici ölçüler:
#     Medyan
#     IQR

SATISFACTION_PRIMARY_SUMMARY = "median"


# =====================================================================
# METİN ÖN İŞLEME
# =====================================================================

NLTK_STOPWORDS_FILE = (
    "data/resources/"
    "stopwords_nltk_tr.txt"
)


CUSTOM_STOPWORDS_FILE = (
    "data/resources/"
    "stopwords_custom_tr.txt"
)


MIN_TOKEN_LENGTH = 2

MIN_DOCUMENT_TOKENS = 3


# =====================================================================
# LDA
# =====================================================================

LDA_KONU_MIN = 3

LDA_KONU_MAX = 10


LDA_KONU_ARALIK = range(
    LDA_KONU_MIN,
    LDA_KONU_MAX + 1,
)


LDA_PASSES = 20

LDA_ITERATIONS = 100

LDA_ALPHA = "auto"

LDA_ETA = "auto"


MIN_KELIME_FREQ = 3

MAX_KELIME_ORAN = 0.85


# =====================================================================
# TF-IDF
# =====================================================================

TFIDF_MAX_FEATURES = 10000

TFIDF_NGRAM_RANGE = (
    1,
    2,
)

TFIDF_MIN_DF = 2

TFIDF_MAX_DF = 0.95


# =====================================================================
# MACHINE LEARNING
# =====================================================================

TEST_SIZE = 0.20

CV_FOLD = 5


ML_MODELLERI = [

    "Logistic Regression",

    "Random Forest",

    "Linear SVM",
]


# =====================================================================
# META FEATURES
# =====================================================================

# Bu değişkenler ADIM 5'te ayrıca değerlendirilecektir.
#
# Özellikle view_count ve company_reply zaman içinde oluşabildiğinden,
# tahmin senaryosuna göre leakage riski kontrol edilmelidir.

ADAY_META_FEATURES = [

    "token_uzunluk",

    "view_count",

    "company_reply",
]


# =====================================================================
# POTANSİYEL TARGET LEAKAGE
# =====================================================================

# Bu sütunlar çözüm sonucunu veya çözüm sonrası süreci
# doğrudan/dolaylı biçimde içerebilir.
#
# Resolution prediction modeline otomatik olarak verilmez.

POTANSIYEL_LEAKAGE_COLUMNS = [

    "resolve_status_code",

    "resolution_type",

    "stage",

    "answered",

    "company_reply_count",
]


# =====================================================================
# ÇIKTI KLASÖRLERİ
# =====================================================================

CIKTI_FIGURLER = (
    "results/figures/"
)


CIKTI_RAPORLAR = (
    "results/reports/"
)


CIKTI_LDA = (
    "results/lda/"
)


CIKTI_ML = (
    "results/ml/"
)


MODEL_LDA = (
    "models/lda/"
)


MODEL_ML = (
    "models/ml/"
)
