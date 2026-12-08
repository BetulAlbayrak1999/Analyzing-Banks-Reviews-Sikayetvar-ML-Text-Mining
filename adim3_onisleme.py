# -*- coding: utf-8 -*-

"""
===============================================================================
STEP 3 — SEMANTIC CONCEPT PREPARATION FOR TOPIC MODELING
Keywords-Guided + Full-Text-Supported Controlled Concept Extraction
===============================================================================

THESIS:
Bankacılık Sektöründe Çevrimiçi Müşteri Şikayetlerinin Metin Madenciliği
ve Makine Öğrenmesi Teknikleri ile İncelenmesi:
Kuveyt Türk, VakıfBank ve İş Bankası Üzerine Karşılaştırmalı Bir Araştırma

ANALYSIS PERIOD:
01 January 2026 – 31 August 2026

===============================================================================
1. PURPOSE OF STEP 3
===============================================================================

Step 3 does NOT fit the LDA model.

Its purpose is to construct a cleaner, semantically meaningful document
representation that will later be used by LDA in Step 4.

The main methodological problem is that neither raw full_text nor raw keywords
should be passed directly to LDA without careful preparation.

For example, source keywords may contain:

    talep
    yapamıyorum
    işlem
    hesap
    banka
    çalışan
    sonuç
    kesinti
    ödeme
    faiz
    ekstre
    iptal edildi

These expressions may be frequent, but frequency alone does not make them
useful topic indicators.

For this thesis, a useful topic concept should preferably describe a
recognizable banking:

    - product
    - service
    - transaction
    - channel
    - complaint/problem type

Examples:

    kredi_kartı
    kart_aidatı
    aidat_iadesi
    kart_iptali
    mobil_bankacılık
    internet_bankacılığı
    hesap_blokesi
    atm_para_yatırma
    atm_para_çekme
    kredi_başvurusu
    kredi_reddi
    borç_yapılandırma
    sigorta_iadesi
    şüpheli_işlem

===============================================================================
2. DIFFERENCE BETWEEN full_text, keywords AND lda_concepts
===============================================================================

A) full_text
-------------------------------------------------------------------------------

full_text is the complete natural-language complaint written by the customer.

Example:

    "Kredi kartımdan 1000 TL yıllık üyelik ücreti kesildi.
     Ücretin iadesini istiyorum."

This contains valuable semantic information, but also contains many elements
that should not independently define an LDA topic:

    1000 TL
    kesildi
    istiyorum
    ücret

Therefore, full_text is treated as the PRIMARY TEXTUAL EVIDENCE, but the whole
raw text is NOT directly passed to LDA in this methodology.


B) keywords
-------------------------------------------------------------------------------

keywords are source/platform-provided descriptors associated with a complaint.

Example:

    kredi kartı
    kesinti
    talep
    iade
    ödeme

These keywords are useful because they provide semantic hints.

However, they are NOT automatically accepted as topic variables.

For example:

    talep
    kesinti
    ödeme

are too broad when they appear alone.

Therefore, keywords are used as a SECONDARY SEMANTIC GUIDE.


C) lda_concepts
-------------------------------------------------------------------------------

lda_concepts is the final controlled semantic representation created in
Step 3.

For the example above:

FULL TEXT:

    "Kredi kartımdan 1000 TL yıllık üyelik ücreti kesildi.
     Ücretin iadesini istiyorum."

SOURCE KEYWORDS:

    kredi kartı
    kesinti
    talep
    iade

FINAL LDA CONCEPTS:

    kredi_kartı
    kart_aidatı
    aidat_iadesi

Therefore:

    full_text
        = original textual evidence

    keywords
        = supporting source metadata

    lda_concepts
        = controlled topic-modeling representation

Step 4 will use:

    lda_concepts

NOT:

    raw full_text

and NOT:

    raw keywords

===============================================================================
3. WHY THIS APPROACH IS USED
===============================================================================

Turkish is morphologically rich.

For example:

    kart
    kartı
    kartım
    kartımdan
    kartıma

and:

    borç
    borcu
    borcum
    borcumu
    borcumun

can represent the same underlying concept.

Aggressive stemming can reduce this variation, but it can also damage
interpretability.

Because topic interpretation is especially important in this thesis,
Step 3 uses CONTROLLED CONCEPT EXTRACTION rather than aggressive stemming.

The goal is not merely to reduce words.

The goal is to map linguistic expressions to interpretable banking concepts.

===============================================================================
4. GENERAL WORDS ARE NOT TOPICS
===============================================================================

The following types of expressions are NOT retained as standalone LDA
concepts:

    talep
    yapamıyorum
    işlem
    hesap
    banka
    çalışan
    sonuç
    sorun

and in this updated version:

    kesinti
    ödeme
    faiz
    ekstre
    iptal edildi
    iade

These expressions may still contribute to the detection of a MORE SPECIFIC
concept.

For example:

    "kart aidatı kesildi"
        -> kart_aidatı

    "aidat iadesi"
        -> aidat_iadesi

    "kart iptal edildi"
        -> kart_iptali

    "fatura ödeme"
        -> fatura_ödemesi

    "otomatik ödeme"
        -> otomatik_ödeme

    "kredi faiz oranı"
        -> kredi_faizi

Therefore:

    "ödeme" alone      -> NOT retained
    "otomatik ödeme"   -> retained

    "faiz" alone       -> NOT retained
    "kredi faizi"      -> retained

    "iade" alone       -> NOT retained
    "aidat iadesi"     -> retained

===============================================================================
5. MONEY AMOUNTS
===============================================================================

Specific monetary values do not define complaint topics.

Examples:

    1000 TL
    250 TL
    5.000 TL
    1.500,50 TL

are NOT retained as LDA concepts.

The topic should describe what happened, not the exact amount.

For example:

    "Kredi kartımdan 1000 TL yıllık kart ücreti kesildi."

should contribute:

    kredi_kartı
    kart_aidatı

NOT:

    1000_tl

===============================================================================
6. CONCEPT EXTRACTION PROCESS
===============================================================================

For every complaint:

STEP A
    Read original source keywords.

STEP B
    Remove generic / weak standalone source keywords.

STEP C
    Map meaningful keyword phrases to controlled banking concepts.

STEP D
    Search full_text for predefined meaningful banking expressions.

STEP E
    Convert different linguistic forms into one canonical concept.

Example:

    yıllık kart ücreti
    yıllık üyelik ücreti
    kredi kartı aidatı

all become:

    kart_aidatı

STEP F
    Combine concepts derived from keywords and full_text.

STEP G
    Remove duplicate concepts within the same complaint.

STEP H
    Require at least two meaningful concepts for the primary LDA dataset.

===============================================================================
7. IMPORTANT METHODOLOGICAL LIMITATION
===============================================================================

This is a controlled dictionary-based concept extraction method.

Therefore, the researcher defines the semantic concept dictionary.

This improves interpretability, but the dictionary must be:

    - documented,
    - consistently applied,
    - audited,
    - and not changed according to whether a complaint was resolved.

Resolution status is NEVER used to determine which concepts are extracted.

This prevents outcome-driven preprocessing.

===============================================================================
8. STEP 3 DOES NOT PERFORM
===============================================================================

Step 3 performs NO:

    - LDA fitting
    - topic-number selection
    - coherence optimization
    - hypothesis testing
    - p-values
    - TF-IDF fitting
    - classification model fitting

LDA belongs to Step 4.

Machine learning belongs to Step 5.

Inferential statistics belong to Step 6.

===============================================================================
INPUT
===============================================================================

results/step2/step2_analysis_dataset.csv

===============================================================================
"""


# =============================================================================
# 1. IMPORT LIBRARIES
# =============================================================================

from pathlib import Path
from collections import Counter
import json
import re
import unicodedata
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


# =============================================================================
# 2. CONFIGURATION
# =============================================================================

INPUT_FILE = Path(
    "results/step2/step2_analysis_dataset.csv"
)

RESULTS_DIR = Path(
    "results/step3"
)

CHARTS_DIR = RESULTS_DIR / "charts"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHARTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


ANALYSIS_START = pd.Timestamp("2026-01-01")
ANALYSIS_END = pd.Timestamp("2026-08-31")


BANK_ORDER = [
    "VakıfBank",
    "İş Bankası",
    "Kuveyt Türk",
]


RESOLUTION_ORDER = [
    "Çözülmedi",
    "Çözüldü",
]


MIN_LDA_CONCEPTS = 2


# =============================================================================
# 3. TURKISH TEXT FUNCTIONS
# =============================================================================

def turkish_lower(text):

    if pd.isna(text):
        return ""

    text = str(text)

    return (
        text
        .replace("İ", "i")
        .replace("I", "ı")
        .lower()
    )


def matching_form(text):
    """
    Creates an ASCII-like matching representation.

    IMPORTANT:
    This is used ONLY for phrase matching.
    Final Turkish concept labels are preserved.
    """

    text = turkish_lower(text)

    replacements = {
        "ç": "c",
        "ğ": "g",
        "ı": "i",
        "ö": "o",
        "ş": "s",
        "ü": "u",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    text = unicodedata.normalize(
        "NFKC",
        text
    )

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


def normalize_phrase(text):

    if text is None:
        return ""

    text = turkish_lower(text)

    text = unicodedata.normalize(
        "NFKC",
        text
    )

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    text = re.sub(
        r"<[^>]+>",
        " ",
        text
    )

    text = re.sub(
        r"[^a-zA-ZçğıöşüÇĞİÖŞÜ0-9\s\-]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


def is_missing_value(value):

    if pd.isna(value):
        return True

    value = str(value).strip().lower()

    return value in {
        "",
        "nan",
        "none",
        "null",
        "nat",
        "[]",
        "{}",
    }


# =============================================================================
# 4. GENERIC / WEAK SOURCE KEYWORDS
# =============================================================================
#
# These expressions are NOT accepted as standalone topic concepts.
#
# This includes the additional weak concepts identified during manual review:
#
# kesinti
# ödeme
# faiz
# ekstre
# iptal edildi
# iade
#
# They can still participate in MORE SPECIFIC concept patterns.
# =============================================================================

GENERIC_SOURCE_KEYWORDS = {

    # Generic complaint language
    "talep",
    "talebi",
    "talebim",
    "talebimi",

    "yapamıyorum",
    "yapılamıyor",
    "yapamadım",

    "sorun",
    "sorunu",
    "sorunum",

    "sonuç",
    "sonucu",

    "çözüm",

    "şikayet",
    "şikayetim",

    "mağdur",
    "mağduriyet",

    "bilgi",
    "bilgilendirme",

    "beklemede",
    "bekliyorum",

    "uygulaması",

    # Broad banking nouns
    "işlem",
    "işlemi",

    "hesap",
    "hesabı",
    "hesabım",

    "banka",
    "bankadan",
    "bankaya",
    "bankanın",

    "çalışan",
    "personel",

    "müşteri",

    # Newly excluded broad concepts
    "kesinti",
    "kesildi",
    "kesintisi",

    "ödeme",
    "ödemesi",
    "ödemeyi",

    "faiz",
    "faizi",
    "faiz oranı",

    "ekstre",

    "iade",
    "iadesi",
    "iade talebi",

    "iptal",
    "iptal edildi",

    # Generic verbs
    "alamıyorum",
    "olamıyorum",
    "edemiyorum",
    "istiyorum",
    "verilmiyor",
    "gelmedi",
    "olmadı",
    "bulunmuyor",
    "görünmüyor",

    # Generic context
    "konu",
    "konuda",
    "durum",
    "durumu",
    "şekilde",
    "hakkında",
    "ilgili",
    "nedeniyle",
    "sonrasında",
    "öncesinde",
    "tekrar",
    "aynı",
    "herhangi",
    "hiçbir",
    "numarası",
    "adına",

    # Generic source expressions
    "tarafından",
    "tarafıma",

    # Common vague platform expressions
    "işleminizi gerçekleştiremiyoruz",
    "işleminiz gerçekleştirilemiyor",
    "işlemi gerçekleştiremiyorum",
    "işlem gerçekleştirilemiyor",

    "kredi kullanamıyorum",
    "kredi kullanilmiyor",
}


GENERIC_MATCH_SET = {
    matching_form(x)
    for x in GENERIC_SOURCE_KEYWORDS
}


# =============================================================================
# 5. CONTROLLED BANKING CONCEPT DICTIONARY
# =============================================================================
#
# IMPORTANT:
#
# We now favor SPECIFIC concepts.
#
# Generic standalone concepts such as:
#
#     ödeme
#     kesinti
#     faiz
#     ekstre
#     iade
#
# have deliberately been removed.
#
# =============================================================================

CONCEPT_PATTERNS = {

    # =========================================================================
    # CARDS
    # =========================================================================

    "kredi_kartı": [
        "kredi kartı",
        "kredi kartim",
        "kredi kartım",
        "kredi karti",
        "kredi kartımdan",
        "kredi kartimdan",
    ],

    "banka_kartı": [
        "banka kartı",
        "banka kartım",
        "banka karti",
        "debit kart",
    ],

    "kart_aidatı": [
        "kart aidatı",
        "kart aidati",
        "kredi kartı aidatı",
        "kredi karti aidati",
        "yıllık kart ücreti",
        "yillik kart ucreti",
        "yıllık üyelik ücreti",
        "yillik uyelik ucreti",
        "kart üyelik ücreti",
        "kart uyelik ucreti",
        "yıllık aidat",
        "yillik aidat",
    ],

    "aidat_iadesi": [
        "aidat iadesi",
        "aidatın iadesi",
        "aidatin iadesi",
        "kart aidatı iade",
        "kart aidati iade",
        "üyelik ücreti iade",
        "uyelik ucreti iade",
    ],

    "kart_iptali": [
        "kart iptali",
        "kartımı iptal",
        "kartimi iptal",
        "kart iptal edildi",
        "kart kapatma",
        "kartımı kapat",
        "kartimi kapat",
    ],

    "kart_teslimatı": [
        "kart teslim",
        "kart teslimatı",
        "kart teslimati",
        "kartım gelmedi",
        "kartim gelmedi",
        "kart ulaşmadı",
        "kart ulasmadi",
        "kart gönderilmedi",
        "kart gonderilmedi",
        "kurye teslim",
    ],

    "kart_limiti": [
        "kart limiti",
        "kredi kartı limiti",
        "kredi karti limiti",
        "limit artır",
        "limit arttır",
        "limit artir",
        "limit düşür",
        "limit dusur",
    ],

    "kart_blokesi": [
        "kart bloke",
        "kartım bloke",
        "kartim bloke",
        "kart blokesi",
        "kart bloke edildi",
    ],

    "kart_şifresi": [
        "kart şifresi",
        "kart sifresi",
        "kart şifrem",
        "kart sifrem",
        "pin kodu",
    ],

    "sanal_kart": [
        "sanal kart",
    ],

    "temassız_ödeme": [
        "temassız ödeme",
        "temassiz odeme",
        "temassız işlem",
        "temassiz islem",
    ],


    # =========================================================================
    # REFUND / FEE TYPES
    # =========================================================================

    "ücret_iadesi": [
        "ücret iadesi",
        "ucret iadesi",
        "ücretin iadesi",
        "ucretin iadesi",
        "ücretimi iade",
        "ucretimi iade",
    ],

    "para_iadesi": [
        "para iadesi",
        "paramı iade",
        "parami iade",
        "para geri ödeme",
        "para geri odeme",
    ],

    "komisyon_ücreti": [
        "komisyon ücreti",
        "komisyon ucreti",
        "işlem komisyonu",
        "islem komisyonu",
    ],

    "haksız_kesinti": [
        "haksız kesinti",
        "haksiz kesinti",
        "izinsiz kesinti",
        "habersiz kesinti",
    ],


    # =========================================================================
    # PAYMENT TYPES
    # =========================================================================

    "fatura_ödemesi": [
        "fatura ödeme",
        "fatura odeme",
        "fatura ödemesi",
        "fatura odemesi",
    ],

    "otomatik_ödeme": [
        "otomatik ödeme",
        "otomatik odeme",
        "otomatik ödeme talimatı",
        "otomatik odeme talimati",
    ],

    "kredi_kartı_ödemesi": [
        "kredi kartı ödemesi",
        "kredi karti odemesi",
        "kart borcu ödeme",
        "kart borcu odeme",
    ],

    "taksitlendirme": [
        "taksitlendirme",
        "borç taksitlendirme",
        "borc taksitlendirme",
        "harcama taksitlendirme",
    ],


    # =========================================================================
    # ATM
    # =========================================================================

    "atm_para_yatırma": [
        "atm para yatır",
        "atm para yatir",
        "atm ye para yatır",
        "atm ye para yatir",
        "atm den para yatır",
        "atm den para yatir",
        "para yatırma işlemi",
        "para yatirma islemi",
    ],

    "atm_para_çekme": [
        "atm para çek",
        "atm para cek",
        "atm den para çek",
        "atm den para cek",
        "para çekme işlemi",
        "para cekme islemi",
        "nakit çekme",
        "nakit cekme",
    ],

    "atm_para_sıkışması": [
        "atm para sıkış",
        "atm para sikis",
        "para sıkıştı",
        "para sikisti",
        "atm paramı yuttu",
        "atm parami yuttu",
        "atm para yuttu",
    ],

    "atm_kart_yutma": [
        "atm kartımı yuttu",
        "atm kartimi yuttu",
        "kartı yuttu",
        "karti yuttu",
        "atm kart yuttu",
    ],


    # =========================================================================
    # TRANSFERS
    # =========================================================================

    "eft_transferi": [
        "eft işlemi",
        "eft islemi",
        "eft transfer",
        "eft gönder",
        "eft gonder",
    ],

    "havale_transferi": [
        "havale işlemi",
        "havale islemi",
        "havale gönder",
        "havale gonder",
    ],

    "fast_transferi": [
        "fast işlemi",
        "fast islemi",
        "fast transfer",
        "fast gönder",
        "fast gonder",
    ],

    "uluslararası_transfer": [
        "swift işlemi",
        "swift islemi",
        "swift transfer",
        "uluslararası transfer",
        "uluslararasi transfer",
        "yurt dışı transfer",
        "yurt disi transfer",
    ],

    "para_transferi": [
        "para transferi",
        "para gönderme",
        "para gonderme",
    ],


    # =========================================================================
    # ACCOUNT
    # =========================================================================

    "hesap_blokesi": [
        "hesap bloke",
        "hesabım bloke",
        "hesabim bloke",
        "hesap blokesi",
        "hesaba bloke",
        "hesabıma bloke",
        "hesabima bloke",
    ],

    "hesap_kapatma": [
        "hesap kapatma",
        "hesabımı kapat",
        "hesabimi kapat",
        "hesap kapat",
    ],

    "vadeli_hesap": [
        "vadeli hesap",
        "vadeli mevduat",
    ],

    "vadesiz_hesap": [
        "vadesiz hesap",
    ],

    "maaş_hesabı": [
        "maaş hesabı",
        "maas hesabi",
        "maaş müşterisi",
        "maas musterisi",
    ],


    # =========================================================================
    # CREDIT / LOAN
    # =========================================================================

    "ihtiyaç_kredisi": [
        "ihtiyaç kredisi",
        "ihtiyac kredisi",
        "tüketici kredisi",
        "tuketici kredisi",
    ],

    "konut_kredisi": [
        "konut kredisi",
        "mortgage kredisi",
    ],

    "taşıt_kredisi": [
        "taşıt kredisi",
        "tasit kredisi",
        "araç kredisi",
        "arac kredisi",
    ],

    "kredi_başvurusu": [
        "kredi başvurusu",
        "kredi basvurusu",
        "kredi başvurum",
        "kredi basvurum",
        "krediye başvur",
        "krediye basvur",
    ],

    "kredi_reddi": [
        "kredi redd",
        "kredi red",
        "kredim reddedildi",
        "kredi başvurusu redd",
        "kredi basvurusu redd",
        "kredi kullanamıyorum",
        "kredi kullanamiyorum",
    ],

    "kredi_borcu": [
        "kredi borcu",
        "kredi borcum",
    ],

    "borç_yapılandırma": [
        "borç yapılandır",
        "borc yapilandir",
        "borç yapılandırma",
        "borc yapilandirma",
        "kredi yapılandırma",
        "kredi yapilandirma",
    ],

    "kredi_faizi": [
        "kredi faizi",
        "kredi faiz oranı",
        "kredi faiz orani",
    ],

    "mevduat_faizi": [
        "mevduat faizi",
        "mevduat faiz oranı",
        "mevduat faiz orani",
        "vadeli hesap faizi",
    ],


    # =========================================================================
    # DIGITAL BANKING
    # =========================================================================

    "mobil_bankacılık": [
        "mobil bankacılık",
        "mobil bankacilik",
        "mobil uygulama",
        "mobil şube",
        "mobil sube",
    ],

    "internet_bankacılığı": [
        "internet bankacılığı",
        "internet bankaciligi",
        "internet şubesi",
        "internet subesi",
    ],

    "mobil_giriş_sorunu": [
        "mobil giriş yapamıyorum",
        "mobil giris yapamiyorum",
        "mobil uygulamaya giremiyorum",
        "mobil bankacılığa giremiyorum",
        "mobil bankaciliga giremiyorum",
    ],

    "internet_giriş_sorunu": [
        "internet bankacılığına giremiyorum",
        "internet bankaciligina giremiyorum",
        "internet şubesine giremiyorum",
        "internet subesine giremiyorum",
    ],

    "şifre_sorunu": [
        "şifre alamıyorum",
        "sifre alamiyorum",
        "şifre yenile",
        "sifre yenile",
        "şifrem bloke",
        "sifrem bloke",
        "şifremi unuttum",
        "sifremi unuttum",
    ],

    "sms_doğrulama": [
        "sms doğrulama",
        "sms dogrulama",
        "doğrulama kodu",
        "dogrulama kodu",
        "sms kodu",
        "tek kullanımlık şifre",
        "tek kullanimlik sifre",
    ],


    # =========================================================================
    # CUSTOMER SERVICE / BRANCH
    # =========================================================================

    "müşteri_hizmetleri": [
        "müşteri hizmetleri",
        "musteri hizmetleri",
        "çağrı merkezi",
        "cagri merkezi",
    ],

    "müşteri_temsilcisi": [
        "müşteri temsilcisi",
        "musteri temsilcisi",
    ],

    "şube_hizmeti": [
        "şube hizmet",
        "sube hizmet",
        "şube çalışan",
        "sube calisan",
        "şube personel",
        "sube personel",
    ],


    # =========================================================================
    # INSURANCE
    # =========================================================================

    "hayat_sigortası": [
        "hayat sigortası",
        "hayat sigortasi",
    ],

    "kredi_sigortası": [
        "kredi sigortası",
        "kredi sigortasi",
    ],

    "sigorta_iadesi": [
        "sigorta iadesi",
        "sigorta ücret iadesi",
        "sigorta ucret iadesi",
        "sigorta primi iade",
    ],

    "izinsiz_sigorta": [
        "izinsiz sigorta",
        "onaysız sigorta",
        "onaysiz sigorta",
        "habersiz sigorta",
    ],


    # =========================================================================
    # CAMPAIGN / REWARD
    # =========================================================================

    "kampanya_puanı": [
        "kampanya puanı",
        "kampanya puani",
        "kampanya kapsamında puan",
        "kampanya kapsaminda puan",
        "kampanya ödülü",
        "kampanya odulu",
    ],

    "worldpuan": [
        "worldpuan",
        "world puan",
    ],

    "kart_puanı": [
        "kart puanı",
        "kart puani",
        "bonus puan",
    ],


    # =========================================================================
    # SECURITY / UNAUTHORIZED TRANSACTIONS
    # =========================================================================

    "şüpheli_işlem": [
        "şüpheli işlem",
        "supheli islem",
        "şüpheli harcama",
        "supheli harcama",
    ],

    "izinsiz_işlem": [
        "izinsiz işlem",
        "izinsiz islem",
        "onaysız işlem",
        "onaysiz islem",
        "bilgim dışında işlem",
        "bilgim disinda islem",
    ],

    "izinsiz_kart_harcaması": [
        "bilgim dışında kart",
        "bilgim disinda kart",
        "kartımdan bilgim dışında",
        "kartimdan bilgim disinda",
        "onaysız kart harcaması",
        "onaysiz kart harcamasi",
    ],

    "dolandırıcılık": [
        "dolandırıcılık",
        "dolandiricilik",
        "dolandırıldım",
        "dolandirildim",
    ],


    # =========================================================================
    # LEGAL / COLLECTION
    # =========================================================================

    "icra_takibi": [
        "icra takibi",
        "icra dosyası",
        "icra dosyasi",
        "icraya verildi",
    ],

    "haciz": [
        "hesap haczi",
        "maaş haczi",
        "maas haczi",
        "haciz işlemi",
        "haciz islemi",
    ],

    "yasal_takip": [
        "yasal takip",
        "borç takibi",
        "borc takibi",
    ],


    # =========================================================================
    # INVESTMENT / FX
    # =========================================================================

    "döviz_kuru": [
        "döviz kuru",
        "doviz kuru",
        "kur farkı",
        "kur farki",
    ],

    "yatırım_hesabı": [
        "yatırım hesabı",
        "yatirim hesabi",
    ],

    "yatırım_fonu": [
        "yatırım fonu",
        "yatirim fonu",
        "fon alımı",
        "fon alimi",
        "fon satımı",
        "fon satimi",
    ],

    "altın_hesabı": [
        "altın hesabı",
        "altin hesabi",
        "altın alımı",
        "altin alimi",
    ],


    # =========================================================================
    # POS / PROVISION
    # =========================================================================

    "pos_işlemi": [
        "pos işlemi",
        "pos islemi",
        "pos cihazı",
        "pos cihazi",
    ],

    "bekleyen_provizyon": [
        "bekleyen provizyon",
        "provizyonda bekliyor",
        "provizyon bekliyor",
    ],
}


# =============================================================================
# 6. NORMALIZE CONCEPT PATTERNS ONCE
# =============================================================================

NORMALIZED_CONCEPT_PATTERNS = {

    concept: list(
        dict.fromkeys(
            matching_form(pattern)
            for pattern in patterns
        )
    )

    for concept, patterns
    in CONCEPT_PATTERNS.items()
}


# =============================================================================
# 7. PARSE SOURCE KEYWORDS
# =============================================================================

def parse_raw_keywords(value):

    if is_missing_value(value):
        return []

    raw = str(value).strip()

    raw = raw.strip(
        "[]{}"
    )

    raw = (
        raw
        .replace('"', "")
        .replace("'", "")
    )

    parts = re.split(
        r"[;,|]+",
        raw
    )

    output = []

    for part in parts:

        part = normalize_phrase(
            part
        )

        if part:
            output.append(
                part
            )

    return list(
        dict.fromkeys(
            output
        )
    )


# =============================================================================
# 8. MONEY AMOUNT DETECTION
# =============================================================================
#
# Examples removed from standalone keyword consideration:
#
# 1000 TL
# 1.000 TL
# 1.000,50 TL
# 250₺
# 500 lira
#
# =============================================================================

MONEY_PATTERN = re.compile(
    r"^\s*"
    r"(?:\d{1,3}(?:[.\s]\d{3})*|\d+)"
    r"(?:,\d{1,2})?"
    r"\s*"
    r"(?:tl|₺|try|lira|türk lirası)?"
    r"\s*$",
    flags=re.IGNORECASE
)


def is_money_amount(text):

    if not text:
        return False

    normalized = turkish_lower(
        str(text)
    )

    return bool(
        MONEY_PATTERN.fullmatch(
            normalized
        )
    )


# =============================================================================
# 9. MAP ONE SOURCE KEYWORD TO CONTROLLED CONCEPTS
# =============================================================================

def map_keyword_to_concepts(keyword):

    normalized = normalize_phrase(
        keyword
    )

    if not normalized:
        return []

    # -------------------------------------------------------------------------
    # Reject money amounts
    # -------------------------------------------------------------------------

    if is_money_amount(
        normalized
    ):
        return []


    match_value = matching_form(
        normalized
    )


    # -------------------------------------------------------------------------
    # Reject known generic standalone source keywords
    # -------------------------------------------------------------------------

    if match_value in GENERIC_MATCH_SET:
        return []


    detected = []


    # -------------------------------------------------------------------------
    # Controlled concept mapping
    # -------------------------------------------------------------------------

    for concept, patterns in NORMALIZED_CONCEPT_PATTERNS.items():

        for pattern in patterns:

            regex = (
                r"(?<![a-z0-9])"
                +
                re.escape(pattern)
                +
                r"(?![a-z0-9])"
            )

            if re.search(
                regex,
                match_value
            ):

                detected.append(
                    concept
                )

                break


    # IMPORTANT:
    #
    # If no controlled concept is detected, we DO NOT automatically preserve
    # the original keyword.
    #
    # This is the major methodological change.
    #
    # Previously, arbitrary multi-word source keywords could survive.
    # That produced concepts such as:
    #
    #     iptal edildi
    #     işleminizi gerçekleştiremiyoruz
    #
    # Now only controlled, interpretable banking concepts survive.

    return list(
        dict.fromkeys(
            detected
        )
    )


# =============================================================================
# 10. EXTRACT CONCEPTS FROM SOURCE KEYWORDS
# =============================================================================

def extract_source_keyword_concepts(value):

    raw_keywords = parse_raw_keywords(
        value
    )

    concepts = []

    for keyword in raw_keywords:

        concepts.extend(
            map_keyword_to_concepts(
                keyword
            )
        )

    return list(
        dict.fromkeys(
            concepts
        )
    )


# =============================================================================
# 11. EXTRACT CONCEPTS FROM FULL TEXT
# =============================================================================

def extract_full_text_concepts(text):

    if is_missing_value(text):
        return []

    normalized_text = matching_form(
        text
    )

    if not normalized_text:
        return []

    detected = []


    for concept, patterns in NORMALIZED_CONCEPT_PATTERNS.items():

        for pattern in patterns:

            regex = (
                r"(?<![a-z0-9])"
                +
                re.escape(pattern)
                +
                r"(?![a-z0-9])"
            )

            if re.search(
                regex,
                normalized_text
            ):

                detected.append(
                    concept
                )

                break


    return list(
        dict.fromkeys(
            detected
        )
    )


# =============================================================================
# 12. COMBINE CONCEPT SOURCES
# =============================================================================

def combine_concepts(
    source_concepts,
    full_text_concepts
):

    combined = (
        list(source_concepts)
        +
        list(full_text_concepts)
    )

    return list(
        dict.fromkeys(
            combined
        )
    )


# =============================================================================
# 13. CONSERVATIVE FULL-TEXT CLEANING FOR STEP 5
# =============================================================================
#
# IMPORTANT:
#
# This is separate from the LDA representation.
#
# For machine learning we preserve substantially more of the original language.
#
# TF-IDF will NOT be fitted here.
# =============================================================================

def clean_full_text_for_ml(text):

    if is_missing_value(text):
        return ""

    text = turkish_lower(
        text
    )

    text = unicodedata.normalize(
        "NFKC",
        text
    )

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    text = re.sub(
        r"\b[\w\.-]+@[\w\.-]+\.\w+\b",
        " ",
        text
    )

    text = re.sub(
        r"<[^>]+>",
        " ",
        text
    )

    text = re.sub(
        r"@\w+",
        " ",
        text
    )

    text = re.sub(
        r"[\r\n\t]+",
        " ",
        text
    )

    text = re.sub(
        r"[^a-zA-Zçğıöşü0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# =============================================================================
# 14. READ STEP 2 DATA
# =============================================================================

print("=" * 80)
print("STEP 3 — SEMANTIC CONCEPT PREPARATION")
print("=" * 80)


if not INPUT_FILE.exists():

    raise FileNotFoundError(
        f"\nInput file was not found:\n"
        f"{INPUT_FILE}\n"
    )


df = pd.read_csv(
    INPUT_FILE,
    encoding="utf-8-sig",
    low_memory=False
)


print(
    f"\nInput: {INPUT_FILE}"
)

print(
    f"Rows: {len(df):,}"
)


# =============================================================================
# 15. VALIDATE REQUIRED COLUMNS
# =============================================================================

REQUIRED_COLUMNS = [
    "id",
    "date",
    "bank",
    "full_text",
    "keywords",
    "is_resolved",
]


missing_columns = [
    column
    for column in REQUIRED_COLUMNS
    if column not in df.columns
]


if missing_columns:

    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# =============================================================================
# 16. VALIDATE DATE
# =============================================================================

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)


valid_date = (
    df["date"].notna()
    &
    df["date"].between(
        ANALYSIS_START,
        ANALYSIS_END,
        inclusive="both"
    )
)


if not valid_date.all():

    invalid_n = int(
        (~valid_date).sum()
    )

    raise ValueError(
        f"{invalid_n:,} records contain invalid/out-of-period dates."
    )


# =============================================================================
# 17. PRESERVE RESOLUTION STATUS
# =============================================================================

df["resolution"] = (
    df["is_resolved"]
    .astype("string")
    .str.strip()
)


df["valid_resolution"] = (
    df["resolution"]
    .isin(
        RESOLUTION_ORDER
    )
)


# =============================================================================
# 18. PARSE SOURCE KEYWORDS
# =============================================================================

print(
    "\n1/6 Parsing source keywords..."
)


df["source_keywords_raw_parsed"] = (
    df["keywords"]
    .apply(
        parse_raw_keywords
    )
)


df["source_keyword_raw_count"] = (
    df["source_keywords_raw_parsed"]
    .apply(len)
)


# =============================================================================
# 19. EXTRACT CONTROLLED CONCEPTS FROM KEYWORDS
# =============================================================================

print(
    "2/6 Mapping meaningful source keywords..."
)


df["source_keyword_concepts"] = (
    df["keywords"]
    .apply(
        extract_source_keyword_concepts
    )
)


df["source_concept_count"] = (
    df["source_keyword_concepts"]
    .apply(len)
)


# =============================================================================
# 20. EXTRACT CONTROLLED CONCEPTS FROM FULL TEXT
# =============================================================================

print(
    "3/6 Extracting concepts from full_text..."
)


df["full_text_concepts"] = (
    df["full_text"]
    .apply(
        extract_full_text_concepts
    )
)


df["full_text_concept_count"] = (
    df["full_text_concepts"]
    .apply(len)
)


# =============================================================================
# 21. COMBINE FINAL LDA CONCEPTS
# =============================================================================

print(
    "4/6 Building final LDA concept documents..."
)


df["lda_concepts"] = df.apply(

    lambda row:
        combine_concepts(
            row["source_keyword_concepts"],
            row["full_text_concepts"]
        ),

    axis=1
)


df["lda_concept_count"] = (
    df["lda_concepts"]
    .apply(len)
)


df["lda_concept_text"] = (
    df["lda_concepts"]
    .apply(
        lambda concepts:
        " ".join(concepts)
    )
)


df["lda_eligible"] = (
    df["lda_concept_count"]
    >=
    MIN_LDA_CONCEPTS
)


# =============================================================================
# 22. IDENTIFY CONCEPT SOURCE
# =============================================================================

def determine_concept_source(row):

    source_n = row[
        "source_concept_count"
    ]

    text_n = row[
        "full_text_concept_count"
    ]

    if source_n > 0 and text_n > 0:
        return "Keywords + Full text"

    if source_n > 0:
        return "Keywords only"

    if text_n > 0:
        return "Full text only"

    return "No meaningful concept"


df["concept_source"] = df.apply(
    determine_concept_source,
    axis=1
)


# =============================================================================
# 23. PREPARE ML TEXT
# =============================================================================

print(
    "5/6 Preparing full_text for later Step 5..."
)


df["ml_text_clean"] = (
    df["full_text"]
    .apply(
        clean_full_text_for_ml
    )
)


df["ml_word_count"] = (
    df["ml_text_clean"]
    .str.split()
    .apply(len)
)


df["ml_text_available"] = (
    df["ml_word_count"] > 0
)


# =============================================================================
# 24. CONCEPT COVERAGE
# =============================================================================

coverage_rows = []


for bank in BANK_ORDER:

    subset = df.loc[
        df["bank"] == bank
    ]

    total_n = len(
        subset
    )

    source_n = int(
        (
            subset[
                "source_concept_count"
            ] > 0
        ).sum()
    )

    full_text_n = int(
        (
            subset[
                "full_text_concept_count"
            ] > 0
        ).sum()
    )

    any_concept_n = int(
        (
            subset[
                "lda_concept_count"
            ] > 0
        ).sum()
    )

    eligible_n = int(
        subset[
            "lda_eligible"
        ].sum()
    )


    coverage_rows.append({

        "bank":
            bank,

        "total_complaints":
            total_n,

        "meaningful_keyword_concept_n":
            source_n,

        "meaningful_keyword_concept_percent":
            (
                source_n / total_n * 100
                if total_n else np.nan
            ),

        "full_text_concept_n":
            full_text_n,

        "full_text_concept_percent":
            (
                full_text_n / total_n * 100
                if total_n else np.nan
            ),

        "any_meaningful_concept_n":
            any_concept_n,

        "any_meaningful_concept_percent":
            (
                any_concept_n / total_n * 100
                if total_n else np.nan
            ),

        "lda_eligible_n":
            eligible_n,

        "lda_eligible_percent":
            (
                eligible_n / total_n * 100
                if total_n else np.nan
            ),
    })


coverage_summary = pd.DataFrame(
    coverage_rows
)


coverage_summary.to_csv(
    RESULTS_DIR
    / "step3_concept_coverage.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 25. CONCEPT COUNT DESCRIPTIVE SUMMARY
# =============================================================================
#
# Since this is a count distribution that may be skewed:
#
# median + Q1 + Q3 + IQR
#
# are the primary descriptive summaries.
#
# Mean is supplementary only.
# =============================================================================

count_rows = []


for bank in BANK_ORDER:

    x = df.loc[
        df["bank"] == bank,
        "lda_concept_count"
    ]


    if x.empty:
        continue


    q1 = x.quantile(0.25)
    median = x.median()
    q3 = x.quantile(0.75)


    count_rows.append({

        "bank":
            bank,

        "n":
            len(x),

        "minimum":
            x.min(),

        "q1":
            q1,

        "median":
            median,

        "q3":
            q3,

        "iqr":
            q3 - q1,

        "maximum":
            x.max(),

        "mean_supplementary":
            x.mean(),
    })


concept_count_summary = pd.DataFrame(
    count_rows
)


concept_count_summary.to_csv(
    RESULTS_DIR
    / "step3_concept_count_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 26. FINAL CONCEPT FREQUENCY
# =============================================================================
#
# Each concept appears at most once per complaint.
#
# Therefore:
#
# document_frequency_n
#
# means number of complaints containing that concept.
# =============================================================================

frequency_rows = []


for bank in BANK_ORDER:

    subset = df.loc[
        df["bank"] == bank
    ]

    counter = Counter()

    for concepts in subset[
        "lda_concepts"
    ]:

        counter.update(
            concepts
        )


    bank_n = len(
        subset
    )


    for rank, (
        concept,
        count
    ) in enumerate(
        counter.most_common(),
        start=1
    ):

        frequency_rows.append({

            "bank":
                bank,

            "rank":
                rank,

            "concept":
                concept,

            "document_frequency_n":
                count,

            "percent_of_bank_complaints":
                (
                    count / bank_n * 100
                    if bank_n else np.nan
                ),
        })


concept_frequency = pd.DataFrame(
    frequency_rows
)


concept_frequency.to_csv(
    RESULTS_DIR
    / "step3_concept_frequency.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 27. CONCEPT FREQUENCY BY RESOLUTION
# =============================================================================

resolution_rows = []


for bank in BANK_ORDER:

    for status in RESOLUTION_ORDER:

        subset = df.loc[
            (df["bank"] == bank)
            &
            (df["resolution"] == status)
        ]

        counter = Counter()

        for concepts in subset[
            "lda_concepts"
        ]:

            counter.update(
                concepts
            )


        group_n = len(
            subset
        )


        for rank, (
            concept,
            count
        ) in enumerate(
            counter.most_common(),
            start=1
        ):

            resolution_rows.append({

                "bank":
                    bank,

                "resolution_status":
                    status,

                "rank":
                    rank,

                "concept":
                    concept,

                "document_frequency_n":
                    count,

                "resolution_group_n":
                    group_n,

                "percent_of_resolution_group":
                    (
                        count / group_n * 100
                        if group_n else np.nan
                    ),
            })


concept_by_resolution = pd.DataFrame(
    resolution_rows
)


concept_by_resolution.to_csv(
    RESULTS_DIR
    / "step3_concept_frequency_by_resolution.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 28. CREATE HYBRID AUDIT FILE
# =============================================================================
#
# IMPORTANT:
#
# This is the primary manual validation file.
# =============================================================================

audit_columns = [
    "id",
    "bank",
    "resolution",
    "title",
    "full_text",
    "keywords",
    "source_keyword_concepts",
    "full_text_concepts",
    "lda_concepts",
    "lda_concept_count",
    "lda_eligible",
    "concept_source",
]


audit_columns = [
    x
    for x in audit_columns
    if x in df.columns
]


audit = df[
    audit_columns
].copy()


for column in [
    "source_keyword_concepts",
    "full_text_concepts",
    "lda_concepts",
]:

    audit[column] = audit[
        column
    ].apply(
        lambda x:
        json.dumps(
            x,
            ensure_ascii=False
        )
    )


audit.to_csv(
    RESULTS_DIR
    / "step3_hybrid_concept_audit.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 29. CREATE PRIMARY LDA DATASET
# =============================================================================

lda_columns = [
    "id",
    "date",
    "bank",
    "title",
    "full_text",
    "keywords",
    "resolution",
    "valid_resolution",
    "source_keyword_concepts",
    "full_text_concepts",
    "lda_concepts",
    "lda_concept_text",
    "lda_concept_count",
    "concept_source",
]


lda_columns = [
    x
    for x in lda_columns
    if x in df.columns
]


lda_dataset = df.loc[
    df["lda_eligible"],
    lda_columns
].copy()


for column in [
    "source_keyword_concepts",
    "full_text_concepts",
    "lda_concepts",
]:

    lda_dataset[column] = (
        lda_dataset[
            column
        ]
        .apply(
            lambda x:
            json.dumps(
                x,
                ensure_ascii=False
            )
        )
    )


lda_dataset.to_csv(
    RESULTS_DIR
    / "step3_lda_dataset.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 30. CREATE STEP 5 ML DATASET
# =============================================================================

ml_columns = [
    "id",
    "date",
    "bank",
    "title",
    "full_text",
    "ml_text_clean",
    "ml_word_count",
    "resolution",
    "valid_resolution",
    "satisfaction",
    "answered_analysis",
    "company_reply_available",
]


ml_columns = [
    x
    for x in ml_columns
    if x in df.columns
]


ml_dataset = df.loc[
    df["ml_text_available"],
    ml_columns
].copy()


ml_dataset.to_csv(
    RESULTS_DIR
    / "step3_ml_dataset.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 31. SAVE COMPLETE STEP 3 DATASET
# =============================================================================

df_save = df.copy()


for column in [
    "source_keywords_raw_parsed",
    "source_keyword_concepts",
    "full_text_concepts",
    "lda_concepts",
]:

    df_save[column] = (
        df_save[
            column
        ]
        .apply(
            lambda x:
            json.dumps(
                x,
                ensure_ascii=False
            )
        )
    )


df_save.to_csv(
    RESULTS_DIR
    / "step3_analysis_dataset.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 32–34. GROUPED CHARTS — SAME CALCULATIONS, BETTER COMPARISONS
# =============================================================================
# All charts are DESCRIPTIVE. No statistical tests are performed here.
# Resolution comparisons use WITHIN-GROUP percentages, not raw counts,
# because the resolved/unresolved group sizes can differ considerably.
# Every chart has a CSV source and an entry in step3_chart_index.csv.
# =============================================================================

from matplotlib.ticker import PercentFormatter

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

COLOR_UNRESOLVED = "#D97757"
COLOR_RESOLVED = "#2678B8"
COLOR_KEYWORDS = "#398F81"
COLOR_FULLTEXT = "#8D75BA"
COLOR_OTHER = "#8A9BA8"

chart_index = []


def save_chart(fig, filename, title, source_csv, interpretation):
    """Save a chart and document its denominator / interpretation."""
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    chart_index.append({
        "chart_file": str(Path("charts") / filename),
        "title": title,
        "source_csv": source_csv,
        "how_to_read": interpretation,
    })


def safe_bank_name(bank):
    return re.sub(r"[^a-z0-9]+", "_", matching_form(bank)).strip("_")


# =============================================================================
# CHART 01 — TOP 20 CONCEPTS: ALL THREE BANKS IN ONE FIGURE
# =============================================================================
# Frequency = number of complaints containing a concept / all complaints
# of that bank. Concept labels are selected from the overall Top 20
# (by total document frequency) and shown for all banks on the same axis.
# =============================================================================

if not concept_frequency.empty:
    top_concepts = (
        concept_frequency.groupby("concept")["document_frequency_n"]
        .sum().nlargest(20).index.tolist()
    )
    frequency_pivot = (
        concept_frequency[concept_frequency["concept"].isin(top_concepts)]
        .pivot_table(index="concept", columns="bank",
                     values="percent_of_bank_complaints", aggfunc="first")
        .reindex(index=top_concepts, columns=BANK_ORDER).fillna(0)
    )
    frequency_pivot = frequency_pivot.iloc[::-1]
    fig, ax = plt.subplots(figsize=(13, 10))
    y = np.arange(len(frequency_pivot))
    h = 0.24
    for i, bank in enumerate(BANK_ORDER):
        ax.barh(y + (i - 1) * h, frequency_pivot[bank], height=h, label=bank)
    ax.set_yticks(y)
    ax.set_yticklabels([c.replace("_", " ") for c in frequency_pivot.index])
    ax.set_xlabel("Complaints containing concept (% within each bank)")
    ax.set_title("Top 20 Banking Concepts — Three-Bank Comparison")
    ax.legend()
    ax.grid(axis="x", alpha=0.18)
    save_chart(fig, "01_top_concepts_three_banks.png",
               "Top 20 concepts across banks", "step3_concept_frequency.csv",
               "Each bar = 100 × complaints containing concept / all complaints in that bank. "
               "Concepts can co-occur, so percentages do not sum to 100%.")


# =============================================================================
# CHART 02 — COVERAGE: RELATED PERCENTAGES IN ONE GROUPED FIGURE
# =============================================================================
# These coverage measures OVERLAP and must not be stacked.
# =============================================================================

coverage_fields = {
    "meaningful_keyword_concept_percent": "From keywords",
    "full_text_concept_percent": "From full text",
    "any_meaningful_concept_percent": "At least one concept",
    "lda_eligible_percent": f"LDA eligible (≥{MIN_LDA_CONCEPTS})",
}
plot_data = coverage_summary.set_index("bank").reindex(BANK_ORDER)
fig, ax = plt.subplots(figsize=(12, 7))
x = np.arange(len(BANK_ORDER))
width = 0.19
for j, (field, label) in enumerate(coverage_fields.items()):
    values = plot_data[field].fillna(0)
    bars = ax.bar(x + (j - 1.5) * width, values, width, label=label)
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(BANK_ORDER)
ax.set_ylim(0, 112)
ax.set_ylabel("Percentage of complaints (%)")
ax.set_title("Semantic Concept Coverage — Grouped Comparison")
ax.legend(ncol=2, loc="upper center")
ax.grid(axis="y", alpha=0.18)
save_chart(fig, "02_semantic_coverage_grouped.png",
           "Concept coverage by bank", "step3_concept_coverage.csv",
           "Each percentage uses ALL complaints in the bank as denominator. "
           "Coverage categories overlap; do not add the bars together.")


# =============================================================================
# CHART 03 — RESOLVED VS UNRESOLVED IN THE SAME CHART, ONE PER BANK
# =============================================================================
# Select concepts by combined DOCUMENT FREQUENCY in the two resolution
# groups, not by only one group's rank. Then plot BOTH groups for the
# same concept list, including zero-frequency concepts where applicable.
# =============================================================================

for bank in BANK_ORDER:
    bank_rows = concept_by_resolution[
        concept_by_resolution["bank"] == bank
    ].copy()
    if bank_rows.empty:
        continue

    top_concepts = (
        bank_rows.groupby("concept")["document_frequency_n"]
        .sum().nlargest(20).index.tolist()
    )
    pivot = (
        bank_rows[bank_rows["concept"].isin(top_concepts)]
        .pivot_table(index="concept", columns="resolution_status",
                     values="percent_of_resolution_group", aggfunc="first")
        .reindex(index=top_concepts, columns=RESOLUTION_ORDER)
        .fillna(0)
    )
    # Sort concepts by overall frequency, then reverse for horizontal bars.
    pivot = pivot.iloc[::-1]
    y = np.arange(len(pivot))
    h = 0.37
    fig, ax = plt.subplots(figsize=(13, max(7, len(pivot) * 0.46 + 2)))
    ax.barh(y - h/2, pivot["Çözülmedi"], height=h,
            color=COLOR_UNRESOLVED, label="Çözülmedi / Unresolved")
    ax.barh(y + h/2, pivot["Çözüldü"], height=h,
            color=COLOR_RESOLVED, label="Çözüldü / Resolved")
    ax.set_yticks(y)
    ax.set_yticklabels([c.replace("_", " ") for c in pivot.index])
    ax.set_xlabel("Complaints containing concept (% within resolution group)")
    ax.set_title(f"Banking Concepts by Resolution — {bank}")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.18)
    save_chart(fig, f"03_resolution_comparison_{safe_bank_name(bank)}.png",
               f"Resolved vs unresolved concepts — {bank}",
               "step3_concept_frequency_by_resolution.csv",
               "Unresolved % = 100 × unresolved complaints containing concept / "
               "all unresolved complaints of this bank; resolved % uses "
               "all resolved complaints of this bank. Descriptive only; "
               "not evidence of statistical significance.")


# =============================================================================
# CHART 04 — CONCEPT COUNT DISTRIBUTION: ALL BANKS, ONE FIGURE
# =============================================================================
# Shows the FULL distribution, including zero concepts, and therefore
# represents the median, quartiles, IQR, minimum and maximum reported
# in step3_concept_count_summary.csv.
# =============================================================================

fig, ax = plt.subplots(figsize=(11, 7))
count_groups = [df.loc[df["bank"] == bank, "lda_concept_count"].dropna()
                for bank in BANK_ORDER]
if all(len(g) > 0 for g in count_groups):
    ax.boxplot(count_groups, labels=BANK_ORDER, showfliers=True,
               patch_artist=False, showmeans=True)
    ax.set_ylabel("Unique meaningful concepts per complaint")
    ax.set_title("Concept Count Distribution by Bank — Median, IQR, Mean")
    ax.grid(axis="y", alpha=0.18)
    save_chart(fig, "04_concept_count_boxplot.png",
               "Concept count distribution", "step3_concept_count_summary.csv",
               "Box: Q1–Q3 (IQR), center line: median, triangle: mean; "
               "whiskers use 1.5×IQR convention, with outliers shown separately. "
               "CSV also contains actual min/max.")
else:
    plt.close(fig)


# =============================================================================
# CHART 05 — CONCEPT SOURCES: GROUPED COUNTS WITHIN EACH BANK
# =============================================================================
# The categories are mutually exclusive, unlike the coverage metrics.
# =============================================================================

source_order = ["Keywords + Full text", "Keywords only",
                "Full text only", "No meaningful concept"]
source_counts = pd.crosstab(df["bank"], df["concept_source"])
source_counts = source_counts.reindex(index=BANK_ORDER, columns=source_order,
                                    fill_value=0)
source_percent = source_counts.div(source_counts.sum(axis=1).replace(0, np.nan),
                                   axis=0).fillna(0) * 100
source_percent.reset_index().to_csv(
    RESULTS_DIR / "step3_concept_source_distribution.csv",
    index=False, encoding="utf-8-sig"
)
fig, ax = plt.subplots(figsize=(12, 7))
x = np.arange(len(BANK_ORDER))
width = 0.2
for j, category in enumerate(source_order):
    ax.bar(x + (j - 1.5) * width, source_percent[category], width,
           label=category)
ax.set_xticks(x)
ax.set_xticklabels(BANK_ORDER)
ax.set_ylabel("Percentage of complaints within bank (%)")
ax.set_title("Where Concepts Were Detected — By Bank")
ax.legend(ncol=2)
ax.grid(axis="y", alpha=0.18)
save_chart(fig, "05_concept_sources_grouped.png",
           "Exclusive concept source categories", "step3_concept_source_distribution.csv",
           "Each complaint is assigned to exactly one source category. "
           "Within-bank percentages sum to 100%.")


# =============================================================================
# CHART 06 — LDA ELIGIBLE VS NOT ELIGIBLE, SAME FIGURE
# =============================================================================

eligible_pct = plot_data["lda_eligible_percent"].fillna(0).clip(0, 100)
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(BANK_ORDER))
ax.bar(x - 0.18, eligible_pct, width=0.36, color=COLOR_KEYWORDS,
       label="Eligible")
ax.bar(x + 0.18, 100 - eligible_pct, width=0.36,
       color=COLOR_OTHER, label="Not eligible")
ax.set_xticks(x)
ax.set_xticklabels(BANK_ORDER)
ax.set_ylabel("Percentage of all complaints (%)")
ax.set_ylim(0, 105)
ax.set_title(f"LDA Eligibility (At Least {MIN_LDA_CONCEPTS} Concepts)")
ax.legend()
ax.grid(axis="y", alpha=0.18)
save_chart(fig, "06_lda_eligibility_comparison.png",
           "LDA eligibility", "step3_concept_coverage.csv",
           "Eligible = complaints with at least the minimum number of unique "
           "concepts. Not eligible = remaining complaints. Both share the "
           "total number of bank complaints as denominator.")


# =============================================================================
# CHART 07 — KEYWORD COUNT / ML TEXT LENGTH: DISTRIBUTIONS
# =============================================================================
# These are supplementary diagnostics calculated in Step 3.
# =============================================================================

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for ax, field, label in [
    (axes[0], "source_keyword_raw_count", "Source keywords per complaint"),
    (axes[1], "ml_word_count", "Clean ML-text words per complaint"),
]:
    vals = [df.loc[df["bank"] == b, field].dropna() for b in BANK_ORDER]
    if all(len(v) for v in vals):
        ax.boxplot(vals, labels=BANK_ORDER, showfliers=False,
                   showmeans=True)
    ax.set_title(label)
    ax.set_ylabel("Count")
    ax.grid(axis="y", alpha=0.18)
save_chart(fig, "07_input_text_diagnostics.png",
           "Input keyword and ML-text length distributions",
           "step3_analysis_dataset.csv",
           "Both panels show distributions by bank. Box = Q1–Q3, line = "
           "median, triangle = mean. Outlier markers hidden for readability.")


# =============================================================================
# CHART 08 — RESOLUTION GROUP SIZE PER BANK
# =============================================================================
# Helps readers understand the denominators used in Chart 03.
# =============================================================================

resolution_sizes = (
    df[df["resolution"].isin(RESOLUTION_ORDER)]
    .groupby(["bank", "resolution"]).size()
    .unstack(fill_value=0).reindex(index=BANK_ORDER,
                                  columns=RESOLUTION_ORDER, fill_value=0)
)
resolution_sizes.reset_index().to_csv(
    RESULTS_DIR / "step3_resolution_group_sizes.csv",
    index=False, encoding="utf-8-sig"
)
fig, ax = plt.subplots(figsize=(11, 6))
x = np.arange(len(BANK_ORDER))
for offset, status, color in [(-0.2, "Çözülmedi", COLOR_UNRESOLVED),
                              (0.2, "Çözüldü", COLOR_RESOLVED)]:
    bars = ax.bar(x + offset, resolution_sizes[status], width=0.38,
                  color=color, label=status)
    ax.bar_label(bars, padding=2, fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(BANK_ORDER)
ax.set_ylabel("Number of complaints")
ax.set_title("Resolution Group Sizes — Chart 03 Denominators")
ax.legend()
ax.grid(axis="y", alpha=0.18)
save_chart(fig, "08_resolution_group_sizes.png",
           "Resolution group sizes", "step3_resolution_group_sizes.csv",
           "Raw complaint counts in each resolution group, used as denominators "
           "for within-group percentages in Chart 03.")

pd.DataFrame(chart_index).to_csv(
    RESULTS_DIR / "step3_chart_index.csv",
    index=False, encoding="utf-8-sig"
)


# =============================================================================
# 35. CREATE EXPLANATION FILE
# =============================================================================

explanations = [

    {
        "item":
            "full_text",

        "explanation":
            "The original natural-language complaint. It is treated as the primary textual evidence but is not directly passed to LDA in this methodology."
    },

    {
        "item":
            "keywords",

        "explanation":
            "Source/platform-provided descriptors. They are treated as supporting semantic metadata and are not automatically accepted as topics."
    },

    {
        "item":
            "source_keyword_concepts",

        "explanation":
            "Controlled meaningful banking concepts mapped from source keywords. Generic terms such as talep, ödeme, kesinti, faiz, ekstre and iade alone are excluded."
    },

    {
        "item":
            "full_text_concepts",

        "explanation":
            "Specific banking concepts detected from the complete complaint text using the controlled concept dictionary."
    },

    {
        "item":
            "lda_concepts",

        "explanation":
            "Final Step 4 topic-modeling representation created by combining controlled concepts from keywords and full_text."
    },

    {
        "item":
            "Money amounts",

        "explanation":
            "Specific amounts such as 1000 TL are not treated as topic concepts because the amount does not independently identify the complaint subject."
    },

    {
        "item":
            "Generic standalone terms",

        "explanation":
            "Terms such as işlem, hesap, ödeme, kesinti, faiz, ekstre, iade and iptal are not retained alone. More specific forms such as kart_aidatı, aidat_iadesi, kredi_faizi and otomatik_ödeme may be retained."
    },

    {
        "item":
            "lda_eligible",

        "explanation":
            f"A complaint is included in the primary LDA dataset when at least {MIN_LDA_CONCEPTS} unique meaningful concepts are detected."
    },

    {
        "item":
            "Resolution",

        "explanation":
            "Resolution status is preserved for later analysis but is never used to determine concept extraction."
    },

    {
        "item":
            "Step 5 text",

        "explanation":
            "Machine-learning text is prepared separately from the LDA concept representation. TF-IDF is not fitted during Step 3."
    },
]


pd.DataFrame(
    explanations
).to_csv(
    RESULTS_DIR
    / "step3_explanations.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================================================
# 36. SAVE CONFIGURATION
# =============================================================================

config = {

    "step":
        3,

    "method":
        (
            "Keywords-guided and full-text-supported "
            "controlled semantic concept extraction"
        ),

    "analysis_period": {
        "start": "2026-01-01",
        "end": "2026-08-31",
    },

    "lda_input": {
        "final_column":
            "lda_concepts",

        "raw_full_text_directly_used":
            False,

        "raw_keywords_directly_used":
            False,

        "keywords_role":
            "supporting semantic metadata",

        "full_text_role":
            "primary textual evidence",

        "final_representation":
            "controlled banking concepts",

        "minimum_concepts":
            MIN_LDA_CONCEPTS,
    },

    "excluded_as_standalone_topics": [
        "talep",
        "yapamıyorum",
        "işlem",
        "hesap",
        "banka",
        "çalışan",
        "sonuç",
        "kesinti",
        "ödeme",
        "faiz",
        "ekstre",
        "iade",
        "iptal edildi",
        "money amounts",
    ],

    "stemming":
        False,

    "aggressive_suffix_stripping":
        False,

    "resolution_used_for_preprocessing":
        False,

    "inferential_statistics":
        False,
}


with open(
    RESULTS_DIR
    / "step3_config.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        config,
        file,
        ensure_ascii=False,
        indent=4
    )


# =============================================================================
# 37. PRINT QUALITY-CONTROL RESULTS
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "CONCEPT COVERAGE"
)

print(
    "=" * 80
)


print(
    coverage_summary.to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 80
)

print(
    "CONCEPT COUNT SUMMARY"
)

print(
    "=" * 80
)


print(
    concept_count_summary.to_string(
        index=False
    )
)


for bank in BANK_ORDER:

    print(
        "\n"
        + "=" * 80
    )

    print(
        f"TOP 20 FINAL BANKING CONCEPTS — {bank}"
    )

    print(
        "=" * 80
    )


    temp = (
        concept_frequency
        .loc[
            concept_frequency[
                "bank"
            ] == bank
        ]
        .head(20)
    )


    if temp.empty:

        print(
            "No concepts found."
        )

    else:

        print(
            temp[
                [
                    "rank",
                    "concept",
                    "document_frequency_n",
                    "percent_of_bank_complaints",
                ]
            ]
            .to_string(
                index=False
            )
        )


# =============================================================================
# 38. RANDOM MANUAL VALIDATION EXAMPLES
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "RANDOM MANUAL VALIDATION EXAMPLES"
)

print(
    "=" * 80
)


sample_n = min(
    15,
    len(df)
)


if sample_n > 0:

    sample = df.sample(
        n=sample_n,
        random_state=42
    )


    for _, row in sample.iterrows():

        print(
            "\nBANK:",
            row["bank"]
        )

        print(
            "FULL TEXT:",
            str(row["full_text"])[:500]
        )

        print(
            "SOURCE KEYWORDS:",
            row["keywords"]
        )

        print(
            "KEYWORD CONCEPTS:",
            row["source_keyword_concepts"]
        )

        print(
            "FULL-TEXT CONCEPTS:",
            row["full_text_concepts"]
        )

        print(
            "FINAL LDA CONCEPTS:",
            row["lda_concepts"]
        )

        print(
            "LDA ELIGIBLE:",
            row["lda_eligible"]
        )

        print(
            "-" * 80
        )


# =============================================================================
# 39. FINAL SUMMARY
# =============================================================================

print(
    "\n"
    + "=" * 80
)

print(
    "STEP 3 COMPLETED SUCCESSFULLY"
)

print(
    "=" * 80
)


print(
    f"\nTotal complaints: {len(df):,}"
)


print(
    "Complaints with >= 1 meaningful concept: "
    f"{int((df['lda_concept_count'] > 0).sum()):,}"
)


print(
    f"Complaints with >= {MIN_LDA_CONCEPTS} concepts: "
    f"{int(df['lda_eligible'].sum()):,}"
)


print(
    "LDA eligibility rate: "
    f"{df['lda_eligible'].mean() * 100:.2f}%"
)


print(
    "\nMETHOD USED:"
)


print(
    "full_text = primary textual evidence"
)

print(
    "keywords = supporting semantic metadata"
)

print(
    "lda_concepts = final controlled semantic representation"
)


print(
    "\nIMPORTANT:"
)

print(
    "Raw full_text is NOT directly used as the Step 4 LDA document."
)

print(
    "Raw keywords are NOT directly used as the Step 4 LDA document."
)

print(
    "Step 4 should use the 'lda_concepts' column."
)

print(
    "Generic standalone expressions and monetary amounts are excluded."
)

print(
    "Resolution status did not influence concept extraction."
)

print(
    "No hypothesis tests were performed."
)


# =============================================================================
# YOU WOULD FIND THE RESULT IN THE FOLLOWING FILES:
#
# PRIMARY DATASETS
#
# 1. results/step3/step3_analysis_dataset.csv
#    Complete Step 3 dataset.
#
# 2. results/step3/step3_lda_dataset.csv
#    PRIMARY INPUT FOR STEP 4.
#
#    Step 4 should use:
#
#        lda_concepts
#
#    rather than raw:
#
#        full_text
#        keywords
#
# 3. results/step3/step3_ml_dataset.csv
#    Conservative full-text representation for later Step 5.
#
#
# QUALITY CONTROL
#
# 4. results/step3/step3_hybrid_concept_audit.csv
#
#    MOST IMPORTANT MANUAL VALIDATION FILE.
#
#    Compare:
#
#        full_text
#        keywords
#        source_keyword_concepts
#        full_text_concepts
#        lda_concepts
#
#
# DESCRIPTIVE OUTPUTS
#
# 5. results/step3/step3_concept_coverage.csv
#
# 6. results/step3/step3_concept_count_summary.csv
#
# 7. results/step3/step3_concept_frequency.csv
#
# 8. results/step3/step3_concept_frequency_by_resolution.csv
#
#
# DOCUMENTATION
#
# 9. results/step3/step3_explanations.csv
#
# 10. results/step3/step3_config.json
#
#
# CHARTS
#
# 11. results/step3/charts/01_top_concepts_three_banks.png
# 12. results/step3/charts/02_semantic_coverage_grouped.png
# 13. results/step3/charts/03_resolution_comparison_[BANK].png
# 14. results/step3/charts/04_concept_count_boxplot.png
# 15. results/step3/charts/05_concept_sources_grouped.png
# 16. results/step3/charts/06_lda_eligibility_comparison.png
# 17. results/step3/charts/07_input_text_diagnostics.png
# 18. results/step3/charts/08_resolution_group_sizes.png
# 19. results/step3/step3_concept_source_distribution.csv
# 20. results/step3/step3_resolution_group_sizes.csv
# 21. results/step3/step3_chart_index.csv
#
# =============================================================================
