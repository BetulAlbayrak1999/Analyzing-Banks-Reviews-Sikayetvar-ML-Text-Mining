"""
get_raw_data_turkiyefinans.py
=============================
Türkiye Finans 2026 - Sikayetvar scraper (2026 site tasarimina uyumlu).

Neden yeniden yazildi:
  Sikayetvar 2026'da Next.js tabanli yeni tasarima gecti. Eski selector'lar
  (article.card-v2, data-id, span.username, div.time ...) artik yok, bu yuzden
  eski kod "Kart bulunamadi — son sayfa." diyip 0 sikayetle bitiyordu.

Yeni yontem:
  - Liste sayfasi : <article data-ga-element="Complaint_Card"> kartlari
                    + sayfaya gomulu Next.js verisinden (self.__next_f.push)
                    href -> complaintId eslemesi
  - Detay sayfasi : sayfaya gomulu "pageDetail" JSON objesi — tum alanlar
                    (tam metin, cozum durumu, yildiz, goruntulenme, destek,
                    marka cevaplari, hashtag'ler ...) dogrudan buradan okunur.
                    Yedek olarak JSON-LD (schema.org) kullanilir.

Kapsam stratejisi:
  Site her liste icin en fazla 200 sayfa (24 x 200 = 4800 sikayet) gosterir;
  201. sayfa sessizce 1. sayfaya yonlendirilir. Ana liste bu yuzden yalnizca
  ~Nisan 2026'ya kadar iner. Tum 2026'yi kapsamak icin:
    1) Ana liste            /SLUG
    2) Cozulmus liste       /SLUG?resolved=true
    3) Her kategori listesi /SLUG/<kategori>  (kredi-karti, hesap, eft, ...)
  Tum listeler yeniden eskiye siralidir; DATE_START'tan eski sayfaya
  gelinince o liste biter. Duplicate'ler complaintId ile ayiklanir.
  Not: sortOrder=asc ve resolved=false parametreleri site tarafindan
  artik yok sayiliyor, bu yuzden kaldirildi.

Kurulum:  pip install requests beautifulsoup4 pandas openpyxl
Calistir: python get_raw_data_turkiyefinans.py
Cikti:    turkiye-finans_2026_new.xlsx  +  turkiye-finans_2026_new.csv
Kaldigi yerden devam eder (CSV'deki id'ler tekrar cekilmez).
"""

import re, time, random, logging, os, json, base64
from datetime import datetime, date, timezone, timedelta
from dataclasses import dataclass, asdict
from typing import Optional

import requests
from bs4 import BeautifulSoup
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# Yapilandirma
# ─────────────────────────────────────────────────────────────────────────────

# ═══════════════════════════════════════════════════════════════
# BANKA DEGISTIRMEK ICIN SADECE BU BOLUMU DUZENLE
# ═══════════════════════════════════════════════════════════════
#
# Ornek bankalar:
#   Kuveyt Turk  → slug="kuveyt-turk"
#   Garanti      → slug="garanti-bbva"
#   Ziraat       → slug="ziraat-bankasi"
#   Is Bankasi   → slug="is-bankasi"
#   Vakifbank    → slug="vakifbank"
#
# Slug bulmak icin: sikayetvar.com'da bankayi arayip URL'e bak
# Ornek: sikayetvar.com/kuveyt-turk → slug = "kuveyt-turk"
#
OPERATOR   = "Türkiye Finans"   # ← Banka adi (Excel'de gorunur)
SLUG       = "turkiye-finans"   # ← URL slug (sikayetvar.com/SLUG)
BASE_URL   = "https://www.sikayetvar.com"
DATE_START = date(2026, 1, 1)   # ← Baslangic tarihi
DATE_END   = date(2026, 12, 15) # ← Bitis tarihi (15 Aralik 2026)

# Cikti dosya adlari — SLUG degistirince bunlar da degisir
OUTPUT_EXCEL = f"{SLUG}_{DATE_START.year}_new.xlsx"
OUTPUT_CSV   = f"{SLUG}_{DATE_START.year}_new.csv"
# ═══════════════════════════════════════════════════════════════

# Sabit listeler; kategori listeleri calisma aninda marka sayfasindan eklenir.
BASE_ENDPOINTS = [
    ("tum",           f"/{SLUG}"),
    ("resolved_true", f"/{SLUG}?resolved=true"),
]
INCLUDE_COLLECTIONS = True

MAX_PAGES        = 200     # Site limiti: 200 sayfa / liste
PAGE_DELAY_MIN   = 1.5
PAGE_DELAY_MAX   = 3.0
DETAIL_DELAY_MIN = 1.0
DETAIL_DELAY_MAX = 2.0
MAX_RETRIES      = 4
SAVE_EVERY_N     = 10      # Her N liste sayfasinda detay cek + kaydet
WRITE_EXCEL      = False   # Ara kayit CSV. Excel tek seferde, calisma bitince.

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "tr-TR,tr;q=0.9",
    "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
    "Referer": f"{BASE_URL}/{SLUG}",
}

# ─────────────────────────────────────────────────────────────────────────────
# Loglama
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Veri modeli — ilk 15 kolon eski format ile ayni (analiz kodlari icin),
# sonrakiler sitenin sundugu ek bilgiler.
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Complaint:
    # --- Eski 15 kolon ---
    operator:            str = OPERATOR
    id:                  str = ""
    date:                str = ""   # YYYY-MM-DD (sikayet yazilma tarihi)
    date_raw:            str = ""   # Sitedeki metin, orn. "22 Eylül 2026 14:02"
    username:            str = ""
    title:               str = ""
    full_text:           str = ""
    company_reply:       str = ""   # Marka cevaplari, " ||| " ile ayrilmis
    is_resolved:         str = ""   # Çözüldü / Çözülmedi
    satisfaction:        str = ""   # "N/5" (kullanicinin verdigi yildiz)
    description_preview: str = ""
    keywords:            str = ""   # Hashtag'ler, " | " ile ayrilmis
    view_count:          str = ""
    upvote_count:        str = ""
    url:                 str = ""
    # --- Ek kolonlar ---
    datetime_created:    str = ""   # Sikayet gonderim zamani (ISO, UTC)
    datetime_published:  str = ""   # Yayinlanma zamani (ISO, UTC)
    datetime_modified:   str = ""
    resolve_status_code: str = ""   # Ham kod: 1=Çözüldü, 3=kullanici çözülmedi dedi, 4=beklemede
    stage:               str = ""
    star:                str = ""   # 1-5
    satisfaction_score:  str = ""   # 0-100
    resolution_type:     str = ""   # Anket: nasil cozuldu (orn. "Para-ücret iade edildi")
    thanked:             str = ""
    answered:            str = ""   # Marka cevap verdi mi
    company_reply_count: str = ""
    company_reply_dates: str = ""
    member_followups:    str = ""   # Kullanicinin sonradan ekledigi mesajlar
    comment_count:       str = ""
    comments:            str = ""   # Diger uyelerin yorumlari
    unique_view_count:   str = ""
    collection:          str = ""   # Kategori (orn. "Kredi Kartı")
    brand_tags:          str = ""   # Urun etiketleri (orn. "mobil bankacılık")
    category_main:       str = ""
    category_sub:        str = ""
    member_id:           str = ""
    member_city:         str = ""
    has_photo:           str = ""
    has_video:           str = ""
    has_doc:             str = ""
    attachment_count:    str = ""
    hidden:              str = ""
    no_indexed:          str = ""
    removed:             str = ""   # Kullanici sikayeti yayindan kaldirdi
    source_listing:      str = ""   # Hangi listeden bulundu

COLUMNS = list(Complaint.__dataclass_fields__.keys())

# ─────────────────────────────────────────────────────────────────────────────
# Tarih parse
# ─────────────────────────────────────────────────────────────────────────────

MONTHS = {
    "Ocak": 1, "Şubat": 2, "Subat": 2, "Mart": 3, "Nisan": 4,
    "Mayıs": 5, "Mayis": 5, "Haziran": 6, "Temmuz": 7,
    "Ağustos": 8, "Agustos": 8, "Eylül": 9, "Eylul": 9,
    "Ekim": 10, "Kasım": 11, "Kasim": 11, "Aralık": 12, "Aralik": 12,
}
DATE_RE = re.compile(
    r"\b(\d{1,2})\s+(" + "|".join(MONTHS) + r")(?:\s+(\d{4}))?(?:\s+\d{1,2}:\d{2})?"
)

def parse_date(raw: str) -> Optional[date]:
    m = DATE_RE.search(re.sub(r"\s+", " ", raw or ""))
    if not m:
        return None
    year = int(m.group(3)) if m.group(3) else datetime.now().year
    try:
        return date(year, MONTHS[m.group(2)], int(m.group(1)))
    except ValueError:
        return None

def parse_iso(ts: str) -> Optional[datetime]:
    """'2026-09-22 11:02:51.000+0000' → datetime"""
    if not ts:
        return None
    try:
        return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S.%f%z")
    except ValueError:
        try:
            return datetime.fromisoformat(ts)
        except ValueError:
            return None

def in_window(d: Optional[date]) -> bool:
    return d is not None and DATE_START <= d <= DATE_END

# ─────────────────────────────────────────────────────────────────────────────
# HTTP
# ─────────────────────────────────────────────────────────────────────────────

def fetch(session: requests.Session, url: str,
          referer: str = "") -> Optional[requests.Response]:
    hdrs = {"Referer": referer} if referer else {}
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = session.get(url, timeout=30, headers=hdrs)
            if r.status_code in (403, 429):
                wait = 20 * attempt
                log.warning(f"  {r.status_code} — {url} (deneme {attempt}/{MAX_RETRIES}, {wait}s bekleniyor)")
                time.sleep(wait)
                continue
            if r.status_code == 404:
                return r
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            log.warning(f"  Hata deneme {attempt}/{MAX_RETRIES}: {e}")
            time.sleep(5 * attempt)
    return None

# ─────────────────────────────────────────────────────────────────────────────
# Next.js gomulu verisi (self.__next_f.push([...]))
# ─────────────────────────────────────────────────────────────────────────────

NEXT_PUSH_RE = re.compile(r"^\s*self\.__next_f\.push\((\[.*\])\)\s*;?\s*$", re.S)

def next_flight(soup: BeautifulSoup) -> str:
    parts = []
    for sc in soup.find_all("script"):
        m = NEXT_PUSH_RE.match(sc.string or "")
        if not m:
            continue
        try:
            arr = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if len(arr) > 1 and isinstance(arr[1], str):
            parts.append(arr[1])
    return "".join(parts)

def resolve_ref(flight: str, value):
    """Uzun metinler '$70' gibi referansla ayri bir 'T' parcasinda durur:
    '\\n70:T73d,<metin>' — 0x73d = metnin UTF-8 bayt uzunlugu."""
    if not isinstance(value, str):
        return value
    m = re.fullmatch(r"\$([0-9a-f]+)", value)
    if not m:
        return value
    head = re.search(rf"(?:^|\n){m.group(1)}:T([0-9a-f]+),", flight)
    if not head:
        return value
    raw = flight[head.end():].encode("utf-8")[: int(head.group(1), 16)]
    return raw.decode("utf-8", errors="ignore")

def extract_json_after(text: str, key: str):
    """text icinde '"key":' sonrasindaki JSON degerini dondurur."""
    i = text.find(f'"{key}":')
    if i < 0:
        return None
    try:
        return json.JSONDecoder().raw_decode(text, i + len(key) + 3)[0]
    except json.JSONDecodeError:
        return None

# Liste kartlarindaki baslik bileseni: {"title":..,"href":..,"encodedHref":..,"noIndexed":..,"complaintId":N}
CARD_LINK_RE = re.compile(
    r'"title":("(?:[^"\\]|\\.)*"),'
    r'(?:"href":"([^"]*)",)?'
    r'"encodedHref":(?:"\$undefined"|"([A-Za-z0-9_\-=]*)"),'
    r'"noIndexed":(true|false),"complaintId":(\d+)'
)

def card_links(flight: str) -> tuple[dict, dict]:
    """href -> (id, noIndexed) ve title -> (id, href, noIndexed) eslemeleri."""
    by_href, by_title = {}, {}
    for m in CARD_LINK_RE.finditer(flight):
        title = json.loads(m.group(1))
        href  = m.group(2) or ""
        if href.startswith("$"):        # "$undefined" — indekslenmeyen sikayetler
            href = ""
        if not href and m.group(3):     # gercek link base64 olarak encodedHref'te
            enc = m.group(3)
            try:
                href = base64.urlsafe_b64decode(enc + "=" * (-len(enc) % 4)).decode("utf-8")
            except Exception:
                href = ""
        cid, noidx = m.group(5), m.group(4)
        if href:
            by_href[href] = (cid, noidx)
        by_title[title] = (cid, href, noidx)
    return by_href, by_title

def brand_collections(soup: BeautifulSoup) -> list[tuple[str, str, int]]:
    """Marka sayfasindaki kategori listesi: (ad, url, sikayet sayisi)."""
    cols = extract_json_after(next_flight(soup), "collections") or []
    out = []
    for c in cols:
        try:
            out.append((c["detail"]["name"], c["detail"]["url"],
                        int(c.get("stats", {}).get("complaintCount") or 0)))
        except (KeyError, TypeError):
            continue
    return out

# ─────────────────────────────────────────────────────────────────────────────
# Liste sayfasi parse
# ─────────────────────────────────────────────────────────────────────────────

def parse_list_page(soup: BeautifulSoup) -> list[Complaint]:
    by_href, by_title = card_links(next_flight(soup))
    complaints = []

    for card in soup.find_all("article", attrs={"data-ga-element": "Complaint_Card"}):
        c = Complaint()
        try:
            h = card.find(["h2", "h3"])
            href = ""
            if h:
                c.title = h.get_text(" ", strip=True)
                a = h.find("a", href=True)
                if a and a["href"].startswith("/"):
                    href = a["href"]
            if href in by_href:
                c.id, noidx = by_href[href]
                c.no_indexed = noidx
            elif c.title in by_title:
                c.id, href2, c.no_indexed = by_title[c.title]
                href = href or href2
            if href:
                c.url = (BASE_URL + href) if href.startswith("/") else href

            header = card.find("header")
            if header:
                uname = header.select_one("span[aria-label].font-bold, span.font-bold")
                if uname:
                    c.username = uname.get_text(strip=True)
                mlink = header.find("a", href=re.compile(r"^/uye/"))
                if mlink:
                    m = re.search(r"-(\d+)$", mlink["href"])
                    c.member_id = m.group(1) if m else ""
                # Tarih: aria-label tam tarih icerir ("22 Eylül 2026 14:02");
                # eski sikayetlerde duz metin olarak yaziyor.
                ts = header.select_one("span[aria-label][role=button]")
                raw = ts["aria-label"] if ts else ""
                if not parse_date(raw):
                    for sp in header.find_all("span"):
                        if not sp.find("span") and parse_date(sp.get_text(" ", strip=True)):
                            raw = sp.get_text(" ", strip=True)
                            break
                c.date_raw = raw
                d = parse_date(raw)
                c.date = str(d) if d else ""
                vc = header.find("use", href="#ic-view-2")
                if vc:
                    num = vc.find_parent("span").find("span")
                    if num:
                        c.view_count = re.sub(r"[^\d]", "", num.get_text())

            desc = card.select_one("div.selection-share p")
            if desc:
                for dots in desc.select("span.font-bold"):
                    dots.decompose()
                c.description_preview = desc.get_text("", strip=True)

            c.collection = " | ".join(
                a.get_text("", strip=True).lstrip("#").strip()
                for a in card.select('a[data-ga-element="Collection_Name_Button"]')
            )

            if card.select_one('[data-ga-element="Complaint_Card_Solved"]'):
                c.is_resolved = "Çözüldü"
            stars = card.select_one('[data-ga-element="Result_Stars"]')
            if stars:
                m = re.search(r"\b([1-5])\b", stars.get_text(" ", strip=True))
                if m:
                    c.star = m.group(1)
                    c.satisfaction = f"{m.group(1)}"

            if "yayından kaldırdı" in card.get_text(" ", strip=True):
                c.removed = "True"
            if not c.id:
                # Yayindan kaldirilmis kartlarin id'si yok — tekrar eklenmemesi icin sentetik id
                c.id = f"removed:{c.member_id or c.username}:{c.date_raw}"

            complaints.append(c)
        except Exception as e:
            log.debug(f"Kart parse hatasi: {e}")

    return complaints

# ─────────────────────────────────────────────────────────────────────────────
# Detay sayfasi parse — pageDetail JSON (+ JSON-LD yedek)
# ─────────────────────────────────────────────────────────────────────────────

RESOLVED_CODE = 1
TR_TZ = timezone(timedelta(hours=3))   # Site tarihleri Istanbul saatinde

def _s(v) -> str:
    return "" if v is None else str(v)

def _iso(ts: str) -> str:
    dt = parse_iso(ts)
    return dt.isoformat() if dt else _s(ts)

def iter_keyed_objects(flight: str, key: str):
    """Flight metninde '"key":' sonrasi JSON degerlerini sirayla cozer."""
    token = f'"{key}":'
    idx = 0
    n = len(token)
    while True:
        j = flight.find(token, idx)
        if j < 0:
            return
        try:
            obj, end = json.JSONDecoder().raw_decode(flight, j + n)
        except json.JSONDecodeError:
            idx = j + n
            continue
        idx = end
        yield obj


def resolution_label(rs) -> str:
    """1=Çözüldü, 4=Beklemede, diger kodlar=Çözülmedi."""
    try:
        code = int(rs)
    except (TypeError, ValueError):
        return ""
    if code == RESOLVED_CODE:
        return "Çözüldü"
    if code == 4:
        return "Beklemede"
    return "Çözülmedi"


def find_detail_record(flight: str, complaint_id: str):
    """Eski pageDetail.complaints ya da guncel complaint govdesini bulur."""
    pd_obj = extract_json_after(flight, "pageDetail")
    if isinstance(pd_obj, dict):
        comps = pd_obj.get("complaints") or []
        data = next((x for x in comps if _s(x.get("id")) == _s(complaint_id)), None)
        if data is None and comps:
            data = comps[0]
        if isinstance(data, dict) and isinstance(data.get("content"), dict):
            return data

    best = None
    for obj in iter_keyed_objects(flight, "complaint"):
        if not isinstance(obj, dict):
            continue
        content = obj.get("content")
        if not isinstance(content, dict) or "body" not in content:
            continue
        if _s(obj.get("id")) == _s(complaint_id):
            return obj
        if best is None:
            best = obj
    return best


def collect_full_messages(flight: str) -> list:
    """Mesaj govdesi ayri duran {'id','message','from',...} kayitlarini toplar."""
    out, seen = [], set()
    for obj in iter_keyed_objects(flight, "message"):
        if not isinstance(obj, dict):
            continue
        text = obj.get("message")
        mid = obj.get("id")
        if not isinstance(text, str) or not text.strip() or mid in seen:
            continue
        seen.add(mid)
        out.append(obj)
    return out


def parse_detail(soup: BeautifulSoup, c: Complaint) -> bool:
    """Detay sayfasindan tum alanlari doldurur. Basariliysa True."""
    flight = next_flight(soup)
    data = find_detail_record(flight, c.id)

    if data:
        content = data.get("content") or {}
        member  = data.get("member") or {}
        c.id        = _s(data.get("id")) or c.id
        c.title     = resolve_ref(flight, content.get("title")) or c.title
        c.full_text = (resolve_ref(flight, content.get("body")) or "").strip()
        c.username  = member.get("shortName") or c.username
        c.member_id = _s(member.get("id")) or c.member_id
        city = member.get("city")
        c.member_city = _s(city.get("name") if isinstance(city, dict) else city)

        created = parse_iso(data.get("deliveryTime", ""))
        c.datetime_created   = _iso(data.get("deliveryTime", ""))
        c.datetime_published = _iso(data.get("publicationTime", ""))
        c.datetime_modified  = _iso(data.get("modifiedTime", ""))
        if created:
            # Site tarihleri Istanbul saatinde gosterir (UTC+3)
            c.date = str(created.astimezone(TR_TZ).date())

        rs = data.get("resolveStatus")
        c.resolve_status_code = _s(rs)
        c.is_resolved = resolution_label(rs)
        c.stage = _s(data.get("stage"))
        star = data.get("star")
        c.star = _s(star)
        c.satisfaction = _s(star)
        c.satisfaction_score = _s(data.get("satisfactionScore"))
        survey = data.get("survey")
        c.resolution_type = _s(survey.get("resolutionType")) if isinstance(survey, dict) else ""
        c.thanked  = _s(data.get("thanked"))
        c.answered = _s(data.get("answered"))

        inline = [
            m for m in (data.get("messages") or [])
            if isinstance(m, dict) and isinstance(m.get("message"), str) and m["message"].strip()
        ]
        if inline:
            msgs = inline
        else:
            stub_ids = {
                _s(m.get("id")) for m in (data.get("messages") or [])
                if isinstance(m, dict) and m.get("id") is not None
            }
            msgs = collect_full_messages(flight)
            if stub_ids:
                msgs = [m for m in msgs if _s(m.get("id")) in stub_ids]
        brand_msgs  = [m for m in msgs if m.get("from") != "member"]
        member_msgs = [m for m in msgs if m.get("from") == "member"]
        msg_text = lambda m: (resolve_ref(flight, m.get("message")) or "").strip()
        c.company_reply = " ||| ".join(t for t in map(msg_text, brand_msgs) if t)
        c.company_reply_count = str(len(brand_msgs))
        c.company_reply_dates = " | ".join(_iso(m.get("createTime", "")) for m in brand_msgs)
        c.member_followups = " ||| ".join(t for t in map(msg_text, member_msgs) if t)

        comments = data.get("comments") or []
        c.comment_count = _s(data.get("commentCount"))
        c.comments = " ||| ".join(
            _s(resolve_ref(flight, x.get("message") or x.get("text") or x.get("content"))).strip()
            for x in comments if isinstance(x, dict))

        c.keywords = " | ".join(
            h.get("name", "") for h in (data.get("hashtags") or [])
            if isinstance(h, dict) and h.get("name"))
        c.brand_tags = " | ".join(
            t.get("name", "") for t in (data.get("brandTags") or [])
            if isinstance(t, dict) and t.get("name"))
        coll = data.get("collection")
        if isinstance(coll, dict):
            c.collection = _s(coll.get("name")) or c.collection
        elif isinstance(coll, str) and coll.strip():
            c.collection = coll.strip()
        cat = data.get("category") or {}
        main = cat.get("main") if isinstance(cat, dict) else None
        sub = cat.get("sub") if isinstance(cat, dict) else None
        c.category_main = _s(main.get("name") if isinstance(main, dict) else main)
        c.category_sub  = _s(sub.get("name") if isinstance(sub, dict) else sub)

        c.view_count        = _s(data.get("viewCount")) or c.view_count
        c.unique_view_count = _s(data.get("uniqueViewCount"))
        c.upvote_count      = _s(data.get("upvoteCount"))
        c.has_photo = _s(data.get("hasPhoto"))
        c.has_video = _s(data.get("hasVideo"))
        c.has_doc   = _s(data.get("hasDoc"))
        c.attachment_count = str(len(data.get("attachments") or []))
        c.hidden     = _s(data.get("hidden"))
        c.no_indexed = _s(data.get("noIndexed"))
        return True

    # Yedek: JSON-LD (schema.org DiscussionForumPosting)
    for sc in soup.find_all("script", type="application/ld+json"):
        try:
            ld = json.loads(sc.string or "")
        except json.JSONDecodeError:
            continue
        post = ld.get("mainEntity") if isinstance(ld, dict) else None
        if not isinstance(post, dict) or post.get("@type") != "DiscussionForumPosting":
            continue
        c.title = post.get("headline") or c.title
        cmts = post.get("comment") or []
        if cmts:
            c.full_text = (cmts[0].get("text") or "").strip()
        c.keywords = " | ".join(k.strip() for k in (post.get("keywords") or "").split(",") if k.strip())
        c.datetime_created = _s(post.get("dateCreated"))
        c.datetime_published = _s(post.get("datePublished"))
        c.datetime_modified = _s(post.get("dateModified"))
        if c.datetime_created[:10]:
            c.date = c.datetime_created[:10]
        vc = ld.get("interactionStatistic") or {}
        if vc.get("userInteractionCount") is not None:
            c.view_count = _s(vc.get("userInteractionCount"))
        return True
    return False

# ─────────────────────────────────────────────────────────────────────────────
# Detay cekimi — sirayla
# ─────────────────────────────────────────────────────────────────────────────

def enrich_sequential(session: requests.Session, complaints: list[Complaint],
                      list_url: str) -> list[Complaint]:
    total = len(complaints)
    log.info(f"  → {total} sikayet icin detay cekiliyor (sirayla)...")
    for i, comp in enumerate(complaints, 1):
        if comp.url.startswith("http"):
            r = fetch(session, comp.url, referer=list_url)
            if r is None or r.status_code == 404:
                log.warning(f"    Detay alinamadi [{i}/{total}]: {comp.url}")
            else:
                try:
                    parsed = parse_detail(BeautifulSoup(r.text, "html.parser"), comp)
                except Exception as e:
                    log.warning(f"    Detay parse hatasi [{i}/{total}]: {type(e).__name__}: {e}")
                    parsed = False
                if not parsed:
                    log.warning(f"    Detay verisi bulunamadi [{i}/{total}]: {comp.url}")
            time.sleep(random.uniform(DETAIL_DELAY_MIN, DETAIL_DELAY_MAX))
        if not comp.is_resolved:
            comp.is_resolved = "Çözülmedi"
        if i % 25 == 0:
            log.info(f"    {i}/{total} detay tamamlandi")
    return complaints

# ─────────────────────────────────────────────────────────────────────────────
# Kaydetme — CSV ana kaynak (kaldigi yerden devam icin), Excel kopyasi
# ─────────────────────────────────────────────────────────────────────────────

def load_existing() -> pd.DataFrame:
    for path, reader in ((OUTPUT_CSV, lambda p: pd.read_csv(p, dtype=str, encoding="utf-8-sig", keep_default_na=False)),
                         (OUTPUT_EXCEL, lambda p: pd.read_excel(p, dtype=str).fillna(""))):
        if os.path.exists(path):
            try:
                return reader(path)
            except Exception as e:
                log.warning(f"  {path} okunamadi ({e})")
    return pd.DataFrame(columns=COLUMNS)

def save(complaints: list[Complaint], label: str = "") -> int:
    # Tarih penceresi disinda kalanlar (detay sayfasindaki kesin tarihe gore) atilir
    rows = [c for c in complaints if in_window(parse_date_iso(c.date))]
    if not rows:
        log.info(f"    [Kaydet{label}] Yeni satir yok.")
        return 0

    new_df   = pd.DataFrame([asdict(c) for c in rows], columns=COLUMNS)
    existing = load_existing()
    if not existing.empty:
        new_df = new_df[~new_df["id"].astype(str).isin(set(existing["id"].astype(str)))]
    if new_df.empty:
        log.info(f"    [Kaydet{label}] Yeni satir yok.")
        return 0

    combined = pd.concat([existing, new_df], ignore_index=True)
    combined = combined.reindex(columns=COLUMNS + [c for c in combined.columns if c not in COLUMNS])
    combined.sort_values(["date", "datetime_created"], ascending=False, inplace=True)
    combined.reset_index(drop=True, inplace=True)

    combined.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    if WRITE_EXCEL:
        try:
            combined.to_excel(OUTPUT_EXCEL, index=False, engine="openpyxl")
        except Exception as e:
            log.warning(f"    Excel yazilamadi ({e}) — CSV kaydedildi.")
    log.info(f"    [Kaydet{label}] +{len(new_df)} satir → toplam {len(combined)} | CSV")
    return len(new_df)

def parse_date_iso(s: str) -> Optional[date]:
    try:
        return date.fromisoformat(s[:10])
    except (TypeError, ValueError):
        return None

# ─────────────────────────────────────────────────────────────────────────────
# Ana scraping
# ─────────────────────────────────────────────────────────────────────────────

def page_url(path: str, page: int) -> str:
    if page == 1:
        return BASE_URL + path
    sep = "&" if "?" in path else "?"
    return f"{BASE_URL}{path}{sep}page={page}"

def scrape_listing(session, name, path, seen_ids) -> int:
    log.info(f"\n{'='*60}")
    log.info(f"Liste: {name}  |  {path}")
    log.info(f"{'='*60}")

    ep_total, added_total = 0, 0
    pending: list[Complaint] = []
    list_url = page_url(path, 1)

    for page_num in range(1, MAX_PAGES + 1):
        list_url = page_url(path, page_num)
        r = fetch(session, list_url)
        if r is None:
            log.warning(f"  Sayfa {page_num} alinamadi, atlaniyor.")
            continue
        # 200. sayfadan sonra site 1. sayfaya yonlendiriyor
        if page_num > 1 and "page=" not in r.url:
            log.info(f"  Sayfa {page_num}: 1. sayfaya yonlendirildi — liste sonu.")
            break

        cards = parse_list_page(BeautifulSoup(r.text, "html.parser"))
        if not cards:
            log.info(f"  Sayfa {page_num}: kart yok — liste sonu.")
            break

        n_in = n_old = n_new = n_dup = 0
        dated = [parse_date(c.date_raw) for c in cards]
        for c, d in zip(cards, dated):
            if d is None or d > DATE_END:
                n_new += 1
                continue
            if d < DATE_START:
                n_old += 1
                continue
            if c.id in seen_ids:
                n_dup += 1
                continue
            seen_ids.add(c.id)
            c.source_listing = name
            pending.append(c)
            n_in += 1
            ep_total += 1

        known = [d for d in dated if d]
        rng = f"{min(known)}..{max(known)}" if known else "?"
        log.info(
            f"  Sayfa {page_num:>3} [{rng}]: eklendi={n_in} dup={n_dup} "
            f"yeni_disari={n_new} eski_disari={n_old} liste_toplam={ep_total}"
        )

        if page_num % SAVE_EVERY_N == 0 and pending:
            added_total += save(enrich_sequential(session, pending, list_url), f" {name} S{page_num}")
            pending = []

        # Liste yeniden eskiye sirali: sayfadaki en yeni sikayet bile
        # DATE_START'tan eskiyse daha ileri gitmeye gerek yok.
        if known and max(known) < DATE_START:
            log.info("  Tarih araliginin disina cikildi — liste sonu.")
            break

        time.sleep(random.uniform(PAGE_DELAY_MIN, PAGE_DELAY_MAX))
    else:
        log.warning(f"  [{name}] {MAX_PAGES} sayfa limitine ulasildi — "
                    f"daha eski sikayetler diger listelerden toplanacak.")

    if pending:
        added_total += save(enrich_sequential(session, pending, list_url), f" {name}-son")

    log.info(f"  [{name}] bitti: {ep_total} yeni sikayet bulundu, {added_total} kaydedildi.")
    return added_total

def scrape() -> None:
    session = requests.Session()
    session.headers.update(HEADERS)

    existing = load_existing()
    seen_ids: set[str] = set(existing["id"].astype(str)) if not existing.empty else set()
    if seen_ids:
        log.info(f"Mevcut dosyadan {len(seen_ids)} ID yuklendi (tekrar cekilmez).")

    endpoints = list(BASE_ENDPOINTS)
    if INCLUDE_COLLECTIONS:
        r = fetch(session, f"{BASE_URL}/{SLUG}")
        cols = brand_collections(BeautifulSoup(r.text, "html.parser")) if r else []
        log.info(f"{len(cols)} kategori listesi bulundu.")
        endpoints += [(f"kategori:{n}", u) for n, u, _ in sorted(cols, key=lambda x: -x[2])]

    grand_total = 0
    for name, path in endpoints:
        grand_total += scrape_listing(session, name, path, seen_ids)

    session.close()
    report(grand_total)

def report(grand_total: int) -> None:
    log.info("\n" + "=" * 60)
    log.info(f"TAMAMLANDI — bu calismada {grand_total} yeni sikayet eklendi.")

    df = load_existing()
    if df.empty:
        return
    df["ym"] = df["date"].str[:7]

    log.info("\n--- Aylik Ozet ---")
    for ym, grp in df.groupby("ym"):
        log.info(f"  {ym}: {len(grp):>5} sikayet")

    expected = set()
    y, m = DATE_START.year, DATE_START.month
    while (y, m) <= (DATE_END.year, DATE_END.month):
        expected.add(f"{y}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    missing = expected - set(df["ym"].unique())
    if missing:
        log.warning(f"  EKSIK AYLAR: {sorted(missing)}")
    else:
        log.info("  Tarih araligindaki tum aylar kapsandi!")

    log.info("\n--- Kolon Doluluk Orani ---")
    for col in COLUMNS:
        if col in df.columns:
            pct = (df[col].astype(str).str.strip() != "").mean() * 100
            log.info(f"  {col:<22}: %{pct:>5.1f}")

    log.info(f"\n  TOPLAM: {len(df)}")
    export = df.drop(columns=["ym"], errors="ignore")
    try:
        export.to_excel(OUTPUT_EXCEL, index=False, engine="openpyxl")
        log.info(f"  Excel yazildi: {OUTPUT_EXCEL}")
    except Exception as e:
        log.warning(f"  Excel yazilamadi ({e}) — CSV duruyor.")
    log.info(f"  Cikti : {OUTPUT_CSV}  +  {OUTPUT_EXCEL}")

# ─────────────────────────────────────────────────────────────────────────────
# Giris
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    log.info("=" * 60)
    log.info(f"{OPERATOR} Scraper — {len(COLUMNS)} kolon | ana liste + cozulmus + kategoriler")
    log.info(f"Tarih  : {DATE_START}  →  {DATE_END}")
    log.info(f"Cikti  : {OUTPUT_CSV}  +  {OUTPUT_EXCEL}")
    log.info(f"Kayit  : Her {SAVE_EVERY_N} sayfada bir")
    log.info("=" * 60)
    scrape()
