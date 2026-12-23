"""Pashto text normalizer. Version it: any rule change makes old WER/CER numbers incomparable."""
import re
import unicodedata

VERSION = "1.1"

# Keyboard variants only. ی ي ې ۍ ئ are different sounds and are NEVER merged here.
CHAR_MAP = str.maketrans({
    "\u0643": "\u06A9",  # ك -> ک
    "\u06AF": "\u06AB",  # گ -> ګ
    "\u0649": "\u06CC",  # ى -> ی
    "\u06D2": "\u06CC",  # ے -> ی  (Peshawar spelling)
    "\u06C1": "\u0647",  # ہ -> ه
    "\u06BE": "\u0647",  # ھ -> ه
    "\u06D5": "\u0647",  # ە -> ه
    "\u06C2": "\u06C0",  # ۂ -> ۀ  (Urdu keyboard)
    "\u0679": "\u067C",  # ٹ -> ټ  (Urdu keyboard)
    "\u0688": "\u0689",  # ڈ -> ډ
    "\u0691": "\u0693",  # ڑ -> ړ
})
LETTERS = "ءآأؤئابةتثجحخدذرزسشصضطظعغفقلمنهويپټځڅچډړږژښکګڼۀیۍې"
DIACRITICS = re.compile(r"[\u064B-\u0653\u0655-\u065F\u0670\u0640]")  # harakat + kashida
INVISIBLE = re.compile(r"[\u00AD\u200B\u200D-\u200F\u202A-\u202E\u2066-\u2069\uFEFF]")
MEDIAL_YEH = re.compile("\u06CC(?=[%s])" % LETTERS)

UNITS = "صفر يو دوه درې څلور پنځه شپږ اووه اته نهه".split()
TEENS = "لس يوولس دولس ديارلس څوارلس پنځلس شپاړس اوولس اتلس نولس".split()
TWENTIES = ["شل", "يوويشت", "دوه ويشت", "درويشت", "څلېرويشت", "پنځه ويشت",
            "شپږ ويشت", "اووه ويشت", "اته ويشت", "نهه ويشت"]
TENS = {3: "دېرش", 4: "څلوېښت", 5: "پنځوس", 6: "شپېته", 7: "اويا", 8: "اتيا", 9: "نوي"}
SCALES = [(10**9, "ميليارد", "ميليارده"), (10**6, "ميليون", "ميليونه"), (1000, "زر", "زره")]


def number_to_words(n: int) -> str:
    """Cardinals below 10^12, default (masculine) forms."""
    if n < 10:
        return UNITS[n]
    if n < 20:
        return TEENS[n - 10]
    if n < 30:
        return TWENTIES[n - 20]
    if n < 100:
        t, u = divmod(n, 10)
        return TENS[t] if u == 0 else f"{UNITS[u]} {TENS[t]}"
    if n < 1000:
        h, r = divmod(n, 100)
        head = "سل" if h == 1 else f"{UNITS[h]} سوه"
        return head if r == 0 else f"{head} او {number_to_words(r)}"
    for value, one, many in SCALES:
        if n >= value:
            q, r = divmod(n, value)
            if q == 1:
                head = one if value == 1000 else f"يو {one}"
            else:
                head = f"{number_to_words(q)} {many}"
            return head if r == 0 else f"{head} او {number_to_words(r)}"


NUMBER = re.compile(r"\d+(?:[,\u066C]\d{3})*(?:[.\u066B]\d+)?")


def _spell(match: re.Match) -> str:
    raw = re.sub(r"[,\u066C]", "", match.group()).replace("\u066B", ".")
    whole, _, frac = raw.partition(".")
    # Phone numbers, codes, leading zeros: digit by digit.
    if len(whole) > 12 or (len(whole) > 1 and whole[0] == "0"):
        words = " ".join(UNITS[int(d)] for d in whole)
    else:
        words = number_to_words(int(whole))
    if frac:
        words += " اعشاريه " + " ".join(UNITS[int(d)] for d in frac)
    return f" {words} "


def normalize(text: str, mode: str = "asr") -> str:
    """mode='asr': no punctuation. mode='tts': keep pause punctuation."""
    if mode not in ("asr", "tts"):
        raise ValueError("mode must be 'asr' or 'tts'")
    text = unicodedata.normalize("NFKC", text)  # also fixes PDF presentation forms
    text = INVISIBLE.sub("", text).replace("\u200C", " ")
    text = DIACRITICS.sub("", text).translate(CHAR_MAP)
    text = (
        text.replace("\u062D\u0654", "\u0681")
        .replace("\u06CC\u0654", "\u0626")
        .replace("\u0647\u0654", "\u06C0")
    )
    text = text.replace("\u0654", "")
    # Any Unicode decimal digit (Arabic-Indic, Persian) -> ASCII
    text = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)
    text = re.sub(r"[%\u066A]", " سلنه ", text)
    text = NUMBER.sub(_spell, text)
    text = MEDIAL_YEH.sub("\u064A", text)  # medial ی looks identical to ي

    if mode == "tts":
        text = text.translate(str.maketrans({",": "،", "?": "؟", ";": "؛", "\u06D4": "."}))
        keep = set("،.؟!؛")
    else:
        keep = set()
    text = "".join(c if c in keep or unicodedata.category(c)[0] not in "PS" else " " for c in text)
    return " ".join(text.split())


def is_clean(text: str) -> bool:
    """Training filter: reject Latin or foreign-script leftovers. Never use to drop test rows."""
    allowed = set(LETTERS + " ،.؟!؛")
    return bool(text) and set(text) <= allowed