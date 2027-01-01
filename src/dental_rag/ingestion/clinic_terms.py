import re
import unicodedata

_LETTERS = str.maketrans("يك", "یک", "ـ")
_WEEK = ("شنبه", "یکشنبه", "دوشنبه", "سهشنبه", "چهارشنبه", "پنجشنبه", "جمعه")
_URL = re.compile(r"(?:https?://|www\.)[^\s<>]+", re.IGNORECASE)
_DURATION = re.compile(r"(?:\d+|نیم|یک|دو|سه|چهار|پنج|چند)\s*(?:دقیقه|ساعت)\b")
_COMPOUND = re.compile(
    r"\b(عصب\s*کشی|جرم\s*گیری|نوبت\s*گیری|دندان\s*پزشکی|"
    r"(?:یک|دو|سه|چهار|پنج)\s*شنبه)\b"
)
_ALIASES = {
    "ساعات": "ساعت",
    "خدماتی": "خدمات",
    "روزهای": "روز",
    "روزها": "روز",
    "تلفن": "شماره",
    "قیمت": "هزینه",
    "تعرفه": "هزینه",
    "نشانی": "آدرس",
    "اینترنتی": "آنلاین",
    "پیوند": "لینک",
    "ساعتی": "ساعت",
    "اقساطی": "اقساط",
    "قسطی": "اقساط",
    "دکتری": "دکتر",
}
_FILLER = set(
    "کلینیک دندانپزشکی در از تا با برای به و یا را رو که چه چی چگونه چطور آیا لطفا "
    "است هست دارید دارین انجام می دید دهید میشه شود چیست چقدر چنده کاری ها های".split()
)
_PHONE = re.compile(r"(?<!\d)(?:\d[ ()-]*){6,14}\d(?!\d)")


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).translate(_LETTERS).lower()
    text = re.sub(r"[\u064b-\u065f\u0670]", "", text).replace("\u200c", " ")
    text = _COMPOUND.sub(lambda match: "".join(match.group().split()), text)
    return [_ALIASES.get(word, word) for word in re.findall(r"\w+", text)]


def document_terms(text: str) -> list[str]:
    words = tokenize(text)
    extra: set[str] = set()
    for start, separator, end in zip(words, words[1:], words[2:], strict=False):
        if separator == "تا" and start in _WEEK and end in _WEEK:
            # Index interior days without changing the passage shown to the model.
            extra.update(_WEEK[_WEEK.index(start) + 1 : _WEEK.index(end)])
    if _URL.search(text):
        extra.update(("لینک", "آنلاین"))
    return words + sorted(extra.difference(words))


def query_terms(text: str) -> list[str]:
    words = tokenize(text)
    terms = [word for word in words if word not in _FILLER]
    if "روز" in terms and "کاری" in words:
        terms.extend(["ساعت", "باز"])
    if "شماره" in terms:
        terms = [word for word in terms if word != "تماس"]
    return terms


def has_evidence(terms: list[str], words: list[str], content: str) -> bool:
    required = {"هزینه", "آدرس", "شماره", "بیمه", "آنلاین", "اقساط", "پرداخت"}.intersection(terms)
    if "اقساط" in required:
        required.discard("پرداخت")
    if not required.issubset(words):
        return False
    # Closing time and the last time patients are admitted may differ.
    if "پذیرش" in terms and {"آخرین", "پایان"}.intersection(terms):
        if "پذیرش" not in words or not {"آخرین", "تا", "پایان"}.intersection(words):
            return False
    titles = {"پزشک", "دکتر", "دندانپزشک"}
    if {"نام", "اسم"}.intersection(terms) and titles.intersection(terms):
        if not titles.intersection(words):
            return False
    if "لینک" in terms and not _URL.search(content):
        return False
    if "دقیقه" in terms or "مدت" in terms or {"چند", "ساعت"}.issubset(terms):
        if not _DURATION.search(content):
            return False
        subject = set(terms) - {"دقیقه", "ساعت", "مدت", "زمان", "طول", "چند", "کشد", "چقدره"}
        if subject and subject.isdisjoint(words):
            return False
    if "شماره" in required and not _PHONE.search(content):
        return False
    if "هزینه" in required:
        subject = set(terms) - required
        if subject and subject.isdisjoint(words):
            return False
    return True
