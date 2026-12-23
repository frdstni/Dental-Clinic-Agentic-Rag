import re
import unicodedata

_LETTERS = str.maketrans("يك", "یک", "ـ")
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


def query_terms(text: str) -> list[str]:
    words = tokenize(text)
    terms = [word for word in words if word not in _FILLER]
    if "روز" in terms and "کاری" in words:
        terms.extend(["ساعت", "باز"])
    if "شماره" in terms:
        terms = [word for word in terms if word != "تماس"]
    return terms


def has_evidence(terms: list[str], words: list[str], content: str) -> bool:
    # A service mention alone cannot answer a price or contact question.
    required = {"هزینه", "آدرس", "شماره", "بیمه"}.intersection(terms)
    if not required.issubset(words):
        return False
    if "شماره" in required and not _PHONE.search(content):
        return False
    if "هزینه" in required:
        subject = set(terms) - required
        if subject and subject.isdisjoint(words):
            return False
    return True
