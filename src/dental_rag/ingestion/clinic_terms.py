import re
import unicodedata

_LETTERS = str.maketrans("يك", "یک", "ـ")
_WEEK = ("شنبه", "یکشنبه", "دوشنبه", "سهشنبه", "چهارشنبه", "پنجشنبه", "جمعه")
_DETAIL_TERMS = {
    "هزینه",
    "آدرس",
    "شماره",
    "بیمه",
    "آنلاین",
    "اقساط",
    "پرداخت",
    "ضمانت",
    "بیحسی",
    "بیهوشی",
    "پارکینگ",
    "کارت",
    "سن",
    "بیعانه",
}
_SERVICE_TERMS = {
    "ایمپلنت",
    "ارتودنسی",
    "لمینت",
    "روکش",
    "بلیچینگ",
    "کامپوزیت",
    "جرمگیری",
    "عصبکشی",
    "ترمیم",
}
_OPENING_TERMS = {"باز", "بازه", "بازید", "بازین", "تعطیل", "ساعت"}
_CLAUSE_BOUNDARY = re.compile(r"\s+و\s+|[؟?؛]\s*")
_ADVANCE_TERMS = {"زودتر", "قبل", "پیشتر"}
_ARRIVAL_TERMS = {"بیام", "بیایم", "بیایید", "برسم", "برسید", "حاضر", "حضور", "مراجعه"}
_URL = re.compile(r"(?:https?://|www\.)[^\s<>]+", re.IGNORECASE)
_DURATION = re.compile(
    r"(?:\d+|نیم|یک|دو|سه|چهار|پنج|شش|هفت|هشت|نه|ده|چند)\s*(دقیقه|ساعت|روز|هفته|ماه|سال)\b"
)
_COMPOUND = re.compile(
    r"\b(عصب\s*کشی|جرم\s*گیری|پاک\s*سازی|بی\s*حسی|پیش\s*پرداخت|نوبت\s*گیری|دندان\s*پزشکی|"
    r"(?:یک|دو|سه|چهار|پنج)\s*شنبه)\b"
)
_ALIASES = {
    "ساعات": "ساعت",
    "خدماتی": "خدمات",
    "روزهای": "روز",
    "روزها": "روز",
    "روزهایی": "روز",
    "تعطیله": "تعطیل",
    "تعطیلید": "تعطیل",
    "تعطیلین": "تعطیل",
    "بگیرم": "گرفتن",
    "بگیریم": "گرفتن",
    "گارانتی": "ضمانت",
    "ضمانتنامه": "ضمانت",
    "ایمپلنتی": "ایمپلنت",
    "کارتخوان": "کارت",
    "پیشپرداخت": "بیعانه",
    "سنی": "سن",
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
    "کنسل": "لغو",
    "کنسلی": "لغو",
    "وقت": "نوبت",
    "وقتم": "نوبت",
    "نوبتم": "نوبت",
    "اورژانسی": "اورژانس",
}
_FILLER = set(
    "کلینیک دندانپزشکی در از تا با برای به و یا را رو که چه چی چگونه چطور آیا لطفا "
    "است هست دارید دارین انجام می دید دهید میشه شود چیست چقدر چنده کاری ها های هم".split()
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
    if {"درمان", "ریشه"}.issubset(words) and "دندان" in words:
        extra.add("عصبکشی")
    if {"پر", "کردن"}.issubset(words):
        extra.add("ترمیم")
    if "پاکسازی" in words:
        extra.add("جرمگیری")
    if {"کودکان", "کودک", "بیماران", "افراد"}.intersection(words) and (
        "ساله" in words or "سال" in words
    ):
        extra.add("سن")
    return words + sorted(extra.difference(words))


def query_terms(text: str) -> list[str]:
    words = tokenize(text)
    terms = [word for word in words if word not in _FILLER]
    if "روز" in terms and "کاری" in words:
        terms.extend(["ساعت", "باز"])
    if "شماره" in terms:
        terms = [word for word in terms if word != "تماس"]
    return terms


def _services(terms: set[str]) -> set[str]:
    services = _SERVICE_TERMS.intersection(terms)
    if {"درمان", "ریشه"} <= terms:
        services.add("عصبکشی")
    if "پاکسازی" in terms:
        services.add("جرمگیری")
    if "پر" in terms and (
        "کردن" in terms or any(word.startswith(("دندان", "دندون")) for word in terms)
    ):
        services.add("ترمیم")
    return services


def covered_terms(terms: set[str], words: list[str]) -> frozenset[str]:
    """Represent the requested aspects supplied by one passage for MMR."""
    requested_days = terms.intersection(_WEEK)
    requested = requested_days | _services(terms)
    if requested:
        # With named days or treatments, shared modifiers such as "closed"
        # should not make an unrelated day appear to be new evidence.
        return frozenset(requested.intersection(set(words) | _services(set(words))))
    hits = terms.intersection(words)
    # In a general schedule request, disjoint time ranges answer different
    # parts of the question even though the sentences have similar embeddings.
    days = set(_WEEK).intersection(words)
    if days and "ساعت" in terms and "ساعت" in words:
        hits.update(days)
    return frozenset(hits)


def _asks_opening_hours(words: set[str]) -> bool:
    return {"ساعت", "کاری"}.issubset(words) or (
        bool(words.intersection(_WEEK)) and bool(words.intersection(_OPENING_TERMS))
    )


def split_hours_and_detail(query: str) -> tuple[str, ...]:
    """Separate an opening-hours question from a distinct clinic detail."""
    for boundary in _CLAUSE_BOUNDARY.finditer(query):
        left = query[: boundary.start()].strip()
        right = query[boundary.end() :].strip()
        left_words, right_words = set(tokenize(left)), set(tokenize(right))
        if left_words.intersection(_DETAIL_TERMS) and right_words.intersection(_DETAIL_TERMS):
            continue
        if (
            _asks_opening_hours(left_words)
            and right_words.intersection(_DETAIL_TERMS)
            or _asks_opening_hours(right_words)
            and left_words.intersection(_DETAIL_TERMS)
        ):
            return left, right
    return (query,)


def has_evidence(terms: list[str], words: list[str], content: str) -> bool:
    required = (_DETAIL_TERMS | {"لغو", "اورژانس"}).intersection(terms)
    if {"اقساط", "بیعانه"}.intersection(required):
        required.discard("پرداخت")
    if not required.issubset(words):
        return False
    # Instructions for booking do not establish whether walk-ins are allowed.
    if "بدون" in terms and {"نوبت", "نوبتگیری"}.intersection(terms):
        if not (
            {"نوبت", "نوبتگیری"}.intersection(words)
            and {"بدون", "اجباری", "الزامی", "ضروری", "الزام", "نیازی"}.intersection(words)
        ):
            return False
    # A generic mention of clinic services cannot establish a specific treatment.
    # Allow complementary passages in questions about several topics.
    treatments = _services(set(terms))
    if (
        treatments
        and treatments.isdisjoint(_services(set(words)))
        and not (
            set(_WEEK).intersection(terms).intersection(words)
            or {"ساعت", "نوبت", "نوبتگیری"}.intersection(terms).intersection(words)
        )
    ):
        return False
    if _ADVANCE_TERMS.intersection(terms) and _ARRIVAL_TERMS.intersection(terms):
        if not (_ADVANCE_TERMS.intersection(words) and _ARRIVAL_TERMS.intersection(words)):
            return False
    # Closing time and the last time patients are admitted may differ.
    if "پذیرش" in terms and {"آخرین", "پایان"}.intersection(terms):
        if "پذیرش" not in words or not {"آخرین", "تا", "پایان"}.intersection(words):
            return False
    titles = {"پزشک", "دکتر", "دندانپزشک"}
    if {"نام", "اسم"}.intersection(terms) and titles.intersection(terms):
        # A title alone ("after examination by the dentist") does not name anyone.
        non_names = _FILLER | {"ارائه", "معالج", "متخصص", "عمومی", "مرکز", "مطب", "شما", "ما"}
        if not any(
            word in titles and following.isalpha() and following not in non_names
            for word, following in zip(words, words[1:], strict=False)
        ):
            return False
    if "لینک" in terms and not _URL.search(content):
        return False
    units = {"دقیقه", "ساعت", "روز", "هفته", "ماه", "سال"}.intersection(terms)
    # "چند روز" asks for a duration, "ساعت چند روز شنبه" asks for a clock time.
    asks_duration = any(
        word == "چند" and unit in units and (i == 0 or terms[i - 1] != "ساعت")
        for i, (word, unit) in enumerate(zip(terms, terms[1:], strict=False))
    )
    if "دقیقه" in terms or "مدت" in terms or asks_duration:
        durations = set(_DURATION.findall(content))
        if not durations or (units and units.isdisjoint(durations)):
            return False
        subject = set(terms) - units - {"مدت", "زمان", "طول", "چند", "کشد", "چقدره"}
        if subject and subject.isdisjoint(words):
            return False
    if "شماره" in required and not _PHONE.search(content):
        return False
    if "هزینه" in required:
        subject = set(terms) - required
        if subject and subject.isdisjoint(words):
            return False
    return True
