from pathlib import Path
from unittest.mock import Mock

import pytest

from dental_rag.agent.answer import AnswerGenerator
from dental_rag.agent.general_dental import GeneralDentalAgent
from dental_rag.agent.router import AgentRouter
from dental_rag.application.chat import create_chat_handler
from dental_rag.application.factory import create_bm25_rag_service
from dental_rag.application.rag_service import RagService


@pytest.fixture(scope="module")
def clinic(tmp_path_factory: pytest.TempPathFactory) -> RagService:
    directory = tmp_path_factory.mktemp("clinic")
    (directory / "hours.txt").write_text(
        "کلینیک پنجشنبه‌ها از ساعت ۹ صبح تا ۱ ظهر باز است. کلینیک جمعه تعطیل است.",
        encoding="utf-8",
    )
    (directory / "services.txt").write_text(
        "خدمات کلینیک\n\nدرمان ریشهٔ دندان به عصب‌کشی هم معروف است. جرم‌گیری در کلینیک انجام می‌شود.",
        encoding="utf-8",
    )
    (directory / "appointments.txt").write_text(
        "برای نوبت‌گیری با شمارهٔ [شمارهٔ پذیرش] تماس بگیرید. "
        "برای لغو نوبت، نام و زمان نوبت را به پذیرش اعلام کنید.",
        encoding="utf-8",
    )
    return create_bm25_rag_service(directory)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("پنجشنبه بازید؟", "پنجشنبه‌ها"),
        ("از چند صبح روز پنجشنبه مطب باز است؟", "پنجشنبه"),
        ("ساعت کاری کلینیک چیست؟", "۹ صبح"),
        ("جمعه تعطیلید؟", "جمعه"),
        ("عصب کشی دارید؟", "عصب‌کشی"),
        ("عصبكشي", "عصب‌کشی"),
        ("جرم گيري انجام می‌دید؟", "جرم‌گیری"),
        ("نوبت گیری", "نوبت‌گیری"),
        ("میشه وقت قبلیم رو کنسل کنم؟", "لغو نوبت"),
    ],
)
def test_persian_matches(clinic: RagService, query: str, expected: str) -> None:
    result = clinic.retrieve_with_quality(query)
    assert result.quality.passed
    assert expected in str(result.results[0].payload["content"])
    assert all(item.score > 0 for item in result.results)


@pytest.mark.parametrize(
    "query",
    [
        "آدرس کلینیک کجاست؟",
        "هزینه ایمپلنت در کلینیک چقدر است؟",
        "قیمت جرم گیری چنده؟",
        "شماره تماس",
        "کلینیک؟",
        "نوبت اورژانسی هم می‌دهید؟",
        "برای نوبت باید چقدر زودتر بیام؟",
        "؟؟؟",
    ],
)
def test_insufficient_evidence(clinic: RagService, query: str) -> None:
    assert not clinic.retrieve_with_quality(query).quality.passed


def test_real_phone(tmp_path: Path) -> None:
    (tmp_path / "contact.txt").write_text("تلفن پذیرش ۰۲۱-۱۲۳۴۵۶۷۸", encoding="utf-8")
    assert create_bm25_rag_service(tmp_path).retrieve_with_quality("شماره تماس").quality.passed


def test_workdays_include_opening_hours(clinic: RagService) -> None:
    result = clinic.retrieve_with_quality("روزهای کاری کلینیک")
    assert any("پنجشنبه" in str(item.payload["content"]) for item in result.results)


def test_service_list_includes_descriptions(clinic: RagService) -> None:
    result = clinic.retrieve_with_quality("چه خدماتی دارید؟")
    assert any("جرم‌گیری" in str(item.payload["content"]) for item in result.results)


def test_weekday_ranges_preserve_passage_and_exclude_other_days(tmp_path: Path) -> None:
    hours = "از یکشنبه تا چهارشنبه باز هستیم."
    (tmp_path / "hours.txt").write_text(hours, encoding="utf-8")
    service = create_bm25_rag_service(tmp_path)
    for day in ("یکشنبه", "دوشنبه", "سه‌شنبه", "چهارشنبه"):
        result = service.retrieve_with_quality(day)
        assert result.quality.passed
        assert result.results[0].payload["content"] == hours
    assert not service.retrieve_with_quality("پنجشنبه").quality.passed
    assert not service.retrieve_with_quality("شنبه").quality.passed


def test_booking_and_duration_require_specific_evidence(tmp_path: Path) -> None:
    path = tmp_path / "service.txt"
    path.write_text(
        "رزرو نوبت با تلفن است. جرم‌گیری انجام می‌شود. معاینه ۱۵ دقیقه طول می‌کشد.",
        encoding="utf-8",
    )
    service = create_bm25_rag_service(tmp_path)
    assert not service.retrieve_with_quality("لینک رزرو آنلاین نوبت").quality.passed
    assert not service.retrieve_with_quality("جرم گیری چند دقیقه طول می‌کشد؟").quality.passed
    assert service.retrieve_with_quality("مدت معاینه").quality.passed
    path.write_text(
        "نوبت اینترنتی در https://example.org/book قابل رزرو است. جرم‌گیری ۳۰ دقیقه است.",
        encoding="utf-8",
    )
    service = create_bm25_rag_service(tmp_path)
    assert service.retrieve_with_quality("لینک رزرو آنلاین نوبت").quality.passed
    assert service.retrieve_with_quality("جرم گیری چند دقیقه طول می‌کشد؟").quality.passed


@pytest.mark.parametrize(
    ("query", "generic", "specific"),
    [
        ("آخرین ساعت پذیرش", "ساعت پایان کار ۱۸ است.", "پذیرش تا ساعت ۱۷ است."),
        ("پرداخت اقساطی ترمیم", "ترمیم با پرداخت نقدی است.", "ترمیم به شکل قسطی ممکن است."),
        ("نام پزشک درمان ریشه", "درمان ریشه داریم.", "پزشک درمان ریشه دکتر نمونه است."),
        ("نام دکتر", "پس از معاینهٔ دندان‌پزشک ارائه می‌شود.", "دکتر نمونه معاینه می‌کند."),
        ("خدمات ایمپلنت دارید؟", "خدمات ترمیم داریم.", "خدمات ایمپلنت داریم."),
        ("ضمانت ترمیم چند سال است؟", "ترمیم انجام می‌شود.", "ضمانت ترمیم یک سال است."),
        ("برای نوبت چند روز منتظر بمونم؟", "نوبت در ساعات کاری.", "انتظار نوبت دو روز است."),
        ("برای کشیدن از بیحسی استفاده می‌کنید؟", "کشیدن با معاینه.", "کشیدن با بی‌حسی."),
        ("کارت بانکی برای درمان قبول دارید؟", "درمان داریم.", "پرداخت با کارتخوان ممکن است."),
        ("رزرو وقت بیعانه می‌خواد؟", "رزرو وقت با تلفن است.", "رزرو وقت پیش‌پرداخت ندارد."),
        ("بدون نوبت میشه مراجعه کرد؟", "نوبت با تلفن است.", "گرفتن نوبت قبلی الزامی است."),
        ("پذیرش از چه سنی است؟", "ضمانت ترمیم ۲ سال است.", "کودکان بالای ۶ سال پذیرش می‌شوند."),
        ("نوبت اورژانسی", "رزرو نوبت با تلفن است.", "نوبت اورژانسی با هماهنگی پذیرش ممکن است."),
        (
            "برای نوبت باید چقدر زودتر بیام؟",
            "نوبت را با تماس رزرو کنید.",
            "برای نوبت ۱۵ دقیقه زودتر در کلینیک حاضر شوید.",
        ),
    ],
)
def test_specific_details_require_support(
    tmp_path: Path, query: str, generic: str, specific: str
) -> None:
    path = tmp_path / "details.txt"
    path.write_text(generic, encoding="utf-8")
    assert not create_bm25_rag_service(tmp_path).retrieve_with_quality(query).quality.passed
    path.write_text(specific, encoding="utf-8")
    assert create_bm25_rag_service(tmp_path).retrieve_with_quality(query).quality.passed


def test_chat_replies_to_supported_part_and_declares_missing_price(clinic: RagService) -> None:
    query = "پنجشنبه‌ها مطب بازه و هزینهٔ جرم‌گیری چقدره؟"
    llm = Mock()
    llm.generate.side_effect = ["clinic", "پنجشنبه‌ها از ۹ صبح تا ۱ ظهر باز هستیم."]
    chat = create_chat_handler(
        clinic, AnswerGenerator(llm), AgentRouter(llm), Mock(spec=GeneralDentalAgent),
    )

    answer = chat(query, [])

    assert "۹ صبح تا ۱ ظهر" in answer
    assert "برای «هزینهٔ جرم‌گیری چقدره؟» اطلاعات کافی در اسناد کلینیک پیدا نشد." in answer
    assert "hours.txt" in answer
    assert "هزینهٔ جرم‌گیری چقدره؟" not in llm.generate.call_args.args[0]


def test_mixed_question_can_retrieve_both_parts(tmp_path: Path) -> None:
    (tmp_path / "hours.txt").write_text("پنجشنبه‌ها تا ۱ ظهر باز است.", encoding="utf-8")
    (tmp_path / "prices.txt").write_text("هزینهٔ جرم‌گیری ۱۰۰ واحد است.", encoding="utf-8")
    service = create_bm25_rag_service(tmp_path)

    result = service.retrieve_with_quality("هزینه جرم‌گیری چقدره و پنجشنبه‌ها بازید؟")

    assert result.quality.passed
    assert {row.payload["source"] for row in result.results} == {"hours.txt", "prices.txt"}
    assert result.unanswered_queries == ()


def test_service_paraphrases_and_disjoint_topics(tmp_path: Path) -> None:
    (tmp_path / "care.txt").write_text(
        "درمان ریشهٔ دندان انجام می‌شود. پر کردن دندان پس از معاینه است. "
        "جرم‌گیری و پاک‌سازی دندان موجود است.", encoding="utf-8",
    )
    service = create_bm25_rag_service(tmp_path)
    assert service.retrieve_with_quality("عصب کشی دارید؟").quality.passed
    assert service.retrieve_with_quality("برای پاکسازی میشه پیش شما بیام؟").quality.passed
    assert len(service.retrieve_context("دندون پر می‌کنین و جرمگیری هم دارین؟")) == 2
    assert len(service.retrieve_context("درمان ریشه و جرم گیری انجام می‌دین؟")) == 2
