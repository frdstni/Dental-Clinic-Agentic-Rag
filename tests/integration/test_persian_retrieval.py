from pathlib import Path

import pytest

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
        "برای نوبت‌گیری با شمارهٔ [شمارهٔ پذیرش] تماس بگیرید.", encoding="utf-8"
    )
    return create_bm25_rag_service(directory)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("پنجشنبه بازید؟", "پنجشنبه‌ها"),
        ("ساعت کاری کلینیک چیست؟", "۹ صبح"),
        ("جمعه تعطیلید؟", "جمعه"),
        ("عصب کشی دارید؟", "عصب‌کشی"),
        ("عصبكشي", "عصب‌کشی"),
        ("جرم گيري انجام می‌دید؟", "جرم‌گیری"),
        ("نوبت گیری", "نوبت‌گیری"),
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
