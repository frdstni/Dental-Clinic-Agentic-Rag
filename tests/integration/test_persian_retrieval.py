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
