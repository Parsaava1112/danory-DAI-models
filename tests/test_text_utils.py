from dai.utils import clean_document, normalize_persian


def test_persian_normalization():
    assert normalize_persian("ك ي") == "ک ی"


def test_clean_document_filters_short_text():
    assert clean_document("سلام") == ""
    assert "[EMAIL]" in clean_document("این یک متن آزمایشی دارای ایمیل person@example.com است و طول کافی دارد.")
