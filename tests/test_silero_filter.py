from engines.silero_engine import has_cyrillic, prepare_text


def test_has_cyrillic_true_for_russian():
    assert has_cyrillic("Привет")


def test_has_cyrillic_false_for_latin():
    assert not has_cyrillic("Hello there")


def test_has_cyrillic_false_for_punctuation():
    assert not has_cyrillic("!?.,  123")


def test_prepare_text_drops_non_cyrillic():
    assert prepare_text("Hello there") == ""


def test_prepare_text_keeps_cyrillic_sentence():
    assert prepare_text("Привет, как дела?") == "Привет, как дела?"
