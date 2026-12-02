import guards


def test_char_count_keeps_indic_combining_marks():
    assert guards.char_count("Hello, OTP 42!") == 10
    assert guards.char_count("चारि") == 4          # च ा र ि : the two vowel signs are category Mc
    assert guards.char_count("தமிழ்") == 5         # includes the pulli (virama)
