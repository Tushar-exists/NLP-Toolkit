from tools import answer, summarise, translate

TEXT = (
    "The Delhi Metro opened in 2002 and now carries millions of passengers every day. "
    "It connects the city with Gurugram, Noida and Faridabad, and has cut traffic on "
    "several of the busiest roads in the region."
)


def test_real_models(tmp_path):
    summary = summarise(TEXT)
    print("SUMMARY:", summary)
    assert summary

    for language in ("Hindi", "Tamil", "Santali"):
        translation = translate("The train leaves at nine.", language)
        print(f"{language.upper()}:", translation)
        assert translation and not translation.isascii()

    file = tmp_path / "metro.txt"
    file.write_text(TEXT, encoding="utf-8")
    reply = answer(str(file), "When did the Delhi Metro open?")
    print("ANSWER:", reply)
    assert "2002" in reply
