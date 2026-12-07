import pytest

from app.chunking import split_text


def test_short_text_is_one_chunk():
    assert split_text("hello world", 100, 10) == ["hello world"]


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = split_text(text, chunk_size=200, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    # consecutive chunks share some text
    assert any(w in chunks[1] for w in chunks[0].split()[-5:])


def test_no_content_lost():
    text = " ".join(f"w{i}" for i in range(300))
    chunks = split_text(text, 120, 30)
    joined = " ".join(chunks)
    assert all(f"w{i}" in joined for i in range(300))


def test_zero_overlap_terminates():
    assert len(split_text("a " * 500, 100, 0)) >= 9


def test_empty_text():
    assert split_text("   \n\n  ", 100, 10) == []


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, 150), (100, -1)])
def test_invalid_arguments(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", size, overlap)
