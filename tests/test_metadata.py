"""matrices.meta.json space entries."""

from psytwill.metadata import _space_entry
from psytwill.spaces import detect_embedding_spaces


def test_embedding_pattern_placeholder_matches_the_index_width():
    three = detect_embedding_spaces([f"minilm_{i:03d}" for i in range(4)])["minilm"]
    four = detect_embedding_spaces([f"ebind_{i:04d}" for i in range(1024)])["ebind"]
    assert _space_entry(three)["pattern"] == "minilm_{NNN}"
    assert _space_entry(four)["pattern"] == "ebind_{NNNN}"
    assert _space_entry(four)["range"] == [0, 1023]
