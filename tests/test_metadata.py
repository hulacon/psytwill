"""matrices.meta.json space entries."""

from psytwill.metadata import _space_entry
from psytwill.spaces import detect_embedding_spaces


def test_embedding_pattern_placeholder_matches_the_index_width():
    three = detect_embedding_spaces([f"minilm_{i:03d}" for i in range(4)])["minilm"]
    four = detect_embedding_spaces([f"ebind_{i:04d}" for i in range(1024)])["ebind"]
    assert _space_entry(three)["pattern"] == "minilm_{NNN}"
    assert _space_entry(four)["pattern"] == "ebind_{NNNN}"
    assert _space_entry(four)["range"] == [0, 1023]


def test_each_matrix_records_whether_its_columns_were_zscored():
    import pandas as pd

    from psytwill.matrices import compute_matrix
    from psytwill.metadata import build_metadata
    from psytwill.spaces import detect_spaces

    df = pd.DataFrame({"emotion_joy": [0.1, 0.7, 0.2], "emotion_fear": [0.9, 0.3, 0.8],
                       "loudness_db": [-20.0, -18.0, -25.0], "loudness_rms": [0.1, 0.2, 0.05]})
    spaces = detect_spaces(df.columns)
    results = [compute_matrix(df, spaces[name]) for name in ("emotion", "loudness")]
    meta = build_metadata([{"path": "x.csv", "rows": 3, "label_column": "(row order)"}],
                          results, {r.key: f"{r.key}.csv" for r in results}, None, None, 0)
    assert meta["matrices"]["emotion__correlation"]["column_zscore"] is False
    assert meta["matrices"]["loudness__correlation"]["column_zscore"] is True
