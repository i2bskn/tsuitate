"""窓分け・BIO のデコード・スパンの後処理・マスキング。

標準ライブラリだけに依存する。
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

# ---------------------------------------------------------------------------
# トークンの窓
# ---------------------------------------------------------------------------


def make_windows(
    n_tokens: int, size: int = 510, stride: int = 255
) -> list[tuple[int, int]]:
    """トークンの列を、最大 `size` 個の窓 `(開始, 終了)` に分ける。"""
    if size <= 0 or stride <= 0 or stride > size:
        raise ValueError(f"窓の設定が不正: size={size}, stride={stride}")
    if n_tokens < 0:
        raise ValueError(f"トークン数が負: {n_tokens}")
    if n_tokens == 0:
        return []
    if n_tokens <= size:
        return [(0, n_tokens)]
    windows: list[tuple[int, int]] = []
    start = 0
    while True:
        end = min(start + size, n_tokens)
        windows.append((start, end))
        if end == n_tokens:
            break
        start += stride
    return windows


def choose_window(index: int, windows: Sequence[tuple[int, int]]) -> int:
    """`index` のトークンのラベルを取る窓の番号を返す。

    `index` を含む窓のうち、窓の端までの距離 `min(index - s, e - 1 - index)` が最大の
    窓を選ぶ。同じなら番号が小さい窓。
    """
    best = -1
    best_margin = -1
    for number, (start, end) in enumerate(windows):
        if not start <= index < end:
            continue
        margin = min(index - start, end - 1 - index)
        if margin > best_margin:
            best = number
            best_margin = margin
    if best < 0:
        raise ValueError(f"トークンを含む窓がない: index={index}")
    return best


# ---------------------------------------------------------------------------
# BIO のデコード
# ---------------------------------------------------------------------------


def _split_tag(tag: str, prefixes: str) -> tuple[str, str]:
    """ラベルを（接頭辞, カテゴリ）に分ける。`O` は `("O", "")`。"""
    if tag == "O":
        return "O", ""
    prefix, sep, category = tag.partition("-")
    if sep == "" or len(prefix) != 1 or prefix not in prefixes or category == "":
        raise ValueError(f"ラベルの形式が不正: {tag!r}")
    return prefix, category


def decode_bio(
    tags: Sequence[str], spans: Sequence[tuple[int, int]]
) -> list[tuple[int, int, str]]:
    """BIO のラベル列を `(開始, 終了, カテゴリ)` の列にする。

    `I-X` は、直前のトークンが同じ `X` のエンティティならそれを伸ばし、そうでなければ
    新しいエンティティを始める。幅0のトークンは、ラベルにかかわらず読み飛ばす。
    """
    if len(tags) != len(spans):
        raise ValueError(
            f"ラベルと区間の数が一致しない: {len(tags)} と {len(spans)}"
        )
    entities: list[tuple[int, int, str]] = []
    current: list | None = None  # [開始, 終了, カテゴリ]
    for tag, (start, end) in zip(tags, spans):
        if start == end:
            continue
        prefix, category = _split_tag(tag, "BI")
        if prefix == "O":
            if current is not None:
                entities.append((current[0], current[1], current[2]))
                current = None
            continue
        if prefix == "I" and current is not None and current[2] == category:
            current[1] = end
            continue
        if current is not None:
            entities.append((current[0], current[1], current[2]))
        current = [start, end, category]
    if current is not None:
        entities.append((current[0], current[1], current[2]))
    return entities


# ---------------------------------------------------------------------------
# スパンの後処理
# ---------------------------------------------------------------------------


def trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    """区間の先頭と末尾の空白を取り除く。空になれば `None`。"""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    return start, end


# 同じカテゴリのスパンをつなぐときに、あいだにあってよい文字（半角と全角の空白）。
# タブと改行は表や一覧の区切りなので含めない。
JOINABLE_SPACES = " \u3000"


def join_across_spaces(
    text: str, entities: Sequence[tuple[int, int, str]]
) -> list[tuple[int, int, str]]:
    """空白だけを挟んで並ぶ同じカテゴリのスパンを、1つのスパンにつなぐ。

    「番地 建物名」のように値の途中の空白でスパンが分かれると、空白だけが隠れずに残る。
    あいだが `JOINABLE_SPACES` の文字だけ（1文字以上）で、カテゴリが同じときにつなぐ。
    隣り合う（あいだが0文字の）スパンと、重なるスパンはつながない。
    `entities` は開始位置の昇順で、重なりがないこと（`decode_bio` の出力）。
    """
    joined: list[tuple[int, int, str]] = []
    for start, end, category in entities:
        if joined:
            prev_start, prev_end, prev_category = joined[-1]
            gap = text[prev_end:start]
            if (
                prev_category == category
                and prev_end < start
                and all(char in JOINABLE_SPACES for char in gap)
            ):
                joined[-1] = (prev_start, end, category)
                continue
        joined.append((start, end, category))
    return joined


# 1つの値として扱う数字（半角と全角）。
DIGIT_CHARS = "0123456789０１２３４５６７８９"


def extend_over_digits(
    text: str, entities: Sequence[tuple[int, int, str]]
) -> list[tuple[int, int, str]]:
    """スパンの端が数字の並びの途中にあるとき、その並びの端まで広げる。

    口座番号のような数字の並びは複数のトークンに分かれ、トークンごとの予測が割れると
    「1183843」のうち「3」だけが隠れる。数字の並びは途中で値が変わらないものとして、
    端が数字で、その外側も数字のときに広げる。
    前のスパンの終わりと、次のスパンの始まりは越えない。広げた結果、同じ数字の並びの中で
    同じカテゴリのスパンが隣り合ったときは、1つにつなぐ。
    `entities` は開始位置の昇順で、重なりがないこと（`decode_bio` の出力）。
    """
    extended: list[tuple[int, int, str]] = []
    previous_original_end = 0
    for index, (start, end, category) in enumerate(entities):
        original_start = start
        floor = extended[-1][1] if extended else 0
        ceiling = entities[index + 1][0] if index + 1 < len(entities) else len(text)
        if text[start] in DIGIT_CHARS:
            while start > floor and text[start - 1] in DIGIT_CHARS:
                start -= 1
        if text[end - 1] in DIGIT_CHARS:
            while end < ceiling and text[end] in DIGIT_CHARS:
                end += 1
        closed_gap = (
            bool(extended)
            and extended[-1][2] == category
            and extended[-1][1] == start
            and previous_original_end < original_start
        )
        previous_original_end = entities[index][1]
        if closed_gap:
            extended[-1] = (extended[-1][0], end, category)
        else:
            extended.append((start, end, category))
    return extended


def resolve_overlaps(
    entities: Sequence[tuple[int, int, str]],
) -> list[tuple[int, int, str]]:
    """重なるスパンを1つにまとめ、`(start, end)` の昇順で重なりのない列にする。

    fast トークナイザーでは、語彙にない文字がバイト単位の複数のトークンに分かれ、同じ
    文字の区間を共有する。`decode_bio` は同じ区間のトークンでも `B-X` やカテゴリの違う
    `I-Y` が来ると新しいエンティティを始めるので、後処理までをかけた区間の列には、同じ
    区間の重複・同じ区間でラベルが違うもの・部分的に重なるものが含まれうる。
    まとめたスパンは両方の文字を含む区間になる。ラベルは、まとめられた元のスパンのうち
    文字数が最も多いもののラベル（同じ文字数なら、並べた順で先のもの）。
    隣り合うスパンはまとめない。
    """
    resolved: list[tuple[int, int, str]] = []
    best_length = 0  # 直前に残したスパンのラベルを決めた、元のスパンの文字数
    for start, end, label in sorted(entities, key=lambda e: (e[0], e[1])):
        length = end - start
        if resolved and start < resolved[-1][1]:
            prev_start, prev_end, prev_label = resolved[-1]
            if length > best_length:
                best_length = length
                prev_label = label
            resolved[-1] = (prev_start, max(prev_end, end), prev_label)
            continue
        resolved.append((start, end, label))
        best_length = length
    return resolved


# ---------------------------------------------------------------------------
# マスキング
# ---------------------------------------------------------------------------


def iter_checked_spans(
    text: str, entities: Sequence[tuple[int, int, str]]
) -> Iterator[tuple[int, int, str]]:
    """`entities` を `(start, end)` の昇順に並べ、検査を通ったスパンを順に返す。

    範囲外のスパンと、前のスパンと重なるスパンは `ValueError`。隣り合うスパンは許す。
    """
    position = 0
    for start, end, label in sorted(entities, key=lambda e: (e[0], e[1])):
        if not 0 <= start < end <= len(text):
            raise ValueError(
                f"スパンが範囲外: start={start}, end={end}, text の長さ={len(text)}"
            )
        if start < position:
            raise ValueError(
                f"スパンが前のスパンと重なる: start={start}, end={end}, "
                f"前のスパンの end={position}"
            )
        yield start, end, label
        position = end


def mask_text(
    text: str,
    entities: Sequence[tuple[int, int, str]],
    template: str = "[{label}]",
) -> str:
    """各スパンの文字列を、`template` の `{label}` をラベルに置き換えた文字列にする。

    `entities` は `(start, end, label)` の列で、開始位置の昇順でなくてもよい。
    `template` に `{label}` がなければ、すべてのスパンが同じ文字列になる。
    範囲外のスパンと、重なるスパンは `ValueError`。隣り合うスパンは許す。
    """
    parts: list[str] = []
    position = 0
    for start, end, label in iter_checked_spans(text, entities):
        parts.append(text[position:start])
        parts.append(template.replace("{label}", label))
        position = end
    parts.append(text[position:])
    return "".join(parts)
