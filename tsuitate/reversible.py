"""復元できるマスキング。

個人情報を `[PERSON_1]` のような番号付きのプレースホルダーに置き換え、プレースホルダーと
元の文字列の対応を返す。その対応で、プレースホルダーを元の文字列へ戻せる。

標準ライブラリだけに依存する。
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from .spans import iter_checked_spans

# この関数が作るプレースホルダーの形。`[{ラベル}_{番号}]`。番号は1以上で、先頭に0を付けない。
_PLACEHOLDER = re.compile(r"\[([^\[\]]+)_([1-9][0-9]*)\]")


class PlaceholderCollisionError(ValueError):
    """引き継いだ `mapping` のプレースホルダーと同じ文字列が、入力の文章に含まれている。"""


@dataclass(frozen=True)
class Masked:
    """復元できる形でマスキングした結果。

    `mapping` は元の個人情報を含む。外部へ送らない・ログに出さない（`repr` にも出ない）。
    """

    text: str  # プレースホルダーに置き換えた文章
    mapping: dict[str, str] = field(repr=False)  # プレースホルダー → 元の文字列

    def restore(self, text: str) -> str:
        """`text` の中のプレースホルダーを、元の文字列に戻す。"""
        return restore_text(text, self.mapping)


def _check_mapping(text: str, mapping: Mapping[str, str] | None) -> None:
    """引き継ぐ `mapping` の検査。`None` なら何もしない。

    キーがプレースホルダーの形でなければ `ValueError`。キーが `text` に含まれていれば
    `PlaceholderCollisionError`。どちらも、挿入順で最初の該当キーをメッセージに含める。
    """
    if mapping is None:
        return
    for key in mapping:
        if not isinstance(key, str) or _PLACEHOLDER.fullmatch(key) is None:
            raise ValueError(
                f"mapping のキーがプレースホルダーの形（[ラベル_番号]）でない: {key!r}"
            )
    for key in mapping:
        if key in text:
            raise PlaceholderCollisionError(
                f"mapping のプレースホルダーと同じ文字列が text に含まれている: {key}"
            )


def mask_reversible_text(
    text: str,
    entities: Sequence[tuple[int, int, str]],
    *,
    mapping: Mapping[str, str] | None = None,
) -> Masked:
    """各スパンの文字列を番号付きのプレースホルダー `[{ラベル}_{番号}]` に置き換える。

    `entities` は `(start, end, label)` の列で、開始位置の昇順でなくてもよい。番号は
    ラベルごとに、文章の中の出現順に1から付く。同じラベルで同じ文字列のスパンは、同じ
    プレースホルダーになる。返す `Masked` の `mapping` が、プレースホルダーと元の文字列の
    対応である。`masked.restore(masked.text)` は `text` に戻る。

    `mapping` に前回の結果の `Masked.mapping` を渡すと、すでにある文字列は同じ
    プレースホルダーになり、新しい文字列にはそのラベルの最大の番号の次の番号が付く。
    渡した `mapping` は変更しない。`text` にもとから含まれる文字列と同じプレースホルダーは
    作らない（その番号を飛ばす）。

    範囲外のスパン・重なるスパン・空文字列か `[`・`]` を含むラベル・プレースホルダーの形で
    ないキーを持つ `mapping` は `ValueError`。隣り合うスパンは許す。

    既知の制約:
    - 引き継いだ `mapping` のプレースホルダーと同じ文字列を含む入力（利用者が `[PERSON_1]`
      と書いた文章や、すでにマスキングした文章）は、その `mapping` ではマスキングできず
      `PlaceholderCollisionError` になる。
    - 過去の入力にプレースホルダーと同じ形の文字列（例: `[PERSON_5]`）がもとから含まれて
      いて、あとの呼び出しでその番号が割り当てられると、履歴の中のその文字列は復元で置き換わる。
    """
    _check_mapping(text, mapping)
    result: dict[str, str] = {} if mapping is None else dict(mapping)

    # (ラベル, 元の文字列) → 挿入順で最初のプレースホルダー。ラベル → 番号の最大値。
    # キーは検査済みの形なので、最後の `_` の前がラベル、後ろが番号に一意に決まる。
    reusable: dict[tuple[str, str], str] = {}
    max_numbers: dict[str, int] = {}
    for key, value in result.items():
        matched = _PLACEHOLDER.fullmatch(key)
        if matched is None:  # `_check_mapping` を通っていれば起きない
            raise ValueError(f"mapping のキーがプレースホルダーの形でない: {key!r}")
        label, number = matched.group(1), int(matched.group(2))
        max_numbers[label] = max(max_numbers.get(label, 0), number)
        if isinstance(value, str):
            reusable.setdefault((label, value), key)

    parts: list[str] = []
    position = 0
    for start, end, label in iter_checked_spans(text, entities):
        if label == "" or "[" in label or "]" in label:
            raise ValueError(f"ラベルが空、または [ か ] を含む: {label!r}")
        original = text[start:end]
        placeholder = reusable.get((label, original))
        if placeholder is None:
            number = max_numbers.get(label, 0) + 1
            placeholder = f"[{label}_{number}]"
            # 入力にもとからある文字列と同じプレースホルダーは使わない。
            while placeholder in text:
                number += 1
                placeholder = f"[{label}_{number}]"
            max_numbers[label] = number
            result[placeholder] = original
            reusable[(label, original)] = placeholder
        parts.append(text[position:start])
        parts.append(placeholder)
        position = end
    parts.append(text[position:])
    return Masked(text="".join(parts), mapping=result)


def restore_text(text: str, mapping: Mapping[str, str]) -> str:
    """`text` の中の `mapping` のキーを、対応する値に置き換える。

    左から右へ見て、同じ位置から始まるキーが複数あれば最も長いものを使う。置き換えた
    結果をもう一度置き換えることはしない。`mapping` にない文字列（`mapping` にない番号の
    プレースホルダーなど）はそのまま残す。キーに空文字列があれば `ValueError`。
    """
    if not mapping:
        return text
    if "" in mapping:
        raise ValueError("mapping のキーに空文字列がある")
    pattern = re.compile(
        "|".join(re.escape(key) for key in sorted(mapping, key=len, reverse=True))
    )
    # 関数で置き換える（値の中のバックスラッシュを置換の記法として解釈させない）。
    return pattern.sub(lambda matched: mapping[matched.group(0)], text)
