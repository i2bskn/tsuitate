"""学習済みのモデルで文章から個人情報を検出・マスキングする。

`torch`・`transformers` はメソッドの中で import する（どちらも入っていない Python でも、
このモジュールを import できるようにするため）。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from .reversible import Masked, _check_mapping, mask_reversible_text
from .spans import (
    choose_window,
    decode_bio,
    extend_over_digits,
    join_across_spaces,
    make_windows,
    mask_text,
    resolve_overlaps,
    trim_span,
)

Encode = Callable[[object, str], "tuple[list[int], list[tuple[int, int]]]"]


@dataclass(frozen=True)
class Entity:
    """検出した個人情報の1つ。"""

    start: int  # 文章の中の開始位置（文字単位）
    end: int  # 終了位置（この位置の文字は含まない）
    label: str  # カテゴリ。例: "PERSON"
    text: str  # 文章の start から end までの文字列


def _encode_fast(tokenizer, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """既定の `encode`。fast トークナイザーが返すオフセットをそのまま使う。"""
    if not getattr(tokenizer, "is_fast", False):
        raise TypeError(
            "fast トークナイザーだけに対応している: "
            f"{type(tokenizer).__name__}"
        )
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [int(token_id) for token_id in encoded["input_ids"]]
    spans = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
    if len(ids) != len(spans):
        raise RuntimeError(
            f"トークンID列と区間の数が一致しない: {len(ids)} と {len(spans)}"
        )
    return ids, spans


def _check_spans(spans: list[tuple[int, int]], text_len: int) -> None:
    """区間の検査。満たさなければ `RuntimeError`（空の結果にして続行しない）。

    各トークンで `0 <= start <= end <= len(text)`。隣り合うトークンは「前と同じ区間」か
    「`start` が前の `end` 以上」のどちらか。
    """
    previous: tuple[int, int] | None = None
    for index, (start, end) in enumerate(spans):
        if not 0 <= start <= end <= text_len:
            raise RuntimeError(
                f"トークンの区間が範囲外: 番号={index}, start={start}, end={end}, "
                f"text の長さ={text_len}"
            )
        if previous is not None and (start, end) != previous and start < previous[1]:
            raise RuntimeError(
                f"トークンの区間が昇順でない: 番号={index}, "
                f"前=[{previous[0]}, {previous[1]}), いま=[{start}, {end})"
            )
        previous = (start, end)


def _load_id2label(config) -> list[str]:
    """`config` の `id2label` を番号順の列にする。"""
    mapping = {int(index): label for index, label in config.id2label.items()}
    if sorted(mapping) != list(range(len(mapping))):
        raise RuntimeError(f"id2label の番号が 0 からの連番でない: {sorted(mapping)}")
    return [mapping[index] for index in range(len(mapping))]


class Detector:
    """トークナイザーとモデルを持ち、文章から個人情報を検出する。"""

    def __init__(
        self,
        tokenizer,
        model,
        *,
        device: str = "cpu",
        max_length: int = 512,
        stride: int = 256,
        encode: Encode | None = None,
    ) -> None:
        """`max_length` は特殊トークンを含む1窓の最大トークン数、`stride` は窓のずらし幅。

        `encode` は `(tokenizer, text)` からトークンID列と各トークンの区間を返す関数
        （省略すると fast トークナイザーのオフセットを使う）。
        """
        if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
            raise RuntimeError("トークナイザーに cls_token_id または sep_token_id がない")
        id2label = _load_id2label(model.config)

        import torch

        self.tokenizer = tokenizer
        self.model = model
        self.id2label = id2label
        self.device = torch.device(device)
        self.max_length = max_length
        self.stride = stride
        self.encode: Encode = _encode_fast if encode is None else encode
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path,
        *,
        device: str = "cpu",
        max_length: int = 512,
        stride: int = 256,
        revision: str | None = None,
    ) -> Detector:
        """保存されたモデル（ディレクトリまたは Hugging Face のモデル名）を読む。

        `revision` には Hugging Face のリポジトリのタグ・ブランチ・コミットのハッシュを渡す。
        渡さなければ最新のものを読む。
        """
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        kwargs = {} if revision is None else {"revision": revision}
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **kwargs)
        model = AutoModelForTokenClassification.from_pretrained(
            model_name_or_path, **kwargs
        )
        return cls(
            tokenizer, model, device=device, max_length=max_length, stride=stride
        )

    def _run_window(self, window_ids: list[int]) -> list[int]:
        """1窓ぶんのトークンを推論し、特殊トークンを除いた各トークンのラベル番号を返す。"""
        import torch

        ids = [self.tokenizer.cls_token_id, *window_ids, self.tokenizer.sep_token_id]
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.model(
                input_ids=input_ids, attention_mask=torch.ones_like(input_ids)
            ).logits
        if tuple(logits.shape) != (1, len(ids), len(self.id2label)):
            raise RuntimeError(
                f"logits の形が入力と合わない: {tuple(logits.shape)}, "
                f"トークン数={len(ids)}, ラベル数={len(self.id2label)}"
            )
        return logits[0, 1:-1].argmax(dim=-1).tolist()

    def detect_spans(self, text: str) -> list[tuple[int, int, str]]:
        """1件を推論し、元の `text` 上の `(start, end, ラベル)` を返す。

        後処理までをかけた区間をそのまま返す。重なりを含みうる。通常は `detect` を使う。
        """
        ids, token_spans = self.encode(self.tokenizer, text)
        if len(ids) != len(token_spans):
            raise RuntimeError(
                f"トークンID列と区間の数が一致しない: {len(ids)} と {len(token_spans)}"
            )
        _check_spans(token_spans, len(text))
        if not ids:
            return []
        windows = make_windows(len(ids), size=self.max_length - 2, stride=self.stride)
        window_labels = [self._run_window(ids[start:end]) for start, end in windows]
        tags: list[str] = []
        for index in range(len(ids)):
            number = choose_window(index, windows)
            tags.append(self.id2label[window_labels[number][index - windows[number][0]]])
        entities = join_across_spaces(
            text, extend_over_digits(text, decode_bio(tags, token_spans))
        )
        for start, end, label in entities:
            if not start < end:
                raise RuntimeError(
                    f"デコードした区間が不正: start={start}, end={end}, ラベル={label}"
                )
        return entities

    def detect(self, text: str) -> list[Entity]:
        """文章から個人情報を検出し、開始位置の昇順の `Entity` の列を返す。

        スパンの先頭と末尾の空白は含めない。重なるスパンは1つにまとめる（両方の文字を
        含む区間になり、ラベルは文字数の多いほうのもの）。
        """
        trimmed: list[tuple[int, int, str]] = []
        for start, end, label in self.detect_spans(text):
            span = trim_span(text, start, end)
            if span is None:
                continue
            trimmed.append((span[0], span[1], label))
        return [
            Entity(start, end, label, text[start:end])
            for start, end, label in resolve_overlaps(trimmed)
        ]

    def mask(self, text: str, template: str = "[{label}]") -> str:
        """検出した個人情報を、`template` の `{label}` をラベルに置き換えた文字列にする。"""
        return mask_text(
            text, [(e.start, e.end, e.label) for e in self.detect(text)], template
        )

    def mask_reversible(
        self, text: str, *, mapping: Mapping[str, str] | None = None
    ) -> Masked:
        """検出した個人情報を番号付きのプレースホルダーに置き換え、元の文字列との対応を返す。

        `mapping` に前回の結果の `Masked.mapping` を渡すと、同じ文字列は同じ
        プレースホルダーになる。詳しくは `mask_reversible_text` を参照。
        """
        # `mapping` の検査で失敗する入力は、推論の前に失敗させる。
        _check_mapping(text, mapping)
        return mask_reversible_text(
            text, [(e.start, e.end, e.label) for e in self.detect(text)], mapping=mapping
        )
