"""`tsuitate.Detector` の検査。

本物のモデルは読まず、偽のトークナイザーと偽のモデルを使う。推論を含むテストは `torch` が
要るので、入っていない Python では飛ばす。
"""

from __future__ import annotations

import importlib.util
import unittest

import tsuitate
from tsuitate import Detector, Entity

HAS_TORCH = importlib.util.find_spec("torch") is not None

CLS_ID = 1
SEP_ID = 2
# 1文字を2トークンに分けるとき、2つ目のトークンのIDに足す値。
SECOND_PIECE = 0x200000

LABELS = [
    "O",
    "B-PERSON",
    "I-PERSON",
    "B-ADDRESS",
    "I-ADDRESS",
    "B-BANK_ACCOUNT_NUMBER",
    "I-BANK_ACCOUNT_NUMBER",
]
ID2LABEL = dict(enumerate(LABELS))


class FakeTokenizer:
    """1文字1トークンの偽のトークナイザー。トークンIDは文字のコードポイント。

    `skip_spaces` が真なら、空白の文字にはトークンを作らない。`split_chars` の文字は、
    同じ区間の2トークンに分ける（語彙にない文字の再現）。
    """

    def __init__(
        self,
        *,
        skip_spaces: bool = False,
        split_chars: str = "",
        cls_token_id: int | None = CLS_ID,
        sep_token_id: int | None = SEP_ID,
        is_fast: bool = True,
    ) -> None:
        self.skip_spaces = skip_spaces
        self.split_chars = split_chars
        self.cls_token_id = cls_token_id
        self.sep_token_id = sep_token_id
        self.is_fast = is_fast

    def __call__(
        self, text: str, add_special_tokens: bool, return_offsets_mapping: bool
    ) -> dict:
        assert add_special_tokens is False
        assert return_offsets_mapping is True
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        for index, char in enumerate(text):
            if self.skip_spaces and char.isspace():
                continue
            ids.append(ord(char))
            offsets.append((index, index + 1))
            if char in self.split_chars:
                ids.append(ord(char) + SECOND_PIECE)
                offsets.append((index, index + 1))
        return {"input_ids": ids, "offset_mapping": offsets}


class FakeConfig:
    def __init__(self, id2label: dict) -> None:
        self.id2label = id2label


class FakeOutput:
    def __init__(self, logits) -> None:
        self.logits = logits


class FakeModel:
    """トークンIDごとに決めたラベルを出す偽のモデル。

    `tags` は「文字（またはトークンID）→ ラベル」の対応。ないトークンは `O`。
    `edge_o` が真なら、各窓の先頭と末尾のトークン（特殊トークンの隣）に、入力に
    かかわらず `O` を出す。`extra_labels` は `logits` のラベルの列を余分に増やす数。
    """

    def __init__(
        self,
        tags: dict | None = None,
        *,
        id2label: dict | None = None,
        edge_o: bool = False,
        extra_labels: int = 0,
    ) -> None:
        self.config = FakeConfig(ID2LABEL if id2label is None else id2label)
        self.tags = {
            (ord(key) if isinstance(key, str) else key): LABELS.index(tag)
            for key, tag in (tags or {}).items()
        }
        self.edge_o = edge_o
        self.extra_labels = extra_labels
        self.moved_to = None
        self.eval_called = False
        self.window_lengths: list[int] = []

    def to(self, device):
        self.moved_to = device
        return self

    def eval(self):
        self.eval_called = True
        return self

    def __call__(self, input_ids, attention_mask):
        import torch

        assert bool((attention_mask == 1).all())
        assert tuple(attention_mask.shape) == tuple(input_ids.shape)
        ids = input_ids[0].tolist()
        assert ids[0] == CLS_ID and ids[-1] == SEP_ID
        self.window_lengths.append(len(ids) - 2)
        numbers = [self.tags.get(token_id, 0) for token_id in ids]
        if self.edge_o and len(ids) > 2:
            numbers[1] = 0
            numbers[-2] = 0
        logits = torch.zeros((1, len(ids), len(LABELS) + self.extra_labels))
        for position, number in enumerate(numbers):
            logits[0, position, number] = 1.0
        return FakeOutput(logits)


PERSON_TAGS = {"田": "B-PERSON", "中": "I-PERSON"}


class ImportTest(unittest.TestCase):
    def test_public_names(self) -> None:
        self.assertEqual(
            tsuitate.__all__,
            [
                "Detector",
                "Entity",
                "mask_text",
                "Masked",
                "PlaceholderCollisionError",
                "mask_reversible_text",
                "restore_text",
            ],
        )
        self.assertIs(tsuitate.Detector, Detector)
        self.assertIs(tsuitate.Entity, Entity)
        self.assertTrue(callable(tsuitate.mask_text))


class InitErrorTest(unittest.TestCase):
    """`torch` を import する前に起きるエラー。`torch` がなくても実行する。"""

    def test_missing_cls_token_id(self) -> None:
        with self.assertRaises(RuntimeError) as caught:
            Detector(FakeTokenizer(cls_token_id=None), FakeModel())
        self.assertIn("cls_token_id", str(caught.exception))

    def test_missing_sep_token_id(self) -> None:
        with self.assertRaises(RuntimeError) as caught:
            Detector(FakeTokenizer(sep_token_id=None), FakeModel())
        self.assertIn("sep_token_id", str(caught.exception))

    def test_id2label_is_not_consecutive(self) -> None:
        for id2label in ({0: "O", 2: "B-PERSON"}, {"1": "O", "2": "B-PERSON"}):
            with self.subTest(id2label=id2label):
                with self.assertRaises(RuntimeError) as caught:
                    Detector(FakeTokenizer(), FakeModel(id2label=id2label))
                self.assertIn("id2label", str(caught.exception))


@unittest.skipUnless(HAS_TORCH, "torch が入っていない")
class DetectTest(unittest.TestCase):
    def test_init_moves_model_and_sets_eval(self) -> None:
        model = FakeModel()
        Detector(FakeTokenizer(), model)
        self.assertEqual(str(model.moved_to), "cpu")
        self.assertTrue(model.eval_called)

    def test_id2label_with_string_keys(self) -> None:
        id2label = {str(index): label for index, label in ID2LABEL.items()}
        detector = Detector(FakeTokenizer(), FakeModel(PERSON_TAGS, id2label=id2label))
        self.assertEqual(detector.detect("田中です"), [Entity(0, 2, "PERSON", "田中")])

    def test_detect_returns_entities(self) -> None:
        tags = {**PERSON_TAGS, "東": "B-ADDRESS", "京": "I-ADDRESS"}
        detector = Detector(FakeTokenizer(), FakeModel(tags))
        entities = detector.detect("私は田中、東京在住")
        self.assertEqual(
            entities,
            [Entity(2, 4, "PERSON", "田中"), Entity(5, 7, "ADDRESS", "東京")],
        )
        first = entities[0]
        self.assertIsInstance(first, Entity)
        self.assertEqual(
            (first.start, first.end, first.label, first.text), (2, 4, "PERSON", "田中")
        )

    def test_no_entities(self) -> None:
        detector = Detector(FakeTokenizer(), FakeModel())
        self.assertEqual(detector.detect("こんにちは"), [])
        self.assertEqual(detector.mask("こんにちは"), "こんにちは")

    def test_empty_text(self) -> None:
        model = FakeModel(PERSON_TAGS)
        detector = Detector(FakeTokenizer(), model)
        self.assertEqual(detector.detect_spans(""), [])
        self.assertEqual(detector.detect(""), [])
        self.assertEqual(detector.mask(""), "")
        self.assertEqual(model.window_lengths, [])

    def test_text_without_tokens(self) -> None:
        model = FakeModel(PERSON_TAGS)
        detector = Detector(FakeTokenizer(skip_spaces=True), model)
        self.assertEqual(detector.detect_spans(" \u3000\n"), [])
        self.assertEqual(detector.detect(" \u3000\n"), [])
        self.assertEqual(model.window_lengths, [])

    def test_text_without_tokens_ignores_invalid_window_settings(self) -> None:
        detector = Detector(FakeTokenizer(), FakeModel(), max_length=4, stride=10)
        self.assertEqual(detector.detect(""), [])

    def test_detect_spans_keeps_spaces_and_overlaps(self) -> None:
        # 「 」は I-PERSON、語彙にない「𠮷」は2トークンに分かれて違うカテゴリの B- が付く。
        tags = {
            "田": "I-PERSON",
            "中": "I-PERSON",
            " ": "I-PERSON",
            "𠮷": "B-PERSON",
            ord("𠮷") + SECOND_PIECE: "B-ADDRESS",
        }
        detector = Detector(FakeTokenizer(split_chars="𠮷"), FakeModel(tags))
        text = "x 田中 yと𠮷z"
        self.assertEqual(
            detector.detect_spans(text),
            [(1, 5, "PERSON"), (7, 8, "PERSON"), (7, 8, "ADDRESS")],
        )
        self.assertEqual(
            detector.detect(text),
            [Entity(2, 4, "PERSON", "田中"), Entity(7, 8, "PERSON", "𠮷")],
        )

    def test_split_char_with_two_categories(self) -> None:
        tags = {"𠮷": "B-PERSON", ord("𠮷") + SECOND_PIECE: "B-ADDRESS"}
        detector = Detector(FakeTokenizer(split_chars="𠮷"), FakeModel(tags))
        text = "𠮷です"
        self.assertEqual(
            detector.detect_spans(text), [(0, 1, "PERSON"), (0, 1, "ADDRESS")]
        )
        self.assertEqual(detector.detect(text), [Entity(0, 1, "PERSON", "𠮷")])
        self.assertEqual(detector.mask(text), "[PERSON]です")

    def test_extends_over_digits(self) -> None:
        detector = Detector(FakeTokenizer(), FakeModel({"3": "B-BANK_ACCOUNT_NUMBER"}))
        text = "番号12345です"
        self.assertEqual(detector.detect_spans(text), [(2, 7, "BANK_ACCOUNT_NUMBER")])
        self.assertEqual(
            detector.detect(text), [Entity(2, 7, "BANK_ACCOUNT_NUMBER", "12345")]
        )

    def test_joins_across_spaces(self) -> None:
        tags = {
            "東": "B-ADDRESS",
            "京": "I-ADDRESS",
            "港": "B-ADDRESS",
            "区": "I-ADDRESS",
        }
        detector = Detector(FakeTokenizer(), FakeModel(tags))
        self.assertEqual(
            detector.detect("東京 港区です"), [Entity(0, 5, "ADDRESS", "東京 港区")]
        )
        self.assertEqual(
            detector.detect("東京\u3000港区"), [Entity(0, 5, "ADDRESS", "東京\u3000港区")]
        )
        # 改行を挟むスパンはつながない。
        self.assertEqual(
            detector.detect("東京\n港区"),
            [Entity(0, 2, "ADDRESS", "東京"), Entity(3, 5, "ADDRESS", "港区")],
        )

    def test_trims_spaces(self) -> None:
        tags = {char: "I-PERSON" for char in "田中 \u3000"}
        detector = Detector(FakeTokenizer(), FakeModel(tags))
        text = "x \u3000田中 y"
        self.assertEqual(detector.detect_spans(text), [(1, 6, "PERSON")])
        self.assertEqual(detector.detect(text), [Entity(3, 5, "PERSON", "田中")])

    def test_drops_space_only_span(self) -> None:
        detector = Detector(FakeTokenizer(), FakeModel({" ": "B-PERSON"}))
        text = "a b"
        self.assertEqual(detector.detect_spans(text), [(1, 2, "PERSON")])
        self.assertEqual(detector.detect(text), [])
        self.assertEqual(detector.mask(text), text)

    def test_multiple_windows_give_the_same_result(self) -> None:
        tags = {**PERSON_TAGS, "東": "B-ADDRESS", "京": "I-ADDRESS", "3": "B-PERSON"}
        text = "私は田中中中、東京京京京京に住む田中です。番号は12345、東京。" * 3
        single_model = FakeModel(tags)
        single = Detector(FakeTokenizer(), single_model)
        expected = single.detect(text)
        self.assertEqual(single_model.window_lengths, [len(text)])
        self.assertGreater(len(expected), 5)

        for max_length, stride in ((10, 4), (10, 8), (7, 1), (34, 16)):
            with self.subTest(max_length=max_length, stride=stride):
                model = FakeModel(tags)
                detector = Detector(
                    FakeTokenizer(), model, max_length=max_length, stride=stride
                )
                self.assertEqual(detector.detect(text), expected)
                self.assertEqual(detector.detect_spans(text), single.detect_spans(text))
                self.assertGreater(len(model.window_lengths), 1)
                self.assertLessEqual(max(model.window_lengths), max_length - 2)

    def test_uses_window_far_from_edges(self) -> None:
        # 窓は (0, 8)・(4, 12)・(8, 16)。エンティティ（2〜14）は窓の境界をまたぐ。
        text = "。。田中中中中中中中中中中中。。"
        self.assertEqual(len(text), 16)
        model = FakeModel(PERSON_TAGS, edge_o=True)
        detector = Detector(FakeTokenizer(), model, max_length=10, stride=4)
        self.assertEqual(detector.detect(text), [Entity(2, 14, "PERSON", text[2:14])])
        self.assertEqual(model.window_lengths, [8, 8, 8])

        # 偽のモデルが窓の端に `O` を出していることの確認（文章の先頭のトークン）。
        self.assertEqual(detector.detect("田中中"), [Entity(1, 2, "PERSON", "中")])

    def test_mask(self) -> None:
        tags = {**PERSON_TAGS, "東": "B-ADDRESS", "京": "I-ADDRESS"}
        detector = Detector(FakeTokenizer(), FakeModel(tags))
        text = "私は田中、東京在住"
        self.assertEqual(detector.mask(text), "私は[PERSON]、[ADDRESS]在住")
        self.assertEqual(detector.mask(text, "■"), "私は■、■在住")
        self.assertEqual(detector.mask(text, "<{label}>"), "私は<PERSON>、<ADDRESS>在住")
        self.assertEqual(
            detector.mask(text),
            tsuitate.mask_text(
                text, [(e.start, e.end, e.label) for e in detector.detect(text)]
            ),
        )

    def test_encode_argument_is_used(self) -> None:
        calls: list[tuple[object, str]] = []

        def encode(tokenizer, text):
            # 2文字を1トークンにする。IDは1文字目のコードポイント。
            calls.append((tokenizer, text))
            ids = [ord(text[i]) for i in range(0, len(text), 2)]
            spans = [(i, min(i + 2, len(text))) for i in range(0, len(text), 2)]
            return ids, spans

        # fast でないトークナイザーでも、`encode` を渡せば既定の関数は使われない。
        tokenizer = FakeTokenizer(is_fast=False)
        detector = Detector(tokenizer, FakeModel({"田": "B-PERSON"}), encode=encode)
        self.assertEqual(detector.detect("田中です"), [Entity(0, 2, "PERSON", "田中")])
        self.assertEqual(calls, [(tokenizer, "田中です")])


@unittest.skipUnless(HAS_TORCH, "torch が入っていない")
class DetectErrorTest(unittest.TestCase):
    def test_invalid_window_settings(self) -> None:
        for max_length, stride in ((6, 5), (2, 1), (512, 0), (1, 256)):
            with self.subTest(max_length=max_length, stride=stride):
                detector = Detector(
                    FakeTokenizer(),
                    FakeModel(PERSON_TAGS),
                    max_length=max_length,
                    stride=stride,
                )
                with self.assertRaises(ValueError):
                    detector.detect("田中です")

    def test_encode_returns_mismatched_lengths(self) -> None:
        detector = Detector(
            FakeTokenizer(), FakeModel(), encode=lambda tokenizer, text: ([1, 2], [(0, 1)])
        )
        with self.assertRaises(RuntimeError) as caught:
            detector.detect("田中")
        self.assertIn("一致しない", str(caught.exception))

    def test_encode_returns_out_of_range_span(self) -> None:
        for spans in ([(0, 1), (1, 3)], [(-1, 1), (1, 2)], [(1, 0), (1, 2)]):
            with self.subTest(spans=spans):
                detector = Detector(
                    FakeTokenizer(),
                    FakeModel(),
                    encode=lambda tokenizer, text, spans=spans: ([10, 11], spans),
                )
                with self.assertRaises(RuntimeError) as caught:
                    detector.detect("田中")
                self.assertIn("範囲外", str(caught.exception))

    def test_encode_returns_unordered_spans(self) -> None:
        for spans in ([(1, 2), (0, 1)], [(0, 2), (1, 2)]):
            with self.subTest(spans=spans):
                detector = Detector(
                    FakeTokenizer(),
                    FakeModel(),
                    encode=lambda tokenizer, text, spans=spans: ([10, 11], spans),
                )
                with self.assertRaises(RuntimeError) as caught:
                    detector.detect("田中")
                self.assertIn("昇順でない", str(caught.exception))

    def test_invalid_spans_are_checked_even_without_tokens_to_run(self) -> None:
        # 既定の `encode` の戻り値にも検査がかかる。
        class BrokenTokenizer(FakeTokenizer):
            def __call__(self, text, add_special_tokens, return_offsets_mapping):
                return {"input_ids": [10], "offset_mapping": [(0, len(text) + 1)]}

        detector = Detector(BrokenTokenizer(), FakeModel())
        with self.assertRaises(RuntimeError):
            detector.detect_spans("田中")

    def test_default_encode_rejects_mismatched_lengths(self) -> None:
        class BrokenTokenizer(FakeTokenizer):
            def __call__(self, text, add_special_tokens, return_offsets_mapping):
                return {"input_ids": [10, 11], "offset_mapping": [(0, 1)]}

        detector = Detector(BrokenTokenizer(), FakeModel())
        with self.assertRaises(RuntimeError):
            detector.detect_spans("田中")

    def test_slow_tokenizer_without_encode(self) -> None:
        detector = Detector(FakeTokenizer(is_fast=False), FakeModel(PERSON_TAGS))
        for method in (detector.detect_spans, detector.detect, detector.mask):
            with self.subTest(method=method.__name__):
                with self.assertRaises(TypeError) as caught:
                    method("田中です")
                self.assertIn("FakeTokenizer", str(caught.exception))

    def test_logits_shape_mismatch(self) -> None:
        detector = Detector(FakeTokenizer(), FakeModel(PERSON_TAGS, extra_labels=1))
        with self.assertRaises(RuntimeError) as caught:
            detector.detect("田中です")
        self.assertIn("logits", str(caught.exception))


@unittest.skipUnless(HAS_TORCH, "torch が入っていない")
class MaskReversibleTest(unittest.TestCase):
    TAGS = {**PERSON_TAGS, "東": "B-ADDRESS", "京": "I-ADDRESS"}

    def test_mask_reversible(self) -> None:
        detector = Detector(FakeTokenizer(), FakeModel(self.TAGS))
        text = "私は田中、東京在住。田中です"
        masked = detector.mask_reversible(text)
        self.assertIsInstance(masked, tsuitate.Masked)
        self.assertEqual(masked.text, "私は[PERSON_1]、[ADDRESS_1]在住。[PERSON_1]です")
        self.assertEqual(masked.mapping, {"[PERSON_1]": "田中", "[ADDRESS_1]": "東京"})
        self.assertEqual(masked.restore(masked.text), text)
        self.assertEqual(
            masked,
            tsuitate.mask_reversible_text(
                text, [(e.start, e.end, e.label) for e in detector.detect(text)]
            ),
        )

    def test_mapping_is_carried_over(self) -> None:
        tags = {**self.TAGS, "中": "B-PERSON", "田": "I-PERSON"}
        detector = Detector(FakeTokenizer(), FakeModel(tags))
        first = detector.mask_reversible("中田です")
        self.assertEqual(first.mapping, {"[PERSON_1]": "中田"})
        text = "田と中田、東京在住"
        self.assertEqual(
            detector.detect(text),
            [
                Entity(0, 1, "PERSON", "田"),
                Entity(2, 4, "PERSON", "中田"),
                Entity(5, 7, "ADDRESS", "東京"),
            ],
        )
        second = detector.mask_reversible(text, mapping=first.mapping)
        self.assertEqual(second.text, "[PERSON_2]と[PERSON_1]、[ADDRESS_1]在住")
        self.assertEqual(
            list(second.mapping.items()),
            [("[PERSON_1]", "中田"), ("[PERSON_2]", "田"), ("[ADDRESS_1]", "東京")],
        )
        self.assertEqual(first.mapping, {"[PERSON_1]": "中田"})
        self.assertEqual(second.restore(second.text), text)

    def test_no_entities(self) -> None:
        detector = Detector(FakeTokenizer(), FakeModel())
        masked = detector.mask_reversible("こんにちは")
        self.assertEqual(masked.text, "こんにちは")
        self.assertEqual(masked.mapping, {})
        given = {"[PERSON_1]": "田中"}
        masked = detector.mask_reversible("こんにちは", mapping=given)
        self.assertEqual(masked.text, "こんにちは")
        self.assertEqual(masked.mapping, given)
        self.assertIsNot(masked.mapping, given)

    def test_mapping_is_keyword_only(self) -> None:
        detector = Detector(FakeTokenizer(), FakeModel(self.TAGS))
        with self.assertRaises(TypeError):
            detector.mask_reversible("田中です", {})

    def test_mapping_key_in_text_fails_before_inference(self) -> None:
        model = FakeModel(self.TAGS)
        detector = Detector(FakeTokenizer(), model)
        with self.assertRaises(tsuitate.PlaceholderCollisionError) as caught:
            detector.mask_reversible(
                "[PERSON_1]と田中です", mapping={"[PERSON_1]": "佐藤"}
            )
        self.assertIn("[PERSON_1]", str(caught.exception))
        self.assertEqual(model.window_lengths, [])

    def test_invalid_mapping_key_fails_before_inference(self) -> None:
        for key in ("<NAME>", "", "[PERSON_01]", 1):
            with self.subTest(key=key):
                model = FakeModel(self.TAGS)
                detector = Detector(FakeTokenizer(), model)
                with self.assertRaises(ValueError) as caught:
                    detector.mask_reversible("田中です", mapping={key: "佐藤"})
                self.assertIs(type(caught.exception), ValueError)
                self.assertEqual(model.window_lengths, [])


@unittest.skipUnless(HAS_TORCH, "torch が入っていない")
class FromPretrainedTest(unittest.TestCase):
    def _load(self, **kwargs):
        from unittest import mock

        calls = []

        def fake(kind):
            def from_pretrained(name, **kw):
                calls.append((kind, name, kw))
                return FakeTokenizer() if kind == "tokenizer" else FakeModel()

            return from_pretrained

        with (
            mock.patch("transformers.AutoTokenizer.from_pretrained", fake("tokenizer")),
            mock.patch(
                "transformers.AutoModelForTokenClassification.from_pretrained",
                fake("model"),
            ),
        ):
            detector = Detector.from_pretrained("someone/model", **kwargs)
        return detector, calls

    def test_without_revision_passes_no_revision(self) -> None:
        detector, calls = self._load()
        self.assertIsInstance(detector, Detector)
        self.assertEqual(
            calls, [("tokenizer", "someone/model", {}), ("model", "someone/model", {})]
        )

    def test_revision_is_passed_to_both(self) -> None:
        _, calls = self._load(revision="v0.1.0")
        self.assertEqual(
            calls,
            [
                ("tokenizer", "someone/model", {"revision": "v0.1.0"}),
                ("model", "someone/model", {"revision": "v0.1.0"}),
            ],
        )


if __name__ == "__main__":
    unittest.main()
