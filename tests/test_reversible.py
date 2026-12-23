"""`tsuitate.reversible` の検査（復元できるマスキング）。

標準ライブラリだけで実行できる。
"""

from __future__ import annotations

import random
import unittest

import tsuitate
from tsuitate.reversible import (
    Masked,
    PlaceholderCollisionError,
    mask_reversible_text,
    restore_text,
)

TEXT = "山田太郎さんと佐藤さんに連絡。山田太郎さんが先。"
YAMADA_1 = (0, 6, "PERSON")
SATO = (7, 11, "PERSON")
YAMADA_2 = (15, 21, "PERSON")

# 形の合わない `mapping` のキー。
INVALID_KEYS = ("a[", "[PERSON_1]さん", "[PERSON_1][X_1]", "", "<NAME>", "[PERSON_01]", "[PERSON_0]", 1)


def assert_plain_value_error(case: unittest.TestCase, caught) -> None:
    """`ValueError` そのものであること（`PlaceholderCollisionError` ではない）。"""
    case.assertIs(type(caught.exception), ValueError)


def reference_restore(text: str, mapping: dict[str, str]) -> str:
    """`restore_text` の定義どおりの素朴な実装（左から右へ、同じ位置では最も長いキー）。"""
    parts: list[str] = []
    position = 0
    while position < len(text):
        keys = [key for key in mapping if text.startswith(key, position)]
        if keys:
            key = max(keys, key=len)
            parts.append(mapping[key])
            position += len(key)
        else:
            parts.append(text[position])
            position += 1
    return "".join(parts)


class MaskReversibleTextTest(unittest.TestCase):
    def test_spec_example(self) -> None:
        masked = mask_reversible_text(TEXT, [YAMADA_1, SATO, YAMADA_2])
        self.assertEqual(masked.text, "[PERSON_1]と[PERSON_2]に連絡。[PERSON_1]が先。")
        self.assertEqual(
            masked.mapping, {"[PERSON_1]": "山田太郎さん", "[PERSON_2]": "佐藤さん"}
        )
        self.assertEqual(
            masked.restore("[PERSON_2]へ先に連絡します。"), "佐藤さんへ先に連絡します。"
        )

    def test_numbers_start_at_one_for_each_label(self) -> None:
        text = "田中と東京と佐藤と大阪"
        masked = mask_reversible_text(
            text,
            [(0, 2, "PERSON"), (3, 5, "ADDRESS"), (6, 8, "PERSON"), (9, 11, "ADDRESS")],
        )
        self.assertEqual(masked.text, "[PERSON_1]と[ADDRESS_1]と[PERSON_2]と[ADDRESS_2]")
        self.assertEqual(
            list(masked.mapping.items()),
            [
                ("[PERSON_1]", "田中"),
                ("[ADDRESS_1]", "東京"),
                ("[PERSON_2]", "佐藤"),
                ("[ADDRESS_2]", "大阪"),
            ],
        )

    def test_same_label_and_string_share_a_placeholder(self) -> None:
        masked = mask_reversible_text("田中と田中", [(0, 2, "PERSON"), (3, 5, "PERSON")])
        self.assertEqual(masked.text, "[PERSON_1]と[PERSON_1]")
        self.assertEqual(masked.mapping, {"[PERSON_1]": "田中"})

    def test_same_string_with_different_labels(self) -> None:
        masked = mask_reversible_text(
            "田中と田中", [(0, 2, "PERSON"), (3, 5, "ORGANIZATION")]
        )
        self.assertEqual(masked.text, "[PERSON_1]と[ORGANIZATION_1]")
        self.assertEqual(
            masked.mapping, {"[PERSON_1]": "田中", "[ORGANIZATION_1]": "田中"}
        )

    def test_different_strings_are_not_merged(self) -> None:
        masked = mask_reversible_text("山田と山田太郎", [(0, 2, "PERSON"), (3, 7, "PERSON")])
        self.assertEqual(masked.text, "[PERSON_1]と[PERSON_2]")

    def test_unsorted_entities_are_numbered_in_text_order(self) -> None:
        masked = mask_reversible_text(TEXT, [YAMADA_2, SATO, YAMADA_1])
        self.assertEqual(masked.text, "[PERSON_1]と[PERSON_2]に連絡。[PERSON_1]が先。")
        self.assertEqual(
            list(masked.mapping.items()),
            [("[PERSON_1]", "山田太郎さん"), ("[PERSON_2]", "佐藤さん")],
        )

    def test_mapping_is_carried_over(self) -> None:
        first = mask_reversible_text(TEXT, [YAMADA_1, SATO, YAMADA_2])
        second = mask_reversible_text(
            "鈴木と佐藤さんと東京",
            [(0, 2, "PERSON"), (3, 7, "PERSON"), (8, 10, "ADDRESS")],
            mapping=first.mapping,
        )
        self.assertEqual(second.text, "[PERSON_3]と[PERSON_2]と[ADDRESS_1]")
        self.assertEqual(
            list(second.mapping.items()),
            [
                ("[PERSON_1]", "山田太郎さん"),
                ("[PERSON_2]", "佐藤さん"),
                ("[PERSON_3]", "鈴木"),
                ("[ADDRESS_1]", "東京"),
            ],
        )

    def test_given_mapping_is_not_modified(self) -> None:
        given = {"[PERSON_1]": "田中"}
        masked = mask_reversible_text("佐藤です", [(0, 2, "PERSON")], mapping=given)
        self.assertEqual(given, {"[PERSON_1]": "田中"})
        self.assertIsNot(masked.mapping, given)
        self.assertEqual(masked.mapping, {"[PERSON_1]": "田中", "[PERSON_2]": "佐藤"})

        empty = mask_reversible_text("佐藤です", [], mapping=given)
        self.assertIsNot(empty.mapping, given)
        self.assertEqual(empty.mapping, given)
        empty.mapping["[PERSON_9]"] = "x"
        self.assertEqual(given, {"[PERSON_1]": "田中"})

    def test_gaps_are_not_filled(self) -> None:
        masked = mask_reversible_text(
            "佐藤です",
            [(0, 2, "PERSON")],
            mapping={"[PERSON_1]": "田中", "[PERSON_3]": "鈴木"},
        )
        self.assertEqual(masked.text, "[PERSON_4]です")

    def test_placeholder_in_text_is_skipped(self) -> None:
        text = "[PERSON_1]と書いた田中"
        masked = mask_reversible_text(text, [(14, 16, "PERSON")])
        self.assertEqual(masked.text, "[PERSON_1]と書いた[PERSON_2]")
        self.assertEqual(masked.mapping, {"[PERSON_2]": "田中"})

    def test_placeholder_in_text_is_skipped_after_mapping(self) -> None:
        text = "[PERSON_3]と書いた佐藤"
        masked = mask_reversible_text(
            text,
            [(14, 16, "PERSON")],
            mapping={"[PERSON_1]": "田中", "[PERSON_2]": "鈴木"},
        )
        self.assertEqual(masked.text, "[PERSON_3]と書いた[PERSON_4]")
        self.assertEqual(masked.mapping["[PERSON_4]"], "佐藤")

    def test_other_label_placeholder_in_text_does_not_shift_numbers(self) -> None:
        text = "[ADDRESS_1]の田中"
        masked = mask_reversible_text(text, [(12, 14, "PERSON")])
        self.assertEqual(masked.text, "[ADDRESS_1]の[PERSON_1]")

    def test_mapping_key_in_text(self) -> None:
        mapping = {"[PERSON_2]": "鈴木", "[PERSON_1]": "田中", "[ADDRESS_1]": "東京"}
        text = "[ADDRESS_1]と[PERSON_1]と佐藤"
        for entities in ([], [(23, 25, "PERSON")]):
            with self.subTest(entities=entities):
                with self.assertRaises(PlaceholderCollisionError) as caught:
                    mask_reversible_text(text, entities, mapping=mapping)
                self.assertIsInstance(caught.exception, ValueError)
                # 挿入順で最初の該当キー。
                self.assertIn("[PERSON_1]", str(caught.exception))
                self.assertNotIn("[ADDRESS_1]", str(caught.exception))
        self.assertTrue(issubclass(PlaceholderCollisionError, ValueError))

    def test_other_label_with_same_value_is_not_reused(self) -> None:
        masked = mask_reversible_text(
            "田中です", [(0, 2, "PERSON")], mapping={"[ORGANIZATION_1]": "田中"}
        )
        self.assertEqual(masked.text, "[PERSON_1]です")
        self.assertEqual(
            masked.mapping, {"[ORGANIZATION_1]": "田中", "[PERSON_1]": "田中"}
        )

    def test_invalid_mapping_keys(self) -> None:
        for key in INVALID_KEYS:
            for entities in ([], [(0, 2, "PERSON")]):
                with self.subTest(key=key, entities=entities):
                    with self.assertRaises(ValueError) as caught:
                        mask_reversible_text(
                            "田中です",
                            entities,
                            mapping={"[PERSON_1]": "佐藤", key: "鈴木"},
                        )
                    assert_plain_value_error(self, caught)
                    self.assertIn(repr(key), str(caught.exception))

    def test_first_invalid_mapping_key_is_reported(self) -> None:
        with self.assertRaises(ValueError) as caught:
            mask_reversible_text("田中", [], mapping={"<B>": "x", "<A>": "y"})
        self.assertIn("<B>", str(caught.exception))
        self.assertNotIn("<A>", str(caught.exception))

    def test_labels_with_underscores(self) -> None:
        text = "090と080と1234567"
        masked = mask_reversible_text(
            text,
            [(0, 3, "PHONE_NUMBER"), (4, 7, "PHONE_NUMBER"), (8, 15, "BANK_ACCOUNT_NUMBER")],
        )
        self.assertEqual(
            masked.text, "[PHONE_NUMBER_1]と[PHONE_NUMBER_2]と[BANK_ACCOUNT_NUMBER_1]"
        )
        second = mask_reversible_text(
            "070と7654321と090",
            [(0, 3, "PHONE_NUMBER"), (4, 11, "BANK_ACCOUNT_NUMBER"), (12, 15, "PHONE_NUMBER")],
            mapping=masked.mapping,
        )
        self.assertEqual(
            second.text, "[PHONE_NUMBER_3]と[BANK_ACCOUNT_NUMBER_2]と[PHONE_NUMBER_1]"
        )
        self.assertEqual(second.restore(second.text), "070と7654321と090")

    def test_label_that_is_a_prefix_of_another_label(self) -> None:
        # `[A_1_2]` はラベル `A_1` の2番。ラベル `A` では再利用せず、最大値にも数えない。
        masked = mask_reversible_text(
            "田中です", [(0, 2, "A")], mapping={"[A_1_2]": "田中"}
        )
        self.assertEqual(masked.text, "[A_1]です")
        self.assertEqual(masked.mapping, {"[A_1_2]": "田中", "[A_1]": "田中"})
        # ラベル `A_1` では再利用する。
        masked = mask_reversible_text(
            "田中と佐藤", [(0, 2, "A_1"), (3, 5, "A_1")], mapping={"[A_1_2]": "田中"}
        )
        self.assertEqual(masked.text, "[A_1_2]と[A_1_3]")

    def test_first_key_in_insertion_order_is_reused(self) -> None:
        masked = mask_reversible_text(
            "山田です",
            [(0, 2, "PERSON")],
            mapping={"[PERSON_2]": "山田", "[PERSON_1]": "山田"},
        )
        self.assertEqual(masked.text, "[PERSON_2]です")
        self.assertEqual(masked.mapping, {"[PERSON_2]": "山田", "[PERSON_1]": "山田"})

    def test_mapping_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            mask_reversible_text("田中", [(0, 2, "PERSON")], {})  # type: ignore[misc]

    def test_labels_with_regex_special_characters(self) -> None:
        for label in ("A.B", "A+"):
            with self.subTest(label=label):
                masked = mask_reversible_text(
                    "田中と田中", [(0, 2, label), (3, 5, label)], mapping={"[AxB_1]": "田中"}
                )
                self.assertEqual(masked.text, f"[{label}_1]と[{label}_1]")
                self.assertEqual(
                    masked.mapping, {"[AxB_1]": "田中", f"[{label}_1]": "田中"}
                )
                self.assertEqual(masked.restore(masked.text), "田中と田中")
        # `[AxB_5]` をラベル `A.B` の番号の最大値に数えない。
        masked = mask_reversible_text(
            "佐藤です", [(0, 2, "A.B")], mapping={"[AxB_5]": "田中"}
        )
        self.assertEqual(masked.text, "[A.B_1]です")

    def test_invalid_labels(self) -> None:
        for label in ("PER[SON", "PERSON]", "[PERSON]", "[", "]", ""):
            with self.subTest(label=label):
                with self.assertRaises(ValueError) as caught:
                    mask_reversible_text("田中です", [(0, 2, label)])
                assert_plain_value_error(self, caught)

    def test_empty_entities(self) -> None:
        self.assertEqual(mask_reversible_text(TEXT, []), Masked(text=TEXT, mapping={}))
        self.assertEqual(mask_reversible_text("", []), Masked(text="", mapping={}))
        mapping = {"[PERSON_1]": "田中"}
        self.assertEqual(
            mask_reversible_text(TEXT, [], mapping=mapping),
            Masked(text=TEXT, mapping=mapping),
        )
        self.assertEqual(
            mask_reversible_text(TEXT, [], mapping=None), Masked(text=TEXT, mapping={})
        )

    def test_out_of_range(self) -> None:
        from tsuitate.spans import mask_text

        for span in (
            (-1, 2, "PERSON"),
            (0, 6, "PERSON"),
            (5, 6, "PERSON"),
            (2, 2, "PERSON"),
            (3, 1, "PERSON"),
        ):
            with self.subTest(span=span):
                with self.assertRaises(ValueError) as caught:
                    mask_reversible_text("田中と佐藤", [span])
                assert_plain_value_error(self, caught)
                with self.assertRaises(ValueError) as expected:
                    mask_text("田中と佐藤", [span])
                self.assertEqual(str(caught.exception), str(expected.exception))
                self.assertIn("範囲外", str(caught.exception))

    def test_overlap(self) -> None:
        from tsuitate.spans import mask_text

        for spans in (
            [(0, 3, "PERSON"), (2, 5, "PERSON")],
            [(2, 5, "PERSON"), (0, 3, "PERSON")],
            [(0, 2, "PERSON"), (0, 2, "ADDRESS")],
            [(0, 5, "PERSON"), (1, 2, "ADDRESS")],
        ):
            with self.subTest(spans=spans):
                with self.assertRaises(ValueError) as caught:
                    mask_reversible_text("田中と佐藤", spans)
                assert_plain_value_error(self, caught)
                with self.assertRaises(ValueError) as expected:
                    mask_text("田中と佐藤", spans)
                self.assertEqual(str(caught.exception), str(expected.exception))
                self.assertIn("重なる", str(caught.exception))

    def test_adjacent_spans(self) -> None:
        masked = mask_reversible_text(
            "田中太郎東京都", [(4, 7, "ADDRESS"), (0, 4, "PERSON")]
        )
        self.assertEqual(masked.text, "[PERSON_1][ADDRESS_1]")

    def test_repr_hides_mapping(self) -> None:
        masked = mask_reversible_text("田中です", [(0, 2, "PERSON")])
        self.assertEqual(repr(masked), "Masked(text='[PERSON_1]です')")
        self.assertNotIn("田中", repr(masked))
        self.assertNotIn("田中", str(masked))


class RoundTripTest(unittest.TestCase):
    def assert_round_trip(self, text, entities, mapping=None) -> Masked:
        masked = mask_reversible_text(text, entities, mapping=mapping)
        self.assertEqual(masked.restore(masked.text), text)
        return masked

    def test_basic(self) -> None:
        self.assert_round_trip(
            "田中太郎の電話は090-1234-5678です",
            [(0, 4, "PERSON"), (8, 21, "PHONE_NUMBER")],
        )

    def test_repeated_placeholder(self) -> None:
        masked = self.assert_round_trip(TEXT, [YAMADA_1, SATO, YAMADA_2])
        self.assertEqual(masked.text.count("[PERSON_1]"), 2)

    def test_adjacent_placeholders(self) -> None:
        masked = self.assert_round_trip(
            "田中太郎東京都田中太郎",
            [(0, 4, "PERSON"), (4, 7, "ADDRESS"), (7, 11, "PERSON")],
        )
        self.assertEqual(masked.text, "[PERSON_1][ADDRESS_1][PERSON_1]")

    def test_two_digit_numbers(self) -> None:
        names = [f"人{index}号" for index in range(12)]
        text = "と".join(names + names[:2])
        entities = []
        position = 0
        for name in names + names[:2]:
            entities.append((position, position + len(name), "PERSON"))
            position += len(name) + 1
        masked = self.assert_round_trip(text, entities)
        self.assertEqual(len(masked.mapping), 12)
        self.assertIn("[PERSON_12]", masked.text)
        self.assertEqual(masked.mapping["[PERSON_1]"], "人0号")
        self.assertEqual(masked.mapping["[PERSON_10]"], "人9号")
        self.assertTrue(masked.text.endswith("と[PERSON_1]と[PERSON_2]"))

    def test_text_with_brackets_and_placeholder_like_strings(self) -> None:
        text = "[PERSON_1]と[PERSON_田中_1]と[田中]と_1]田中[PERSON_"
        entities = [
            (text.index("田中"), text.index("田中") + 2, "PERSON"),
            (text.index("[田中]") + 1, text.index("[田中]") + 3, "PERSON"),
            (len(text) - 10, len(text) - 8, "PERSON"),
        ]
        self.assertEqual([text[s:e] for s, e, _ in entities], ["田中"] * 3)
        masked = self.assert_round_trip(text, entities)
        self.assertEqual(
            masked.text,
            "[PERSON_1]と[PERSON_[PERSON_2]_1]と[[PERSON_2]]と_1][PERSON_2][PERSON_",
        )
        self.assertEqual(masked.mapping, {"[PERSON_2]": "田中"})

    def test_carried_over_mapping(self) -> None:
        first = self.assert_round_trip(TEXT, [YAMADA_1, SATO, YAMADA_2])
        text = "鈴木と佐藤さんと[PERSON_3]"
        second = self.assert_round_trip(
            text, [(0, 2, "PERSON"), (3, 7, "PERSON")], first.mapping
        )
        self.assertEqual(second.text, "[PERSON_4]と[PERSON_2]と[PERSON_3]")
        # 2回目の対応で、1回目の文章も戻せる。
        self.assertEqual(second.restore(first.text), TEXT)

    def test_random_inputs(self) -> None:
        rng = random.Random(20261224)
        labels = ["PERSON", "A", "A_1", "A.B", "A+", "1", "_", "PHONE_NUMBER", "名"]
        pieces = [
            "[", "]", "_", "0", "1", "2", "9", "10", "PERSON", "A", "A_1", "A.B",
            "田", "中", " ", "\\1", "[PERSON_1]", "[A_2]", "[A_1_1]", "[PERSON_", "_1]",
        ]
        returned = 0
        collided = 0
        carried = 0
        mapping: dict[str, str] | None = None
        for _ in range(5000):
            text = "".join(rng.choice(pieces) for _ in range(rng.randrange(0, 14)))
            # 重ならないスパン（隣り合うものを含む）を左から作る。
            entities = []
            position = 0
            while position < len(text) and rng.random() < 0.8:
                start = position + rng.randrange(0, 3)
                end = start + rng.randrange(1, 5)
                if end > len(text):
                    break
                entities.append((start, end, rng.choice(labels)))
                position = end
            rng.shuffle(entities)

            # 前回の結果を引き継ぐか、空から始めるか、手で作った対応を使う。
            choice = rng.random()
            if choice < 0.15:
                mapping = None
            elif choice < 0.3:
                mapping = {
                    f"[{rng.choice(labels)}_{rng.randrange(1, 12)}]": rng.choice(pieces)
                    for _ in range(rng.randrange(0, 5))
                }
            before = None if mapping is None else dict(mapping)
            case = {"text": text, "entities": entities, "mapping": before}
            try:
                masked = mask_reversible_text(text, entities, mapping=mapping)
            except PlaceholderCollisionError:
                # スパンとラベルと `mapping` の形は正しいので、起きるのは衝突だけ。
                collided += 1
                self.assertTrue(any(key in text for key in mapping or {}), case)
                continue
            returned += 1
            carried += bool(before)
            self.assertEqual(masked.restore(masked.text), text, case)
            self.assertEqual(reference_restore(masked.text, masked.mapping), text, case)
            self.assertEqual(mapping, before, case)
            # 引き継いだ対応は、内容も順序もそのまま先頭に残る。
            self.assertEqual(
                list(masked.mapping.items())[: len(before or {})],
                list((before or {}).items()),
                case,
            )
            mapping = masked.mapping
            if len(mapping) > 40:
                mapping = None
        self.assertGreater(returned, 2500)
        self.assertGreater(carried, 1000)
        self.assertGreater(collided, 50)


class RestoreTextTest(unittest.TestCase):
    def test_reordered_placeholders(self) -> None:
        masked = mask_reversible_text(TEXT, [YAMADA_1, SATO, YAMADA_2])
        reply = "[PERSON_2]、次に[PERSON_1]、最後に[PERSON_2]。"
        expected = "佐藤さん、次に山田太郎さん、最後に佐藤さん。"
        self.assertEqual(masked.restore(reply), expected)
        self.assertEqual(restore_text(reply, masked.mapping), expected)

    def test_unknown_placeholder_is_kept(self) -> None:
        mapping = {"[PERSON_1]": "田中"}
        self.assertEqual(
            restore_text("[PERSON_1]と[PERSON_9]と[ADDRESS_1]と[PERSON_10]", mapping),
            "田中と[PERSON_9]と[ADDRESS_1]と[PERSON_10]",
        )

    def test_longest_key_wins(self) -> None:
        for mapping in (
            {"PERSON_1": "田中", "PERSON_10": "佐藤"},
            {"PERSON_10": "佐藤", "PERSON_1": "田中"},
        ):
            with self.subTest(mapping=mapping):
                self.assertEqual(
                    restore_text("PERSON_10とPERSON_1とPERSON_11", mapping),
                    "佐藤と田中と田中1",
                )

    def test_leftmost_key_wins(self) -> None:
        for mapping in ({"ab": "X", "bc": "Y"}, {"bc": "Y", "ab": "X"}):
            with self.subTest(mapping=mapping):
                self.assertEqual(restore_text("abc", mapping), "Xc")
        self.assertEqual(restore_text("abc", {"bc": "Y", "abcd": "Z"}), "aY")

    def test_values_are_not_replaced_again(self) -> None:
        mapping = {"[PERSON_1]": "[PERSON_2]", "[PERSON_2]": "[PERSON_1]です"}
        self.assertEqual(
            restore_text("[PERSON_1]と[PERSON_2]", mapping), "[PERSON_2]と[PERSON_1]です"
        )
        # 値とそのあとの文字をつないでも、キーとして置き換えない。
        self.assertEqual(
            restore_text("[A_1]A_2]", {"[A_1]": "[", "[A_2]": "x"}), "[A_2]"
        )

    def test_values_with_backslashes(self) -> None:
        for value in ("\\1", "\\g<0>", "C:\\Users", "\\", "\\n"):
            with self.subTest(value=value):
                self.assertEqual(
                    restore_text("a[PATH_1]b", {"[PATH_1]": value}), f"a{value}b"
                )
                text = f"場所は{value}です"
                masked = mask_reversible_text(text, [(3, 3 + len(value), "PATH")])
                self.assertEqual(masked.restore(masked.text), text)

    def test_keys_with_regex_special_characters(self) -> None:
        self.assertEqual(
            restore_text("a.c と abc と (x|y)", {"a.c": "1", "(x|y)": "2"}),
            "1 と abc と 2",
        )

    def test_empty_mapping(self) -> None:
        self.assertEqual(restore_text("[PERSON_1]です", {}), "[PERSON_1]です")
        self.assertEqual(Masked(text="x", mapping={}).restore("[PERSON_1]"), "[PERSON_1]")

    def test_empty_text(self) -> None:
        self.assertEqual(restore_text("", {"[PERSON_1]": "田中"}), "")

    def test_empty_key(self) -> None:
        for mapping in ({"": "x"}, {"[PERSON_1]": "田中", "": "x"}):
            with self.subTest(mapping=mapping):
                with self.assertRaises(ValueError) as caught:
                    restore_text("[PERSON_1]です", mapping)
                assert_plain_value_error(self, caught)

    def test_any_other_key_is_accepted(self) -> None:
        self.assertEqual(
            restore_text("<NAME>と[PERSON_01]", {"<NAME>": "田中", "[PERSON_01]": "佐藤"}),
            "田中と佐藤",
        )


class ImportTest(unittest.TestCase):
    def test_names_are_exported(self) -> None:
        self.assertIs(tsuitate.Masked, Masked)
        self.assertIs(tsuitate.PlaceholderCollisionError, PlaceholderCollisionError)
        self.assertIs(tsuitate.mask_reversible_text, mask_reversible_text)
        self.assertIs(tsuitate.restore_text, restore_text)


if __name__ == "__main__":
    unittest.main()
