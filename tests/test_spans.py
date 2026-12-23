"""`tsuitate.spans` の検査（窓分け・BIO のデコード・スパンの後処理・マスキング）。

標準ライブラリだけで実行できる。
"""

from __future__ import annotations

import unittest

from tsuitate.spans import (
    choose_window,
    decode_bio,
    extend_over_digits,
    join_across_spaces,
    make_windows,
    mask_text,
    resolve_overlaps,
    trim_span,
)

TEXT = "田中太郎の電話は090-1234-5678です"
NAME = (0, 4, "PERSON")
PHONE = (8, 21, "PHONE_NUMBER")


class MaskTextTest(unittest.TestCase):
    def test_default_template(self) -> None:
        self.assertEqual(
            mask_text(TEXT, [NAME, PHONE]), "[PERSON]の電話は[PHONE_NUMBER]です"
        )

    def test_template_without_label(self) -> None:
        self.assertEqual(mask_text(TEXT, [NAME, PHONE], "■■■"), "■■■の電話は■■■です")

    def test_template_with_braces(self) -> None:
        self.assertEqual(
            mask_text(TEXT, [NAME], "{{{label}}}"),
            "{{PERSON}}の電話は090-1234-5678です",
        )
        self.assertEqual(
            mask_text(TEXT, [NAME], "{0}<{label}>{x}"),
            "{0}<PERSON>{x}の電話は090-1234-5678です",
        )

    def test_empty_entities(self) -> None:
        self.assertEqual(mask_text(TEXT, []), TEXT)
        self.assertEqual(mask_text("", []), "")

    def test_unsorted_entities(self) -> None:
        self.assertEqual(
            mask_text(TEXT, [PHONE, NAME]), "[PERSON]の電話は[PHONE_NUMBER]です"
        )

    def test_adjacent_spans(self) -> None:
        self.assertEqual(
            mask_text("田中太郎東京都", [(4, 7, "ADDRESS"), (0, 4, "PERSON")]),
            "[PERSON][ADDRESS]",
        )

    def test_spans_at_both_ends(self) -> None:
        self.assertEqual(
            mask_text("田中と佐藤", [(0, 2, "PERSON"), (3, 5, "PERSON")]),
            "[PERSON]と[PERSON]",
        )
        self.assertEqual(mask_text("田中", [(0, 2, "PERSON")]), "[PERSON]")

    def test_out_of_range(self) -> None:
        for span in ((-1, 2, "PERSON"), (0, 6, "PERSON"), (5, 6, "PERSON")):
            with self.subTest(span=span):
                with self.assertRaises(ValueError) as caught:
                    mask_text("田中と佐藤", [span])
                self.assertIn(f"start={span[0]}", str(caught.exception))
                self.assertIn(f"end={span[1]}", str(caught.exception))

    def test_empty_or_reversed_span(self) -> None:
        for span in ((2, 2, "PERSON"), (3, 1, "PERSON")):
            with self.subTest(span=span):
                with self.assertRaises(ValueError):
                    mask_text("田中と佐藤", [span])

    def test_overlap(self) -> None:
        for spans in (
            [(0, 3, "PERSON"), (2, 5, "PERSON")],
            [(2, 5, "PERSON"), (0, 3, "PERSON")],
            [(0, 2, "PERSON"), (0, 2, "ADDRESS")],
            [(0, 5, "PERSON"), (1, 2, "ADDRESS")],
        ):
            with self.subTest(spans=spans):
                with self.assertRaises(ValueError) as caught:
                    mask_text("田中と佐藤", spans)
                self.assertIn("start=", str(caught.exception))
                self.assertIn("end=", str(caught.exception))


class ResolveOverlapsTest(unittest.TestCase):
    def test_no_overlap_is_unchanged(self) -> None:
        spans = [(0, 2, "PERSON"), (3, 5, "ADDRESS"), (8, 9, "PERSON")]
        self.assertEqual(resolve_overlaps(spans), spans)

    def test_same_span_same_label(self) -> None:
        self.assertEqual(
            resolve_overlaps([(0, 2, "PERSON"), (0, 2, "PERSON")]), [(0, 2, "PERSON")]
        )

    def test_same_span_different_label_keeps_first(self) -> None:
        self.assertEqual(
            resolve_overlaps([(0, 2, "PERSON"), (0, 2, "ADDRESS")]), [(0, 2, "PERSON")]
        )
        self.assertEqual(
            resolve_overlaps([(0, 2, "ADDRESS"), (0, 2, "PERSON")]), [(0, 2, "ADDRESS")]
        )

    def test_partial_overlap_takes_longer_label(self) -> None:
        self.assertEqual(
            resolve_overlaps([(0, 3, "PERSON"), (2, 8, "ADDRESS")]), [(0, 8, "ADDRESS")]
        )
        self.assertEqual(
            resolve_overlaps([(0, 6, "PERSON"), (5, 8, "ADDRESS")]), [(0, 8, "PERSON")]
        )

    def test_contained_span(self) -> None:
        self.assertEqual(
            resolve_overlaps([(0, 8, "PERSON"), (2, 4, "ADDRESS")]), [(0, 8, "PERSON")]
        )

    def test_same_length_keeps_first(self) -> None:
        self.assertEqual(
            resolve_overlaps([(0, 4, "PERSON"), (2, 6, "ADDRESS")]), [(0, 6, "PERSON")]
        )

    def test_chain_compares_original_lengths(self) -> None:
        self.assertEqual(
            resolve_overlaps([(0, 4, "X"), (3, 5, "Y"), (4, 9, "Z")]), [(0, 9, "Z")]
        )
        # まとめたあとの区間（0〜7 の7文字）ではなく、元のスパンの文字数で比べる。
        self.assertEqual(
            resolve_overlaps([(0, 4, "X"), (3, 7, "Y"), (6, 11, "Z")]), [(0, 11, "Z")]
        )
        self.assertEqual(
            resolve_overlaps([(0, 4, "X"), (3, 5, "Y"), (4, 6, "Z"), (9, 10, "W")]),
            [(0, 6, "X"), (9, 10, "W")],
        )

    def test_adjacent_spans_are_not_merged(self) -> None:
        spans = [(0, 2, "PERSON"), (2, 4, "PERSON"), (4, 6, "ADDRESS")]
        self.assertEqual(resolve_overlaps(spans), spans)

    def test_unsorted_input(self) -> None:
        self.assertEqual(
            resolve_overlaps([(5, 7, "ADDRESS"), (2, 8, "PERSON"), (0, 1, "PERSON")]),
            [(0, 1, "PERSON"), (2, 8, "PERSON")],
        )

    def test_empty(self) -> None:
        self.assertEqual(resolve_overlaps([]), [])


class WindowsTest(unittest.TestCase):
    def test_up_to_size_is_one_window(self) -> None:
        self.assertEqual(make_windows(0), [])
        self.assertEqual(make_windows(1), [(0, 1)])
        self.assertEqual(make_windows(510), [(0, 510)])

    def test_511_tokens(self) -> None:
        # 開始 0 の窓は 510 で終わり、511 に届かない。開始 255 の窓が 511 に届いて終わる。
        self.assertEqual(make_windows(511), [(0, 510), (255, 511)])

    def test_1000_tokens(self) -> None:
        # 開始 0・255・510。510 + 510 = 1020 > 1000 なので3つ目の窓で末尾に届く。
        self.assertEqual(make_windows(1000), [(0, 510), (255, 765), (510, 1000)])

    def test_window_ending_exactly_at_the_end(self) -> None:
        # 255 + 510 = 765 がちょうど末尾。届いた窓で終わり、3つ目は作らない。
        self.assertEqual(make_windows(765), [(0, 510), (255, 765)])

    def test_custom_size_and_stride(self) -> None:
        self.assertEqual(make_windows(10, size=4, stride=2), [(0, 4), (2, 6), (4, 8), (6, 10)])
        self.assertEqual(make_windows(5, size=4, stride=4), [(0, 4), (4, 5)])

    def test_invalid_settings_raise(self) -> None:
        for size, stride in [(0, 1), (-1, 1), (4, 0), (4, -1), (4, 5)]:
            with self.subTest(size=size, stride=stride):
                with self.assertRaises(ValueError):
                    make_windows(10, size=size, stride=stride)

    def test_choose_window(self) -> None:
        windows = [(0, 510), (255, 765), (510, 1000)]
        # 端までの距離は min(index - s, e - 1 - index)。
        # index=0: 窓0だけが含む。
        self.assertEqual(choose_window(0, windows), 0)
        # index=255: 窓0は min(255, 254)=254、窓1は min(0, 509)=0。
        self.assertEqual(choose_window(255, windows), 0)
        # index=382: 窓0は min(382, 127)=127、窓1は min(127, 382)=127。同点なので番号が小さい窓0。
        self.assertEqual(choose_window(382, windows), 0)
        # index=383: 窓0は min(383, 126)=126、窓1は min(128, 381)=128。
        self.assertEqual(choose_window(383, windows), 1)
        # index=509: 窓0は min(509, 0)=0、窓1は min(254, 255)=254。
        self.assertEqual(choose_window(509, windows), 1)
        # index=637: 窓1は min(382, 127)=127、窓2は min(127, 362)=127。同点なので窓1。
        self.assertEqual(choose_window(637, windows), 1)
        # index=638: 窓1は min(383, 126)=126、窓2は min(128, 361)=128。
        self.assertEqual(choose_window(638, windows), 2)
        self.assertEqual(choose_window(999, windows), 2)

    def test_choose_window_single(self) -> None:
        self.assertEqual(choose_window(3, [(0, 10)]), 0)

    def test_choose_window_outside_raises(self) -> None:
        for index in (-1, 1000):
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    choose_window(index, [(0, 510), (255, 765), (510, 1000)])
        with self.assertRaises(ValueError):
            choose_window(0, [])


class DecodeBioTest(unittest.TestCase):
    SPANS = [(0, 2), (2, 3), (3, 5)]

    def test_b_i_i(self) -> None:
        self.assertEqual(
            decode_bio(["B-P", "I-P", "I-P"], self.SPANS), [(0, 5, "P")]
        )

    def test_starts_with_i(self) -> None:
        # `I-X` の前に同じ X のエンティティがなければ、新しいエンティティを始める。
        self.assertEqual(decode_bio(["I-P", "I-P", "O"], self.SPANS), [(0, 3, "P")])

    def test_b_x_then_i_y(self) -> None:
        # カテゴリが違う `I-Y` は X を伸ばさず、新しいエンティティを始める。
        self.assertEqual(
            decode_bio(["B-X", "I-Y", "I-Y"], self.SPANS), [(0, 2, "X"), (2, 5, "Y")]
        )

    def test_o_closes(self) -> None:
        self.assertEqual(
            decode_bio(["B-X", "O", "I-X"], self.SPANS), [(0, 2, "X"), (3, 5, "X")]
        )

    def test_b_always_starts_new_entity(self) -> None:
        self.assertEqual(
            decode_bio(["B-X", "B-X", "I-X"], self.SPANS), [(0, 2, "X"), (2, 5, "X")]
        )

    def test_all_o_and_empty(self) -> None:
        self.assertEqual(decode_bio(["O", "O", "O"], self.SPANS), [])
        self.assertEqual(decode_bio([], []), [])

    def test_zero_width_token_is_skipped(self) -> None:
        # 幅0のトークンは、ラベルが `O` でも進行中のエンティティを切らない。
        # ラベルが `B-Y` でも新しいエンティティを始めない。
        spans = [(0, 2), (2, 2), (2, 4)]
        self.assertEqual(decode_bio(["B-X", "O", "I-X"], spans), [(0, 4, "X")])
        self.assertEqual(decode_bio(["B-X", "B-Y", "I-X"], spans), [(0, 4, "X")])

    def test_gap_between_tokens_is_kept_inside_entity(self) -> None:
        # 最初のトークンの開始から最後のトークンの終了まで（間の空白を含む）。
        self.assertEqual(decode_bio(["B-X", "I-X"], [(0, 2), (3, 5)]), [(0, 5, "X")])

    def test_invalid_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            decode_bio(["B-X"], [])
        with self.assertRaises(ValueError):
            decode_bio(["E-X"], [(0, 1)])
        with self.assertRaises(ValueError):
            decode_bio(["X"], [(0, 1)])


class TrimSpanTest(unittest.TestCase):
    def test_strips_whitespace_on_both_sides(self) -> None:
        self.assertEqual(trim_span(" 山田\n", 0, 4), (1, 3))
        self.assertEqual(trim_span("\u3000山田", 0, 3), (1, 3))

    def test_unchanged(self) -> None:
        self.assertEqual(trim_span("山田 太郎", 0, 5), (0, 5))

    def test_whitespace_only_is_none(self) -> None:
        self.assertIsNone(trim_span("a \n b", 1, 4))


class JoinAcrossSpacesTest(unittest.TestCase):
    # 「緑町1-2-3 青葉コーポ101」: 0〜7 が番地まで、7 が空白、8〜16 が建物名。
    TEXT = "緑町1-2-3 青葉コーポ101"

    def test_same_category_across_one_space_is_joined(self) -> None:
        self.assertEqual(
            join_across_spaces(self.TEXT, [(0, 7, "ADDRESS"), (8, 16, "ADDRESS")]),
            [(0, 16, "ADDRESS")],
        )

    def test_fullwidth_and_repeated_spaces_are_joined(self) -> None:
        text = "山田\u3000 太郎"
        self.assertEqual(
            join_across_spaces(text, [(0, 2, "PERSON"), (4, 6, "PERSON")]),
            [(0, 6, "PERSON")],
        )

    def test_three_spans_are_joined_in_a_chain(self) -> None:
        text = "a b c"
        self.assertEqual(
            join_across_spaces(text, [(0, 1, "X"), (2, 3, "X"), (4, 5, "X")]),
            [(0, 5, "X")],
        )

    def test_different_category_is_not_joined(self) -> None:
        entities = [(0, 7, "ADDRESS"), (8, 16, "PERSON")]
        self.assertEqual(join_across_spaces(self.TEXT, entities), entities)

    def test_tab_and_newline_are_not_joined(self) -> None:
        # タブと改行は表や一覧の区切りなので、別の値として残す。
        for sep in ("\t", "\n", " \n"):
            text = f"山田{sep}太郎"
            entities = [(0, 2, "PERSON"), (2 + len(sep), 4 + len(sep), "PERSON")]
            self.assertEqual(join_across_spaces(text, entities), entities)

    def test_other_characters_between_are_not_joined(self) -> None:
        text = "山田 と 太郎"
        entities = [(0, 2, "PERSON"), (5, 7, "PERSON")]
        self.assertEqual(join_across_spaces(text, entities), entities)

    def test_adjacent_spans_are_not_joined(self) -> None:
        # あいだが0文字のスパンは `B-` で分けられたものなので、そのままにする。
        entities = [(0, 2, "PERSON"), (2, 4, "PERSON")]
        self.assertEqual(join_across_spaces("山田太郎", entities), entities)

    def test_empty(self) -> None:
        self.assertEqual(join_across_spaces("", []), [])


class ExtendOverDigitsTest(unittest.TestCase):
    # 「普通 1183843 名義」: 3〜10 が口座番号。
    TEXT = "普通 1183843 名義"

    def test_span_inside_digit_run_is_extended_to_both_ends(self) -> None:
        self.assertEqual(
            extend_over_digits(self.TEXT, [(6, 7, "BANK_ACCOUNT_NUMBER")]),
            [(3, 10, "BANK_ACCOUNT_NUMBER")],
        )

    def test_whole_run_is_unchanged(self) -> None:
        entities = [(3, 10, "BANK_ACCOUNT_NUMBER")]
        self.assertEqual(extend_over_digits(self.TEXT, entities), entities)

    def test_same_category_pieces_in_one_run_are_joined(self) -> None:
        self.assertEqual(
            extend_over_digits(self.TEXT, [(3, 6, "X"), (7, 10, "X")]),
            [(3, 10, "X")],
        )

    def test_different_categories_in_one_run_do_not_overlap(self) -> None:
        self.assertEqual(
            extend_over_digits(self.TEXT, [(4, 5, "X"), (7, 8, "Y")]),
            [(3, 7, "X"), (7, 10, "Y")],
        )

    def test_originally_adjacent_spans_are_not_joined(self) -> None:
        entities = [(3, 6, "X"), (6, 10, "X")]
        self.assertEqual(extend_over_digits(self.TEXT, entities), entities)

    def test_stops_at_non_digit(self) -> None:
        # ハイフンは越えない。
        text = "03-1234-5678"
        self.assertEqual(extend_over_digits(text, [(4, 6, "PHONE_NUMBER")]), [(3, 7, "PHONE_NUMBER")])

    def test_fullwidth_digits_are_extended(self) -> None:
        text = "普通 ０３６１６１０）"
        self.assertEqual(extend_over_digits(text, [(5, 6, "X")]), [(3, 10, "X")])

    def test_non_digit_edge_is_not_extended(self) -> None:
        # 端が数字でなければ、隣が数字でも広げない。
        text = "山田3号"
        entities = [(0, 2, "PERSON")]
        self.assertEqual(extend_over_digits(text, entities), entities)

    def test_span_ending_with_digit_takes_following_digits(self) -> None:
        text = "緑町1-2-3 青葉コーポ101"
        self.assertEqual(extend_over_digits(text, [(0, 14, "ADDRESS")]), [(0, 16, "ADDRESS")])

    def test_empty(self) -> None:
        self.assertEqual(extend_over_digits("", []), [])


if __name__ == "__main__":
    unittest.main()
