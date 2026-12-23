# 衝立（ついたて）

日本語の文章から個人情報を検出してマスキングする Python パッケージ。外部の LLM へ送るプロンプトやチャットの文章を、送る前にマスキングする用途のために作った。CPU で動く。

```python
from tsuitate import Detector

detector = Detector.from_pretrained("i2bskn/tsuitate-v0.1")
text = "山田太郎さん（090-1234-5678）に、東京都渋谷区神宮前1-2-3 青葉ビル401 宛ての請求書を送ってください。"

print(detector.mask(text))
# [PERSON]（[PHONE_NUMBER]）に、[ADDRESS] 宛ての請求書を送ってください。
```

## インストール

```bash
pip install tsuitate
```

Python 3.10 以上で動く。依存は `torch` と `transformers`（4.48.0 以上）。モデルの重み（約281MB）は、最初に `from_pretrained` を呼んだときに Hugging Face からダウンロードされる。

## 使い方

### 検出する

```python
for entity in detector.detect(text):
    print(entity.start, entity.end, entity.label, entity.text)
# 0 6 PERSON 山田太郎さん
# 7 20 PHONE_NUMBER 090-1234-5678
# 23 45 ADDRESS 東京都渋谷区神宮前1-2-3 青葉ビル401
```

`detect` は `Entity` の列を返す。`start`・`end` は文章の中の位置（文字単位。`end` の位置の文字は含まない）、`label` はカテゴリ、`text` はその部分の文字列。

### マスキングする

```python
detector.mask(text)
# [PERSON]（[PHONE_NUMBER]）に、[ADDRESS] 宛ての請求書を送ってください。

detector.mask(text, "■■■")
# ■■■（■■■）に、■■■ 宛ての請求書を送ってください。
```

2つ目の引数の `{label}` はカテゴリ名に置き換わる。既定は `"[{label}]"`。

自分で選んだスパンだけを置き換えるときは `mask_text` を使う。

```python
from tsuitate import mask_text

entities = [e for e in detector.detect(text) if e.label != "ADDRESS"]
mask_text(text, [(e.start, e.end, e.label) for e in entities])
# [PERSON]（[PHONE_NUMBER]）に、東京都渋谷区神宮前1-2-3 青葉ビル401 宛ての請求書を送ってください。
```

### 設定

```python
detector = Detector.from_pretrained(
    "i2bskn/tsuitate-v0.1", device="cpu", max_length=512, stride=256, revision=None
)
```

| 引数 | 既定 | 内容 |
|---|---|---|
| `device` | `"cpu"` | 推論に使うデバイス。`"mps"`・`"cuda"` も渡せる |
| `max_length` | `512` | 1回の推論に入れるトークン数の上限 |
| `stride` | `256` | 長い文章を分けるときのずらし幅 |
| `revision` | `None` | Hugging Face のリポジトリのブランチ・タグ・コミットのハッシュ。渡さなければ `main` を読む |

`max_length` を超える文章は、`stride` ずつずらした窓に分けて推論する。文章の長さに上限はない。

モデルは版ごとに別のリポジトリで公開する（`i2bskn/tsuitate-v0.1` など）。同じ名前のリポジトリの重みを、あとから入れ替えることはしない。

## 検出するカテゴリ

| カテゴリ | 対象 |
|---|---|
| `PERSON` | 個人の氏名（姓のみ・名のみ・かな・ローマ字を含む） |
| `ADDRESS` | 町名・番地・建物名・部屋番号のいずれかを含む住所 |
| `POSTAL_CODE` | 郵便番号 |
| `DATE_OF_BIRTH` | 生年月日 |
| `PHONE_NUMBER` | 電話番号・FAX番号（国番号・内線を含む） |
| `EMAIL_ADDRESS` | メールアドレス |
| `CREDIT_CARD_NUMBER` | クレジットカード・デビットカードの番号 |
| `BANK_ACCOUNT_NUMBER` | 銀行口座の口座番号 |
| `MY_NUMBER` | 個人番号（マイナンバー） |
| `PASSPORT_NUMBER` | 旅券番号 |
| `DRIVERS_LICENSE_NUMBER` | 運転免許証番号 |
| `HEALTH_INSURANCE_NUMBER` | 健康保険の被保険者の記号・番号 |
| `PENSION_NUMBER` | 基礎年金番号 |
| `RESIDENCE_CARD_NUMBER` | 在留カード番号・特別永住者証明書番号 |
| `MEMBER_ID` | 社員番号・会員番号・学籍番号・顧客ID・診察券番号 |

このほかに `ORGANIZATION`・`SECRET`・`ACCOUNT_HANDLE`・`IP_ADDRESS` も出力する。下の評価結果は上の15カテゴリのものである。

## 評価結果

学習中に中身を見ていない評価セット（150件・合成データ）での値。比べた相手はすべて同じ端末（Apple M6）の CPU で動かした。

| 指標 | 衝立 | pii-ja-ner-onnx | Sumi | Privacy Filter |
|---|---|---|---|---|
| 貼り付けた文書での漏洩率 | **1.3%**（11/850） | 10.4%（84/805） | 22.6%（180/798） | 38.8%（330/850） |
| 短い指示での漏洩率 | **0%**（0/25） | 4.0%（1/25） | 32.0%（8/25） | 64.0%（16/25） |
| 個人情報に似た文章での誤検出率 | **10.0%**（2/20） | 85.0%（17/20） | 45.0%（9/20） | 45.0%（9/20） |
| 過剰マスク率 | **3.0%** | 21.6% | 8.8% | 11.2% |
| 推論時間（1件あたり） | **13ms** | 26ms | 19ms | 194ms |

- **漏洩率**: 正解の個人情報のうち、1文字でも隠し残したものの割合
- **誤検出率**: 個人情報を含まない文章のうち、1か所でも検出した文章の割合
- **過剰マスク率**: 検出した文字のうち、個人情報ではなかった文字の割合

比べた相手は [ssl-jp/pii-ja-ner-onnx](https://huggingface.co/ssl-jp/pii-ja-ner-onnx)・[NagaYu/sumi-ja-pii](https://huggingface.co/NagaYu/sumi-ja-pii)（ONNX INT8）・[openai/privacy-filter](https://huggingface.co/openai/privacy-filter)。相手が対応していないカテゴリは、そのモデルの漏洩率の分母から外した。

Sumi の作者が公開している評価データでは、個人情報を含まない文章2,000件での誤検出率が衝立は9.5%、Sumi は0.8%で、Sumi のほうが少ない。ほかの評価セットでの値と学習データの構成は、[モデルカード](https://huggingface.co/i2bskn/tsuitate-v0.1)にある。

## 限界

- 評価セットは合成データである。実際のプロンプトでの値は測っていない
- 会員番号・社員番号は組織ごとに形が違う。学習データにない形は漏れやすい
- 氏名の直後の「さん」を氏名に含めて隠すことがある
- 検出漏れは0ではない。漏れが許されない用途では、ルールによる検出や人の確認と組み合わせること

## 開発

```bash
python -m unittest discover -s tests
```

`torch` が入っていない Python では、推論を含むテストを飛ばす。

## ライセンス

Apache License 2.0（[LICENSE](LICENSE)）。モデルの重みは [sbintuitions/modernbert-ja-70m](https://huggingface.co/sbintuitions/modernbert-ja-70m)（MIT）をもとに、[nvidia/Nemotron-PII-Japan](https://huggingface.co/datasets/nvidia/Nemotron-PII-Japan) と [globis-university/aozorabunko-clean](https://huggingface.co/datasets/globis-university/aozorabunko-clean)（どちらも CC BY 4.0）を使って学習した。出典表示は [NOTICE](NOTICE) にある。
