# Tsuitate (衝立)

A Python package that detects and masks personally identifiable information (PII) in Japanese text. It is built for masking prompts and chat messages before they are sent to an external LLM, and it runs on CPU.

```python
from tsuitate import Detector

detector = Detector.from_pretrained("i2bskn/tsuitate-v0.1")
text = "山田太郎さん（090-1234-5678）に、東京都渋谷区神宮前1-2-3 青葉ビル401 宛ての請求書を送ってください。"

print(detector.mask(text))
# [PERSON]（[PHONE_NUMBER]）に、[ADDRESS] 宛ての請求書を送ってください。
```

On a held-out set of 150 synthetic prompts, Tsuitate leaves 1.3% of the PII in pasted documents unmasked. Three existing models measured on the same machine leave 10.4% to 38.8%. See [Evaluation](#evaluation).

## Installation

```bash
pip install tsuitate
```

Requires Python 3.10 or later. The dependencies are `torch` and `transformers` (4.48.0 or later). The model weights (about 281 MB) are downloaded from Hugging Face the first time `from_pretrained` is called.

## Usage

### Detect

```python
for entity in detector.detect(text):
    print(entity.start, entity.end, entity.label, entity.text)
# 0 6 PERSON 山田太郎さん
# 7 20 PHONE_NUMBER 090-1234-5678
# 23 45 ADDRESS 東京都渋谷区神宮前1-2-3 青葉ビル401
```

`detect` returns a list of `Entity`. `start` and `end` are positions in the text (in characters; the character at `end` is not included), `label` is the category, and `text` is the matched string.

### Mask

```python
detector.mask(text)
# [PERSON]（[PHONE_NUMBER]）に、[ADDRESS] 宛ての請求書を送ってください。

detector.mask(text, "■■■")
# ■■■（■■■）に、■■■ 宛ての請求書を送ってください。
```

`{label}` in the second argument is replaced with the category name. The default is `"[{label}]"`.

To replace only the spans you choose, use `mask_text`.

```python
from tsuitate import mask_text

entities = [e for e in detector.detect(text) if e.label != "ADDRESS"]
mask_text(text, [(e.start, e.end, e.label) for e in entities])
# [PERSON]（[PHONE_NUMBER]）に、東京都渋谷区神宮前1-2-3 青葉ビル401 宛ての請求書を送ってください。
```

### Mask and restore

`mask_reversible` replaces each piece of PII with a numbered placeholder and returns the mapping from placeholders to the original strings. Send the masked text to the LLM, then restore the placeholders in its reply.

```python
text = "山田太郎さん（090-1234-5678）と佐藤花子さんに、請求書を送ってください。山田太郎さんには電話もお願いします。"

masked = detector.mask_reversible(text)
masked.text
# [PERSON_1]（[PHONE_NUMBER_1]）と[PERSON_2]さんに、請求書を送ってください。[PERSON_1]には電話もお願いします。
masked.mapping
# {'[PERSON_1]': '山田太郎さん', '[PHONE_NUMBER_1]': '090-1234-5678', '[PERSON_2]': '佐藤花子'}

reply = "[PERSON_2]に請求書を送りました。[PERSON_1]には[PHONE_NUMBER_1]へ電話します。"  # from the LLM
masked.restore(reply)
# 佐藤花子に請求書を送りました。山田太郎さんには090-1234-5678へ電話します。
```

Numbers are assigned per category in order of appearance. The same string in the same category always gets the same placeholder. `masked.restore(masked.text)` always returns the original text.

In a conversation, pass the previous mapping so that placeholders stay consistent across messages.

```python
masked2 = detector.mask_reversible(
    "鈴木一郎さんにも同じ請求書を送ってください。山田太郎さんへの電話は不要になりました。",
    mapping=masked.mapping,
)
masked2.text
# [PERSON_3]にも同じ請求書を送ってください。[PERSON_1]への電話は不要になりました。
```

Notes:

- The mapping contains the original PII. Keep it on your side; do not send it to the LLM or write it to logs. `repr(masked)` does not include it
- Strings are matched exactly. Different spellings of the same person (such as "山田" and "山田太郎") get different placeholders
- If the input already contains a placeholder from the mapping you pass (for example, the user typed `[PERSON_1]`), `PlaceholderCollisionError` (a subclass of `ValueError`) is raised
- A placeholder that the LLM rewrites (for example, by dropping the brackets) is not restored

To use your own spans, call `mask_reversible_text(text, entities, mapping=None)` and `restore_text(text, mapping)`.

### Options

```python
detector = Detector.from_pretrained(
    "i2bskn/tsuitate-v0.1", device="cpu", max_length=512, stride=256, revision=None
)
```

| Argument | Default | Description |
|---|---|---|
| `device` | `"cpu"` | Device used for inference. `"mps"` and `"cuda"` are also accepted |
| `max_length` | `512` | Maximum number of tokens in one forward pass |
| `stride` | `256` | Shift between windows when a long text is split |
| `revision` | `None` | Branch, tag, or commit hash of the Hugging Face repository. `main` is used when omitted |

Text longer than `max_length` is split into windows shifted by `stride`. There is no limit on the length of the text.

Each model version is published in its own repository (such as `i2bskn/tsuitate-v0.1`). The weights in a repository are not replaced after release.

## Categories

| Category | What it covers |
|---|---|
| `PERSON` | Names of individuals (including family name only, given name only, kana, and romaji) |
| `ADDRESS` | Addresses that include a town name, a block number, a building name, or a room number |
| `POSTAL_CODE` | Postal codes |
| `DATE_OF_BIRTH` | Dates of birth |
| `PHONE_NUMBER` | Phone and fax numbers (including country codes and extensions) |
| `EMAIL_ADDRESS` | Email addresses |
| `CREDIT_CARD_NUMBER` | Credit card and debit card numbers |
| `BANK_ACCOUNT_NUMBER` | Bank account numbers |
| `MY_NUMBER` | Individual Numbers (My Number) |
| `PASSPORT_NUMBER` | Passport numbers |
| `DRIVERS_LICENSE_NUMBER` | Driver's license numbers |
| `HEALTH_INSURANCE_NUMBER` | Health insurance symbols and numbers of insured persons |
| `PENSION_NUMBER` | Basic Pension Numbers |
| `RESIDENCE_CARD_NUMBER` | Residence card numbers and special permanent resident certificate numbers |
| `MEMBER_ID` | Employee numbers, membership numbers, student numbers, customer IDs, and patient ID card numbers |

The model also outputs `ORGANIZATION`, `SECRET`, `ACCOUNT_HANDLE`, and `IP_ADDRESS`. The evaluation results below cover the 15 categories in the table.

## Evaluation

Results on an evaluation set (150 synthetic examples) whose contents were not inspected during training. All models were run on the CPU of the same machine (Apple M6).

| Metric | Tsuitate | pii-ja-ner-onnx | Sumi | Privacy Filter |
|---|---|---|---|---|
| Leak rate on pasted documents | **1.3%** (11/850) | 10.4% (84/805) | 22.6% (180/798) | 38.8% (330/850) |
| Leak rate on short instructions | **0%** (0/25) | 4.0% (1/25) | 32.0% (8/25) | 64.0% (16/25) |
| False positive rate on PII-like texts | **10.0%** (2/20) | 85.0% (17/20) | 45.0% (9/20) | 45.0% (9/20) |
| Over-masking rate | **3.0%** | 21.6% | 8.8% | 11.2% |
| Inference time per example | **13 ms** | 26 ms | 19 ms | 194 ms |

- **Leak rate:** the share of gold PII spans that have at least one character left unmasked
- **False positive rate:** the share of texts without PII in which at least one span is detected
- **Over-masking rate:** the share of detected characters that are not PII

The compared models are [ssl-jp/pii-ja-ner-onnx](https://huggingface.co/ssl-jp/pii-ja-ner-onnx), [NagaYu/sumi-ja-pii](https://huggingface.co/NagaYu/sumi-ja-pii) (ONNX INT8), and [openai/privacy-filter](https://huggingface.co/openai/privacy-filter). Categories that a model does not support are excluded from the denominator of that model's leak rate.

On the evaluation data published by the author of Sumi, the false positive rate on 2,000 texts without PII is 9.5% for Tsuitate and 0.8% for Sumi, so Sumi produces fewer false positives. Results on the other evaluation sets and the composition of the training data are in the [model card](https://huggingface.co/i2bskn/tsuitate-v0.1).

## Limitations

- The evaluation sets are synthetic. Performance on real prompts has not been measured
- Membership numbers and employee numbers have a different format in each organization. Formats that are not in the training data are more likely to leak
- The honorific "さん" right after a name is sometimes masked as part of the name
- Leaks are not zero. Where a leak is not acceptable, combine the model with rule-based detection or human review

## Development

```bash
python -m unittest discover -s tests
```

Tests that run inference are skipped when `torch` is not installed.

## License

Apache License 2.0 ([LICENSE](LICENSE)). The model weights are based on [sbintuitions/modernbert-ja-70m](https://huggingface.co/sbintuitions/modernbert-ja-70m) (MIT) and were trained on [nvidia/Nemotron-PII-Japan](https://huggingface.co/datasets/nvidia/Nemotron-PII-Japan) and [globis-university/aozorabunko-clean](https://huggingface.co/datasets/globis-university/aozorabunko-clean) (both CC BY 4.0). Attribution notices are in [NOTICE](NOTICE).

## Author

[i2bskn](https://i2bskn.com)
