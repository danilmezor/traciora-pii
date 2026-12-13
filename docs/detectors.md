# Detectors

Detection runs in two passes. The regex pass always runs. One optional second
pass, set by `detector.second_pass`, then runs over the regex-tokenized text,
so it never sees a value the regex pass already replaced. Before both, values
the session's vault already holds are replaced by their tokens, so a value
either pass found once stays a token in every later text of the session.

## Regex pass

Built-in policies for English, German and Russian live in
`src/traciora_pii/policies/regex/`. The default `regex_policies: [en, de, ru]`
unions all three, so a German tax ID or a Russian SNILS is caught whatever
language the surrounding text is in.

| Policy | Categories |
|---|---|
| `en` | phone, email, card, iban, ip, url, date, plate, vin, personal_id, secret |
| `de` | the `en` set plus steuer_id |
| `ru` | the `en` set plus inn, snils, ogrn, kpp, bank_acct, sts, osago |

Each policy also declares `person_name` and `street_address`, but only a second
pass emits them. Checksum-bearing identifiers are validated where the policy
defines a validator, and some patterns (passport numbers, for example) need a
nearby keyword. Point `regex_policy` at your own YAML file to use a custom policy.

### Context around a match

Many numbers share a phone's, a card's or a passport's shape: a part number, a
price, a decimal, an order id, a hash. Only the words around them tell them
apart, so a pattern in a policy YAML may declare its context:

| Key | Meaning |
|---|---|
| `keyword_anchors` | Words looked for within `lookaround_chars` (default 40) on either side of the match. |
| `keyword_required` | `true` (default): the match is kept only with a keyword. `false`: the shape is enough; the keywords only override a negative anchor. |
| `keyword_match` | `substring` (default) finds a keyword anywhere; `word` only where a word starts (`тел` in «тел.», never in «производитель»; `price` in `oldPrice`). A word ending in `$` must end there too (`заказ$` is never «заказчик»). |
| `negative_anchors` | Words that drop the match when one starts within `negative_chars` (default 32) before it and nothing but punctuation or a label word (номер, number, nr, id, ид) stands between: «артикул 9123405678», `"order_id": "…"`. A name, another number or a keyword in between ends its reach: «Заказ 12, Петров 912-345-6789» is a phone. |
| `validator` | A check the match must pass: `luhn`, `snils`, `iban` (mod 97), `vin` (check digit, or a non-hex letter and a four-digit serial), `phone` (not a decimal), `phone_ten_digits`. |
| a group named `value` | The part of the match that is masked; the rest is context (`серия 4508 номер 123456`). |

The built-in policies use them so that the look-alikes stay readable and the
values they resemble are still masked:

- A Russian mobile number (9xx) without +7 or 8 is a phone in the groupings
  people write, unbroken or not, unless a part number, order, price or tax id
  word stands just before it. So is eleven digits from 79 with no plus. Any
  other ten digits need a phone word. A ten-digit run alone in a table cell is
  masked when it has a mobile's shape and left otherwise.
- A decimal is never a phone. Three, three and four digits in any
  separators (495 123 4567, 495 123-4567) and three and seven (495-1234567)
  are a phone, after a country code or a trunk prefix too; never glued to an
  id by a dash (BIO-5937246188) or after «id». A German
  landline is a phone on its own when grouped as one (030 12345678,
  030 1234 5678); in a grouping a part number shares (029 650 0026) it needs a
  phone word. A German mobile needs none.
- Two priced offers can identify a second item number that otherwise looks
  exactly like a phone. For example, in `LUMEO 029 650 0026 — 4 990 ₽; NOVEX
  340 202 1180 — 5 490 ₽`, the leading zero in the first item, matching
  capital labels, grouped digits and two marked prices identify the pair.
  The label alone could be a person's name, so `NOVEX 340 202 1180` still
  masks the number. A phone label or phone field keeps it masked too.
- A Russian plate is letters, digits and letters written together, in Cyrillic
  or in Latin capitals, never inside a word; spaced in Cyrillic capitals with
  its region (А 123 ВС 77). Spaced in lowercase, or in lowercase Latin, it
  needs a plate word: «с 100 на 200» has its shape.
- A card is grouped as printed, or is 16 to 19 digits standing alone in one
  run or two groups, or has a card word; Luhn always. A date is a date of
  birth beside a birth word (рожд, др, д/р, geb, dob, bday). An IBAN must pass mod 97, unbroken or in groups of four.
  A VIN has a VIN word, a right check digit, or a letter no hex digit has and
  a four-digit serial. A Russian passport number needs «паспорт» or «выдан»,
  or is written «серия … номер …».

A phone is found when it is written as one number, in any of the groupings
above, with a dash inside it, or with its head left beside its own token. A
phone whose digits are split by other words or by a turn of dialogue, or said
in number words, is a known limit: a pattern that masked short digit groups
would also take prices, quantities and times. So is a date straight after a
name with no birth word: the regex pass does not know names.

A value in a structured tool result (`anonymize_structured`) is read with the
name of the field it sits under, as if it were written `<key>: <value>`; a value
in a list takes the nearest name above it. The name is split into words
(`oldPrice` reads "old Price", `birth_date` "birth date", `callerId` "caller
Id"), so `{"phone": "4951234567"}` is a phone, `{"article": "9123405678"}` and
`{"oldPrice": "812 345 6789"}` stay text, `{"birthDate": "1985-03-12"}` is a
date of birth and `{"orderDate": "12.03.25"}` is not. Only the value is
replaced; the name never is.

A word for another kind of number inside the name names the whole field: the
name's other words do not end its reach, only words in the value do. So
`article_code`, `oem_code`, `order_ref`, `price_rub` and `ид` keep a bare
`9123405678` as text, while `{"oem_code": "Петров 9123405678"}` is a phone. A
name with both a phone word and such a word (`order_phone`, `phone_order`,
«телефон для заказа») is a phone's: a leaked phone is the worse failure.

A markdown pipe table in text (a query result rendered as a table) is read the
same way: each body cell alone, with its header cell as the name. A table is a
header row, a separator row of as many cells (`|---|:--:|`) and the rows below
it up to a line with no pipe; a row with more or fewer cells than the header,
and any line outside a table, is read as prose. Findings of the whole text that
touch a cell give way to the cell's own, so prose above the table or another
column does not decide a cell. A cell's own words still count: under `article`,
«тел. 4951234567» is a phone and a bare `9123405678` is not. One exception: a
pattern that needs a word (a passport, a birth date, a plate, a VIN, a city
number) still finds it in another cell of the value's own row, so a table that
lists fields one per row (`| паспорт | 4508 123456 |`) is masked; a header word
that rules the pattern out (`артикул`) still wins. A word that rules it out
reaches the same way, as in prose, only from the cell straight before the
value's: `| артикул | 9123405678 |` stays text, but not when the value's cell or
header holds a phone word or another word stands before the value
(`| артикул | тел. 9123405678 |` is a phone). A birth word in prose above
a table does not reach a column headed only «Дата»: that date stays text, a
known limit. The header row is read as ordinary text. The second pass sees the
text as before.

The regex pass is precise but finds no names or addresses: on the 309-query
trilingual benchmark it reaches micro precision 1.000 and recall 0.872, and its
misses are mostly names. Use a second pass when names or addresses matter.

## Second-pass backends

| `second_pass` | Extra | Finds | Runs |
|---|---|---|---|
| `opf` | `opf` (`mlx` on Apple silicon) | names, addresses, emails, phones, secrets, personal IDs; more structured types in the `de` and `ru` label maps | locally |
| `encoder` | `encoder` | names and street addresses | locally |
| `llm` | `llm` | names and street addresses | any OpenAI-compatible endpoint |
| `presidio` | `presidio` + spaCy model | names (`PERSON`) by default | locally |

### OPF token classifier

OPF is the OpenAI Privacy Filter token classifier. The registry in
`detector.opf.models` ships:

| Key | Checkpoint | Policy |
|---|---|---|
| `base` | `openai/privacy-filter` | `en_comprehensive` |
| `en` | `pii-anon/opf-en-v2` | `en_comprehensive` |
| `de` | `pii-anon/opf-de-v2` | `de_comprehensive` |
| `ru` | `pii-anon/opf-ru-v2` | `ru_comprehensive` |

The `en`, `de` and `ru` checkpoints are fine-tuned on synthetic data from the
benchmark generator; train your own with the [fine-tuning tools](benchmarks.md#fine-tuning).
Each policy under `policies/opf/` maps OPF labels onto vault categories and
drops labels the regex pass handles better (dates, URLs). Checkpoints download
from Hugging Face into `~/.cache/traciora_pii/models/opf`: ahead of time with
`prepare_second_pass` (required by the shared runtime), or on first use when
built with `build_second_pass_detector`. Devices: `cpu`, `cuda`, `mps`,
`mlx`. On macOS, set `OPF_MOE_TRITON=0` before running OPF on CPU or MPS.

### Encoder

Token-classification encoders pinned to one Hugging Face revision each:

| Key | Checkpoint | Family |
|---|---|---|
| `ru` | `redmadrobot-rnd/rubert-base-pii-ner` | ruBERT |
| `en`, `de` | `Horizon-Labs/pii-redactor-small` | Horizon ModernBERT |

Only name and street-address labels are kept. `threshold` (default `0.5`) sets
the minimum mean token probability per fragment. Devices: `cpu`, `cuda`.

On CPU, ruBERT groups similar-length windows from one request to reduce padding.
It looks ahead at most four batches, keeps each window separate and restores
the original order before stitching overlaps. The batch size is unchanged.

### LLM

Sends the regex-tokenized text to an OpenAI-compatible chat endpoint and asks
for names and street addresses. There is no default model: set
`detector.llm.model` or `PII_LLM_MODEL`. Point `base_url` at OpenRouter or at a
local server (LM Studio, Ollama, vLLM). A cheap prefilter (`prefilter: true`)
skips the call when no name or address is plausible. Reasoning is suppressed by
an assistant prefill, so reasoning and non-reasoning models behave alike. A
hosted endpoint receives the text it inspects; run it locally when that matters.

### Presidio

Microsoft Presidio with a spaCy NER model, one language per detector. By default
only `PERSON` is mapped (to `[PERSON_NAME]`); extend `label_map` to map more.
Install the matching spaCy model, for example
`python -m spacy download de_core_news_lg`.

## Choosing a backend

| Need | Use |
|---|---|
| Structured identifiers only, no models | `none` |
| Best recall on names and addresses, local | `opf` with the language's fine-tune |
| Small CPU footprint, local, names and addresses | `encoder` |
| No local model, or an existing LLM endpoint | `llm` |
| A familiar third-party baseline | `presidio` |

Only `none`, `opf` and `encoder` are supported by the shared runtime
(`prepare_second_pass` / `get_shared_second_pass`). Build `llm` and `presidio`
detectors with `build_second_pass_detector(config)`. Any configured second pass
either runs or raises; there is no silent regex-only fallback.

## Measured quality and latency

On the 309-query trilingual benchmark (312 gold spans), Apple M1 Pro:

| Configuration | micro P | micro R | s/query |
|---|---:|---:|---:|
| regex only | 1.000 | 0.872 | 0.000 |
| regex + base OPF, CPU | 0.958 | 0.962 | 2.773 |
| regex + routed OPF fine-tunes, CPU | 0.966 | 0.997 | 1.373 |
| regex + routed OPF fine-tunes, MLX bf16 | 0.966 | 0.997 | 0.097 |
| regex + routed OPF fine-tunes, MLX 8-bit | 0.969 | 0.997 | 0.088 |
| regex + routed encoders, CPU | 0.987 | 0.974 | 0.095 |

`anonymize_text` end to end on Russian text (regex, vault and second pass):

| Text | Chars | OPF MLX bf16 | Encoder CPU | Encoder CUDA |
|---|---:|---:|---:|---:|
| short message | 126 | 15 ms | 53 ms | 14 ms |
| medium | 1,629 | 62 ms | 101 ms | 15 ms |
| document | 39,466 | 1.3 s | 2.0 s | 84 ms |
| database result | 66,974 | 3.8 s | 8.1 s | 351 ms |
| peak memory | | 4.3 GB | 486 MB | 449 MB GPU |

On a Russian names-and-addresses benchmark (1,810 rows), the ruBERT encoder
reached precision 0.970 / recall 0.996 on names and 0.933 / 0.955 on addresses.
Known limitation: both OPF and encoder models can tag room numbers as addresses.

For the comparison against Presidio and small LLM detectors across corpora, see
[Reproducing the paper](reproduce.md). Run the measurements yourself with the
[evaluation harness](benchmarks.md).
