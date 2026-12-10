# How it works

traciora-pii sits between your agent runtime and the model provider. The model
works with reference tokens; your tools and your user see real values.

## The flow

```
user text ──► detect ──► tokenize ──► model sees tokens
                │            │
                └──► vault (encrypted originals, per session)
                             │
model calls a tool ──► broker restores real values in the arguments ──► tool runs
                                                                         │
model sees tokens ◄── broker tokenizes the result ◄──────────────────────┘
                             │
streamed answer ──► StreamingRefRehydrator ──► user sees real values
```

1. **Detect.** The regex pass finds structured values (phones, emails, cards,
   IBANs, national IDs and more). An optional second pass finds contextual
   values such as names and street addresses. See [Detectors](detectors.md).
2. **Tokenize.** `PIIVirtualizer.anonymize_text` replaces each finding with a
   reference token. The second pass runs on the already-tokenized text, so it
   never sees a value the regex pass caught. Before either pass, every value
   the session's vault already holds is replaced by its token wherever it
   appears, so a value a detector misses in one text (a plate written without
   the word "plate", a name the second pass catches only once) still reaches
   the model as its token. Two second-pass findings that overlap (a person and
   an address over the same words) become one token over both, of the longer
   finding's category, so one token is never written into another. Each
   finding's own value is kept in the vault too, so the name or the address
   written alone in a later text is still masked.
3. **Vault.** `PIIVaultStore` keeps each original value, encrypted with Fernet,
   in SQLite under the session it belongs to.
4. **Restore tool arguments.** A tool wrapped with `make_pii_brokered_tool`
   receives real values: tokens in its arguments (plain strings, dicts, nested
   structures and JSON strings) are resolved just before it runs.
5. **Tokenize tool results.** The broker passes the tool's return value through
   `anonymize_text` / `anonymize_structured` before the model sees it.
6. **Guard the boundary.** `assert_model_safe` scans a model-bound payload and
   raises `PIILeakError` if it contains a raw value this session has already
   tokenized.
7. **Restore the answer.** `rehydrate_text` restores a whole answer;
   `StreamingRefRehydrator` restores tokens in a stream, holding back any
   chunk tail that could be the start of a token. Both also restore the forms
   a model retypes a token in (see [Token format](#token-format)).

## Sessions

Every call takes a `session_scope_key`, usually one per conversation.

- `vault.open_session(key)` opens or resumes a session.
- Within a session, the same value always gets the same token, so the model
  can refer to "the same customer" across turns. Before hashing, whitespace,
  dashes and parentheses are removed and the value is lowercased, so
  `+49 30 1234 5678` and `+49-30-1234-5678` share one token.
- A full name of two or more words gets one token in any form: another
  grammatical case, word order, letter case, ё written as е, a stress mark,
  initials with or without a space, or a patronymic on one side only. See
  [How a name's identity is decided](#how-a-names-identity-is-decided).
- A Russian phone number gets one token in any format: `8 912 345-67-89` and
  `+7 (912) 345-67-89` share one, and `9123456789` joins them when a detector
  marks it (the regex layer does not). The token shows the first format seen;
  every other format is kept as a form of it, for the known-value pass and the
  leak guard.
- The same value gets a different token in a different session.
- A value the session already holds is found without a detector when it is
  written with the same characters, in any case for values with a digit or an
  `@` and for full names of two or more words, and in the stored case for a
  one-word name, with any whitespace, dashes or parentheses between them. It is
  not replaced inside a longer word or number. Values shorter than four
  characters, or than six digits for a bare number, are left to the detectors.
  A known full name in another case form is found too, when written all in
  lowercase or all in capitals: see
  [The known-value pass and names](#the-known-value-pass-and-names).
- `vault.close_session(key)` stops resolution. Rows stay for audit but no
  longer resolve.
- `vault.cleanup_expired(ttl_hours=24)` expires sessions idle longer than the TTL.

The vault stores, per token: category, encrypted value, a short audit preview
(first three and last two characters), first/last seen times and the source.
Every other form a token was given (a name's case forms and letter cases, a
phone's other formats) is kept, encrypted, in a second table.

Use `":memory:"` for a throwaway vault or a file path for a persistent one.
Keep the Fernet key stable to read a persistent vault across restarts.

## How a name's identity is decided

`same_name(a, b)` and `name_forms(text)` are exported; the virtualizer uses
them for every `[PERSON_NAME]` finding, whatever detector found it.

- **Word forms.** Each word becomes a set: the word itself, case-folded with ё
  read as е, plus every nominative it can be the case form of (pymorphy3's
  singular noun and adjective readings, inflected to the nominative keeping
  their gender). «Мельника» gives «мельник»; «Ивановой» gives «иванова». A
  plural reading is never turned into a singular. A word pymorphy3 has no
  singular reading for (a rare surname it reads as a plural, a Latin word)
  stands for itself and counts as a nominative.
- **Matching.** Two names are one person when every word of one pairs with a
  distinct word of the other whose sets meet, in any order. A patronymic on one
  side only is set aside while both names keep two words.
- **A nominative stands for itself.** A name whose every word can be a
  nominative is compared by its own words only. So «Александра Иванова» and
  «Александр Иванов» are two people, and «Александром Ивановым» joins him,
  never her.
- **A lone word stays alone.** A surname, first name or initials alone never
  joins a full name; the same lone word in another case or letter case is one
  token. Nor does a known lone word cut a full name met later: next to a
  capitalised word it waits until the detector has read the text, so
  «Кондратьев Елисей Фомич» gets one token of its own after «Кондратьев» was
  typed alone, and the lone word is still replaced if the detector finds
  nothing there. The tool the mention is handed to resolves it against the whole list:
  `same_name(typed, listed, partial=True)` is that directory mode, where the
  typed name may have fewer words (Russian only; other scripts answer False).
- **Order of lookup.** First the exact key (the folded words, sorted); then the
  session's known names. A name joins a token only when it matches every
  plain-nominative form the token holds (its record), or every form when it
  holds none: forms only grow, and one shared form must never chain two
  people. One candidate: its token. Several: the only one holding a record, if
  exactly one does; otherwise a new token. None: a new token.
- **One text or one tool result is decided together.** A known token that two
  different people in the same text both fit is contested and neither joins
  it: a typed «Ивану Сидорову» stays its own token when a list then shows two
  namesakes, in either order. In a structured tool result the names the
  detector finds in all its fields, records included, are decided together,
  and their order changes nothing. Each field is still read in turn: a name
  found in an earlier field reaches a later field's detector as a stand-in
  token, so a detector that joins adjacent names reads what it read when each
  field was decided before the next. A token holding no record is also left
  alone when another token's record fits it. Records are decided before other
  forms.
- **The token shows the record's form.** When a name typed in another case
  joins a token and later the plain nominative is seen (usually in a tool
  result), the token shows the nominative from then on. Only forms that were
  typed or read are stored; nothing is generated. Every form is still caught
  by the known-value pass.
- **One finding, one person.** A name finding is cut at any gap between words
  that is not plain spaces, a hyphen inside a word or the dot of an initial: a
  table cell, `;`, `/`, a dash, a sentence end, a line break. A comma stays only
  in «Surname, Given names». A Latin name is cut at `|`, `;`, tab and line
  breaks and keeps its comma («Smith, John»).
- **Without pymorphy3** names match by letter case, ё and word order only, and
  a warning is logged once.

### The known-value pass and names

The detector misses names written all in lowercase or all in capitals. A
person the session already holds is caught there without it:

1. **Any letter case, the stored words.** A stored name of two or more words
   matches in any letter case, in its stored word order, its words joined by
   plain spaces only (a hyphen only where the stored name has one): a name
   never spans a tab, a line or a table cell. A one-word name keeps its exact
   case, so a lowercase common word that is also a first name never becomes a
   person. This rule is for every script.
2. **Other case forms, Russian only.** A window of exactly as many adjacent
   Cyrillic words as a known record (one fewer when the record has a
   patronymic and the window has none), joined by plain spaces, is a
   candidate when:
   - not every word is capitalised (that text is the detector's);
   - it is not glued to an address or a longer token: no `. - + @ /` with a
     word character beyond it on either side, as the known-value matcher's
     own boundaries;
   - it does not overlap a token, a site name, or a regex finding (an email,
     a URL, a phone number);
   - at least one of its words has no ordinary, non-name reading in
     pymorphy3. A possessive-adjective or a town reading of a word that also
     reads as a surname is not an ordinary reading: «ильину», «иванову» and
     «михайлова» count as surnames, while «лев толстой», «белая роза» and
     «льву толстому» stay text.

   Then: a window that fits exactly one record under the rules above is that
   person, and the matched text is kept as a form of the token. A window that
   fits two or more records, or whose words fit a record the plain-nominative
   rule refuses («александра иванова» with only Александр Иванов known,
   «петра фёдорова», «анне шевченко»), is a person all the same and gets a
   token of its own, never the record's. Every form the same set of records
   contests shares that one token («ивану сидорову», «ивана сидорова»,
   «иваном сидоровым» with two namesakes known), which restores in the first
   form typed. It never counts as a record, even when its text reads as a
   nominative («роман волкова»), so the real person's later forms still find
   him; and a record never joins it, by its forms or by its exact words, so
   «Александра Иванова» arriving after «найди александра иванова» gets a
   token of its own. A window that fits no record is left alone. Only words whose first three letters match a case form of a known
   record word are parsed. Without pymorphy3 this rule is off.

Rule 2 runs before rule 1, longest window first, so a stored two-word form
(«полозову ивану», a token of its own because two namesakes fit it) never
takes the front of a longer name («полозову ивану ренатовичу») and leaves the
rest as text. A form already stored keeps its token in any letter case.

A speculative pass over a structured tool result (the detector's batch path)
writes nothing: it only replaces windows of one known person. Rule 2 itself
decides a lowercase window field by field, as each field is read, before the
result's detected names and records are decided: a lowercase mention and a
new namesake's record in the same tool result are not decided together.

False alarms these rules make:

- a lowercase street, shop or brand named after someone on the list («улица
  веры лебедевой» when Вера Лебедева is staff) is masked as that person;
- a lowercase phrase of ordinary words equal to a record's own words («белая
  роза» when Роза Белая is staff, «орлов лев» when Орлов Лев is) is masked by
  rule 1;
- a first-name form next to a surname form of a known person in ordinary
  prose is masked as that person and restores in the record's form («слава
  морозову и всем» with Слава Морозов known, «ехали в павлов павла не было»
  with Павел Павлов known);
- such a pair that a known person's words fit but the plain-nominative rule
  refuses gets a token of its own: «роман ильина», «роман волкова», «марка
  зайцева», «лева зайцева».

The evaluation measures them against a full staff list: ordinary prose, and
lines that put a staff member's first-name and surname forms side by side.

### A learned one-word name that names a thing

A one-word name the session learned («Роза») is replaced wherever it appears
later, with one exception: the word stays text where its own context says it
names a thing, not a person.

- **Under a thing's field or header.** A structured value under a field name,
  or a markdown table cell under a header, that names a thing and no person,
  read as `key_words()` reads it: product, item, goods, model, make, brand,
  variety, service, title, sku, товар, наименование, название, модель, марка,
  сорт, услуга, позиция, номенклатура, in any case form. A person word in the
  same key wins: name, first, last, client, customer, contact, имя, фамилия,
  отчество, фио, клиент, контакт and the like. The thing word must be the
  key's head: the first word of a Russian key («Наименование товара»), the last
  of any other (`item_title`); `service_note` names no thing. So `{"product": "Роза"}` and a
  «Роза» cell under «Наименование товара» stay text; `{"product_name":
  "Роза"}` and a cell under «Клиент» are masked.
- **Alone between quote marks.** «Роза», "Роза", „Rosa“, “Rosa”: the one word
  and nothing else.
- **Right after a word that names a thing.** The same words in prose, with only
  spaces between: «сорт Роза», «модели Камри», "model Solaris". "make" and
  "title" are left out here: they are verbs too.

Only when that word is the one learned name word in the whole input: the
string given to one call, or every string of one structure, nested lists,
records and rows included. Another one-word name the session learned as a
person, a word of a full name it holds, a person's token, or a person the name
pass finds under another name, anywhere in the input, and every mask stays as
before. Repeats of the same word count once. So this pass sends something other
than a token only for an input holding a single learned name word, and a full
name is never sent whole, whatever the layout.

Within such an input the context must still say "thing": never beside an
initial («Р. «Петрова»»), nor right after a person word («клиентка
«Петрова»»). A full name learned whole is matched before its words, so a first
name learned alone never takes its front. A word learned as a street before it
was learned as a person stays the street's.

What stays masked as before: a learned word anywhere else, in a price list or a
catalogue line with no such context («Букет Роза M — 2500 ₽», «Роза, Лилия,
Пион», «Hyundai Solaris»).

What is lost against masking it everywhere: a lone first name or surname in one
of these contexts, beside a word the session did not learn («Петрова Роза»
under «товар» with only «Роза» learned). One-word names are not personal data
on their own.

### Known limits

- A man's genitive that reads as a woman's nominative («смены Александра
  Иванова»; also Евгения, Валентина, Пётр/Петра, Роман/Романа, Артём/Артёма,
  Даниил/Даниила) is never his token. It carries the woman's token when
  Александра Иванова is known; it gets a token of its own when only he is
  known and the detector marks it; written in lowercase with the detector
  off, it gets a token of its own too. A directory lookup still finds him.
  When the detector marked it, it cannot be told from a woman of that name and
  is kept as one: his later dative, which is also her accusative («роману
  волкову»), then gets one token of its own in any letter case; his other
  forms («романом волковым») stay his. In lowercase with the detector off it
  splits nothing.
- A mention typed before the person's record was known, in a form that
  another known person's rules refuse («найди александра иванова» with only
  Александр Иванов known), keeps a token of its own and is not joined to the
  record that arrives later: it may have meant him. The record that arrives
  («Александра Иванова») gets a token of its own, and her later forms find it.
- A form stored for one person before a second person it fits became known
  keeps the first person's token: «иванову александру» typed while only he is
  known stays his after Александра Иванова appears.
- A man's dative equals a woman's accusative («Иванову Александру»): an
  ambiguous dative goes to the only record that fits, which may be the woman,
  and gets a token of its own when both are known.
- A typed name followed by namesake A in one tool result and namesake B in a
  later one stays A's: each result is decided on its own.
- A dative first name that reads as a nominative, with an undeclinable surname
  («Анне Шевченко», «Анне Ким», «Анне Дурново»), gets its own token.
- A woman whose surname is a masculine noun («Мельник Александра») can merge
  with a man of that surname in the genitive.
- With the detector off, a name whose every word also reads as an ordinary
  word in that form stays text («беловой розе» for Белова Роза: «беловой» is
  also an adjective). A genitive that pymorphy3 also reads as a woman's
  nominative («зайцева марка» for Зайцев Марк) gets a token of its own.
- Two names side by side with only a space between, found by a detector as one
  span, stay one token.
- Any number tokenized before this version keeps the token it had; a number
  typed in two formats before it keeps its two tokens.
- Short names (Саша), Latin for Cyrillic and typos are not attempted.

## Token format

```
<category>_ref:<two letters>_<8 hex digits>
```

Examples: `email_ref:em_18a53099`, `phone_ref:ph_43538438`,
`iban_ref:ib_1831c318`. The category is one of the vault categories listed in
[Configuration](configuration.md#category-exclusions). The exported
`REF_TOKEN_PATTERN` matches every token the library can emit.

Models sometimes retype a token. The restore (in an answer, a stream and a
tool's arguments) also turns these forms back into the real value, whenever the
id is one this session issued:

- the id alone: `pe_1a2b3c4d`;
- the id without its two letters: `person_name_ref:1a2b3c4d`;
- a right id under a wrong or invented category: `phone_ref:pe_1a2b3c4d`,
  `pl_ref:pl_1a2b3c4d`, `client_ref:pe_1a2b3c4d`;
- the eight digits alone: `1a2b3c4d`;
- the tail of a cut token: `ress_ref:st_1a2b3c4d`, `ref:st_1a2b3c4d`, or
  `:pe_1a2b3c4d` after another token. Glued to the token before it, the tail is
  restored after a space, so the two values read apart.

A category is read in any letter case (`Person_Name_Ref:pe_1a2b3c4d`) and only
where a word starts or right after an id's eight digits: letters glued in front
stay as written (`pe_d1026fberef:st_…` keeps `pe_d1026fbe`), and a run longer
than a category is ordinary text. The stream decides these the same way as the
whole text.

Ids are random per session, so an id this session never issued is never
touched: eight characters such as a commit hash, a part of a UUID, a colour or
a word stay as written, and so do eight digits glued into a longer identifier
(`550e8400-e29b-…`, `v1.1a2b3c4d`). Two letters written before the digits must
be the id's own. When two issued ids fit one form (the same digits under `pe`
for a name and an ID number), the form is left as written and a warning is
logged, unless the category written names exactly one of them. A token of
another session is left as written and logged as unresolved, as before.

`PIIVirtualizer.token_shapes(session_scope_key, text)` answers whether a text
still holds a token after the restore, and where. Pass the model's words as
written: it returns, as `TokenShape(start, end, text, form)` in order, every
form the restore leaves (a whole token of no id this session holds, any other
`…_ref:` form it cannot resolve, an id alone, a `_ref:` piece with no id, and
eight digits only when this session issued them and no one id could be picked).
A `_ref:` piece glued to a token is reported on its own (`person_name_ref:pe_1a2b`
right before a token, `address_ref:` right after one), in any letter case, and
so is an id glued to other characters (`pe_1a2b3c4dph_…`).

Only what the vault writes is a shape, because a store that refuses a shape
refuses a real value the model cannot write any other way. An id is lowercase
and its two letters are a category's (`ID_LETTERS` in `pii_vault`, built from
the categories); a `…_ref:` head, in any letter case, is the end of a category's
own (`REF_HEADS`: `ress_ref:` is a cut `street_address_ref:`). An id inside an
email, a URL or a file name is text. So an order code `po_12345678`, a SKU
`AB_12345678`, a file `db_20261209.sql`, `https://shop.example/p/ab_1a2b3c4d`,
`pe_1a2b3c4d@example.com` and a field `booking_ref: 4512` are never reported.
An id is a shape only as a whole word: not after a letter, a digit, `_`, `\` or
`/` (except a token's own eight digits glued before it), and not before a letter,
a digit or `_` (except the start of another token or of a cut head). So
`in_202612091234`, `st_1a2b3c4d_v2`, `backup_st_1a2b3c4d` and
`C:\exports\da_1a2b3c4d\report.csv` are text. Eight decimal digits no session
issued are a date or a counter, not an id: `st_20261209`, `('in_20261209')` and
`| st_00012345 |` are text. The cost: about 2.3% of ids are all decimal, so such a
token of another session, or one whose digits the model changed, is not reported.
Eight digits this session issued are a shape whatever is written around them,
in any letter case (`Pe_…` at a sentence start); the restore reads such an id
only as written, lowercase, so a changed case is reported, not restored.
A real value the restore puts in is never read either. Called on text already
restored, it cannot tell a real value from a token: a restored `pe_1a2b3c4d`
standing alone is reported as an `id`. The restore keeps its wider reading: it
acts only on ids this session issued, so an ordinary code meets it only if its
eight digits match one by chance.
It decrypts nothing and does not extend the session. A store that must never
hold a token can refuse the write when the list is not empty.

Before detection, input text is NFKC-normalized and zero-width characters are
removed, so a value split by invisible characters is still found.

## What is protected

- Text passed through `anonymize_text`, `anonymize_structured` or
  `anonymize_content`, including tool results returned through the broker.
- Categories covered by the regex policies and the selected second pass.
- Model-bound payloads checked with `assert_model_safe`, for values the session
  vault already holds.

## What is not protected

- **Image pixels and binary content.** The library is text-only. Pass a
  `skip_block` predicate to `assert_model_safe` to skip binary blocks; the
  package never inspects image contents.
- **Types outside the taxonomy.** Values outside the regex policies and the
  second-pass label space (for example medical record numbers or biometric
  templates) are not detected.
- **Other languages.** Regex policies and fine-tuned models cover English,
  German and Russian. Other languages get degraded coverage.
- **Detector misses.** The leak guard only knows values already in the vault.
  A value that was never detected can still reach the model provider.
- **Excluded categories.** A category you exclude stays visible to the model
  and to any downstream detector.
- **Exempt values.** `PIIVirtualizer(exempt_values=...)` names text that is
  never masked, such as a business's own site names. Each one is kept where it
  stands as a whole word, in any letter case. A person whose name is spelled
  the same as one of them goes to the model as written. An inflected form or a
  longer name that contains it is masked as usual. A Russian phone number is
  exempt by its digits in any format: with `+7 (912) 345-67-89` exempt,
  `8 912 345-67-89` and `89123456789` stay too; a number that differs in any
  digit, or runs on into more digits, is masked. A finding that holds an exempt
  value and more (an exempt street inside «я живу на Лесной, 12, кв. 5») is
  masked whole; a finding that covers only the exempt part leaves the rest
  (the flat) to the other passes.
- **Hosted second passes.** An LLM or other hosted detector receives the text
  that remains after the regex pass, including the names and addresses it is
  asked to find.
- **Tool exceptions.** The broker tokenizes return values only. If a tool can
  raise with personal data in the message, anonymize the error text yourself
  before it goes back to the model.

## Intended use

The library is for defensive use: reducing the personal data an agent runtime
sends to LLM inference providers. Do not use it to build surveillance or
user-identification systems, or to strip identifiers from records that must
stay attributable for audit, consent or accountability. Apply legal review for
your jurisdiction before processing real personal data.
