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
   the model as its token.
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
   chunk tail that could be the start of a token.

## Sessions

Every call takes a `session_scope_key`, usually one per conversation.

- `vault.open_session(key)` opens or resumes a session.
- Within a session, the same value always gets the same token, so the model
  can refer to "the same customer" across turns. Before hashing, whitespace,
  dashes and parentheses are removed and the value is lowercased, so
  `+49 30 1234 5678` and `+49-30-1234-5678` share one token.
- A person's name gets one token in any form: another grammatical case, word
  order, letter case, ё written as е, or a patronymic on one side only. See
  [How a name's identity is decided](#how-a-names-identity-is-decided).
- A Russian phone number gets one token in any format: `8 912 345-67-89`,
  `+7 (912) 345-67-89` and `9123456789` share one. The token shows the first
  format seen.
- The same value gets a different token in a different session.
- A value the session already holds is found without a detector when it is
  written with the same characters, in any case for values with a digit or an
  `@` and in the stored case for names, with any whitespace, dashes or
  parentheses between them. It is not replaced inside a longer word or
  number. Values shorter than four characters, or than six digits for a bare
  number, are left to the detectors.
- `vault.close_session(key)` stops resolution. Rows stay for audit but no
  longer resolve.
- `vault.cleanup_expired(ttl_hours=24)` expires sessions idle longer than the TTL.

The vault stores, per token: category, encrypted value, a short audit preview
(first three and last two characters), first/last seen times and the source.
Every other form a name's token was given is kept, encrypted, in a second table.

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
  token. The tool the mention is handed to resolves it against the whole list:
  `same_name(typed, listed, partial=True)` is that directory mode, where the
  typed name may have fewer words (Russian only; other scripts answer False).
- **Order of lookup.** First the exact key (the folded words, sorted); then the
  session's known names. One candidate: its token. None or several: a new
  token. A token that holds a nominative form is compared on that form only.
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

Known limits: a genitive that reads as a woman's nominative («смены Александра
Иванова») gets its own token; a woman whose surname is a masculine noun
(«Мельник Александра») can merge with a man of that surname in the genitive;
a first name known alone and then met inside the full name splits the person
in two; two names side by side with only a space between, found as one span,
stay one token; a number typed in two formats before this version keeps its
two tokens; short names (Саша), Latin for Cyrillic and typos are not attempted.
Use `":memory:"` for a throwaway vault or a file path for a persistent one.
Keep the Fernet key stable to read a persistent vault across restarts.

## Token format

```
<category>_ref:<two letters>_<8 hex digits>
```

Examples: `email_ref:em_18a53099`, `phone_ref:ph_43538438`,
`iban_ref:ib_1831c318`. The category is one of the vault categories listed in
[Configuration](configuration.md#category-exclusions). The exported
`REF_TOKEN_PATTERN` matches every token the library can emit.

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
  longer name that contains it is masked as usual.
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
