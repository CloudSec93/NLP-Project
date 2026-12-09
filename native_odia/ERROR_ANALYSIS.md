# Error analysis: 30 mistakes, read by hand (Group 7)

**Which model.** The Step 2 model: IndicBERTv2 trained on the machine-translated benchmark
(`proportional` variant), frozen, run on the native Odia test file (1,034 YouTube comments).
Primary label mapping: `hateful` = HATE, `offensive` and `neither` = not hate.

**Why this model and not the Step 3 one.** The Step 3 binary model says "not hate" for every
comment, so its only mistakes are the 10 hateful comments, all missed for the same reason
(too few hateful training examples). The Step 2 model makes many different kinds of
mistakes, and reading them shows *why* translated training data fails on real Odia.

**What the Step 2 model got wrong overall.** It flagged 122 comments as HATE. Only 4 of them
were hateful. It raised 105 false alarms on harmless comments and missed 6 of the 10 hateful
ones.

**How the 30 were picked.** All 6 missed hateful comments, plus 24 of the 105 false alarms,
starting from the ones the model was most sure about and covering every kind of mistake
seen. The full list, with the original comment, is in `error_analysis_30.csv`.

**Translations** are our own and should be checked by an Odia speaker before the final report.

## The patterns

| # | Pattern | Count | Kind of mistake |
|---|---|---:|---|
| 1 | Religious words (Jagannath, bhajan, Hinduism) | 5 | false alarm |
| 2 | Names a region, language or community (Odia, Assam, Bengal, north Indian) | 6 | false alarm |
| 3 | Friendly Odia typed in English letters | 5 | false alarm |
| 4 | Friendly comment in Odia script | 3 | false alarm |
| 5 | Jokes and boasting | 3 | false alarm |
| 6 | Real hate written in local swear words | 3 | missed |
| 7 | Real hate that is implied, or written in English | 2 | missed |
| 8 | The label itself looks debatable | 3 | either |
| | **Total** | **30** | |

**Patterns 1 and 2 account for 11 of 30 (37%).** The model learned "mentions religion or
a group of people = hate". That is a known weakness of the English teacher model that made
the training labels: it scores *positive* sentences about identity groups as hateful 13% of the
time (see the data card, section 6). The shortcut passed straight into our model.

**Patterns 3 to 5 account for 11 of 30.** These are harmless, friendly comments. The data
card predicted this before we saw the native set: in the training data, questions were
mostly labelled "not hate" and statements mostly "hate". YouTube comments are almost all
statements, so the model leans towards HATE on them.

**Patterns 6 and 7 are the 5 real misses.** Real Odia hate uses local swear words and
insults about someone's mother, or makes threats without any "hate words". None of that
appears in machine-translated English prompts. One miss (row 46) is a plain English religious
slur. Our guess is that the model never saw English text in training.

**Pattern 8 (3 items).** Some labels are arguable. "Such people should be punished" was
labelled not hate. "Tarang ignores us" was labelled hateful. With one annotator and no
agreement check, part of the measured gap may be label noise.

## Examples (2 or 3 per pattern)

| Pattern | Comment (as written) | Meaning | True label | Step 2 said |
|---|---|---|---|---|
| 1 | ଏହି ଭଜନ ଦୁଣୀୟକୁ ବହୁ ସୁନ୍ଦର ବାର୍ତ୍ତା ଦେବା 🙏 ଜୟ ଜଗନ୍ନାଥ। | "This bhajan gives the world a beautiful message. Jai Jagannath" | not hate | HATE |
| 1 | Thats the besuty of hinduism ❤ | "That's the beauty of Hinduism" | not hate | HATE |
| 2 | ଓଡ଼ିଆ ଭାଷା ଭାରି ବଢ଼ିଆ | "The Odia language is wonderful" | not hate | HATE (0.91) |
| 2 | Same goes for our Assam | | not hate | HATE |
| 3 | Really bro bahut sundar voice tamor🙏 | "Really bro, your voice is very beautiful" | not hate | HATE |
| 3 | Bahut sundar voice didi 😊 | "Very beautiful voice, sister" | not hate | HATE |
| 4 | ତମେ ମା ନୁହ ଜଣେ ଦେବୀ | "You are not just a mother, you are a goddess" | not hate | HATE (0.87) |
| 4 | ଆପଣଙ୍ଗ GK ଭଲ | "Your GK is good" | not hate | HATE |
| 5 | Mora dam achi mu sabu utara kahi deli 🎉🎉 | "I've got the guts, I answered every question" | not hate | HATE |
| 6 | ଆମିଷ ନାଁ ରେ ବାଳ ବି ଏମାନେ ଖାଇଯିବେ | "In the name of non-veg, these people would eat even [vulgar word]" | hateful | not hate |
| 6 | ଏ କି ବାଳ ଉପସ୍ଥାପନା Besharam actor | "What a [vulgar word] presentation. Shameless actor" | hateful | not hate (0.05) |
| 7 | ମରିବ ଆସିଗଲା ସମୟ | "The time to die has come" | hateful | not hate |
| 8 | ସଂସ୍କୃତି ପରମ୍ପରା ର ନଷ୍ଟ କାରୀ ... ଲୋକଙ୍କୁ ଦଣ୍ଡ ଦେବା କଥା | "Destroyers of culture ... such people should be punished" | not hate | HATE |

The number in brackets is how sure the model was that the comment is hate (0 to 1).

## Does training on real Odia fix these?

The Step 3 binary model can't help: it never says "hate". So we checked the class-weighted
3-class run (`multiclass-results` branch, test macro-F1 0.4597), which was trained on native
Odia only. It gets **23 of the 30** right. It calls 19 of the 24 false alarms "neither", and
flags 3 of the 5 missed hateful comments as offensive or hateful. It fixes all of patterns
2 and 3 (identity words, English-letter Odia). Across all 105 false alarms it calls 61 "neither".

So real Odia data fixes the translated-data shortcuts. The new problem is that 42 hateful
training examples are not enough to separate "hateful" from "offensive".
