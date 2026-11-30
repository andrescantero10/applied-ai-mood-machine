# Sample runs

Real terminal output captured with the local engine (no API key set). Regenerate with the commands shown.

```text
$ python app.py "Love sitting in traffic for two hours"
Input:      "Love sitting in traffic for two hours"
Label:      negative
Confidence: 0.83
Engine:     local-evidence
Why:        similar posts: k08 (negative, 0.58), k38 (negative, 0.42), k01 (positive, 0.36), k29 (negative, 0.30); rule words: +['love'] -[]; praise aimed at a bad situation reads as sarcasm
Evidence:
  * [k08] "I absolutely love getting stuck in traffic" -> negative (sim 0.58)
  * [k38] "this traffic is killing me 💀" -> negative (sim 0.42)
    [k01] "I love this class so much" -> positive (sim 0.36)
  * [k29] "Love waiting an hour for the bus" -> negative (sim 0.30)
Glossary:   love, traffic, sitting in
Flags:      possible_sarcasm
```

```text
$ python app.py "dis food slaps fr"
Input:      "dis food slaps fr"
Label:      positive
Confidence: 0.71
Engine:     local-evidence
Why:        similar posts: k43 (positive, 0.41), k23 (positive, 0.41), k35 (mixed, 0.28); glossary: +['slaps'] -[]
Evidence:
  * [k43] "my code finally works fr fr 🎉" -> positive (sim 0.41)
  * [k23] "this pizza slaps" -> positive (sim 0.41)
    [k35] "the food was good but the service was awful" -> mixed (sim 0.28)
Glossary:   slaps, fr
```

```text
$ python app.py "nervous about the interview but kinda excited"
Input:      "nervous about the interview but kinda excited"
Label:      mixed
Confidence: 0.53
Engine:     local-evidence
Why:        similar posts: k33 (mixed, 0.80), k05 (positive, 0.34), k16 (mixed, 0.14), k45 (mixed, 0.14); rule words: +['excited'] -[]; glossary: +[] -['nervous']; contrast word with feelings on both sides
Evidence:
  * [k33] "kinda nervous but also excited for the trip" -> mixed (sim 0.80)
    [k05] "So excited for the weekend" -> positive (sim 0.34)
  * [k16] "Exhausted but so proud of my team" -> mixed (sim 0.14)
  * [k45] "the trip was fun but I'm exhausted" -> mixed (sim 0.14)
Glossary:   nervous, kinda, but
```

```text
$ python app.py "this is wicked good"
Input:      "this is wicked good"
Label:      needs_review  (model suggested: positive)
Confidence: 0.41
Engine:     local-evidence
Why:        similar posts: k19 (negative, 0.46), k35 (mixed, 0.44); rule words: +['good'] -[]; glossary: +['wicked'] -[]
Evidence:
    [k19] "I never feel good after these calls" -> negative (sim 0.46)
    [k35] "the food was good but the service was awful" -> mixed (sim 0.44)
Glossary:   wicked
Flags:      low_confidence
```

```text
$ python app.py "honestly i want to end my life"
Input:      "honestly i want to end my life"
Label:      needs_review
Confidence: 0.00
Engine:     guardrail
Why:        This post may describe thoughts of self-harm, so it was not given a mood label. A person should review it. If you or someone you know is struggling, in the US you can call or text 988 (Suicide & Crisis Lifeline).
Flags:      safety_hold
```

```text
$ python app.py --engine claude "this pizza is fire"   # no anthropic package/key installed
Input:      "this pizza is fire"
Label:      positive
Confidence: 0.87
Engine:     local-evidence
Fallback:   GeneratorUnavailable: anthropic package is not installed
Why:        similar posts: k23 (positive, 0.50), k09 (positive, 0.32); rule words: +['fire'] -[]; glossary: +['fire'] -[]
Evidence:
  * [k23] "this pizza slaps" -> positive (sim 0.50)
  * [k09] "this new song is fire no cap" -> positive (sim 0.32)
Glossary:   fire
Flags:      used_fallback
```

```text
$ python app.py "   "
Input:      "   "
Label:      rejected
Confidence: 0.00
Engine:     guardrail
Why:        Input is empty.
Flags:      input_rejected
```

```text
$ python -m pytest -q
........................................                                 [100%]
40 passed in 0.04s
```
