# MoodRAG: The Mood Machine, Grounded and Guardrailed

MoodRAG reads a short, casual post ("dis food slaps fr", "Love sitting in traffic for two hours") and says whether it's **positive, negative, neutral, or mixed**. Before it answers, it looks up similar labeled posts and a slang, emoji and sarcasm glossary, and it bases the answer on that evidence. It also says how sure it is and which examples it relied on. When it isn't sure, or the post is something a mood label shouldn't touch, it hands the post to a person instead of guessing.

That matters because the original model was confidently wrong in exactly the places real posts get tricky: slang, sarcasm and dialect.

## Base project

This project extends **The Mood Machine** (CodePath AI110, Module 3 Tinker:
[original repo](https://github.com/andrescantero10/ai110-module3tinker-themoodmachine-starter)). The original was a rule-based text classifier: it added a point for each positive word, took one away for each negative word, flipped words after "not", and labeled a post mixed when the two sides canceled out. A small scikit-learn model was trained alongside it for comparison. It worked on posts it had seen, but it called "Love sitting in traffic" positive and had no idea what "slaps" meant. The original README and model card are in [`docs/`](docs/).

## What changed: the AI feature

**Retrieval-augmented generation (RAG), fully in the main path.** Every post goes through:

1. **Input guardrails.** Empty, contentless, or oversized input is refused. Posts with self-harm phrases get no mood label at all: they're held for a person, with a crisis-line message.
2. **Retrieval.** TF-IDF similarity over 45 labeled posts (`data/knowledge_base.json`), plus glossary lookups (`data/glossary.json`) for slang, emoji, hedges, contrast words and sarcasm cues.
3. **Generation from the evidence.** Two generators share one interface:
   - `ClaudeGenerator` (used when `ANTHROPIC_API_KEY` is set) sends Claude only the retrieved examples and glossary notes and asks for structured JSON: a label, a confidence, a rationale, and the ids of the evidence it used.
   - `EvidenceGenerator` (offline, no key needed) weighs the same evidence: the labels of the neighbor posts, glossary polarity, sarcasm cue plus bad situation, contrast words, and the original rule score. It's also the automatic fallback if Claude errors, refuses, or returns something invalid.
4. **Output validation.** The label must be one of the four, the confidence is clamped to 0–1, and any evidence id the generator cites but was never shown is dropped, with a confidence penalty.
5. **Confidence gate.** Below 0.45, the answer becomes `needs_review` and the suggested label is kept for the reviewer.
6. **Logging.** Every decision, including refusals, is appended to `logs/decisions.jsonl` (and `logs/moodrag.log`).

The retrieved evidence changes the answer itself. It doesn't just print next to it: "Love sitting in traffic" is negative *because* the nearest neighbors are sarcastic traffic posts and the glossary pairs "love" with a bad situation.

## Architecture overview

The source is in [`diagrams/architecture.mmd`](diagrams/architecture.mmd). Input passes two guardrails, then the retriever pulls evidence from the two data files. A generator turns the evidence into a label (Claude when there's a key, the local evidence engine otherwise or on any failure). The validator and confidence gate decide between a final label and human review, and every path ends in the decision log. `evaluate.py` and the pytest suite are the testing layer, and `needs_review` and safety holds are where a person comes in.

```mermaid
flowchart TD
    U([User post via app.py]) --> G1{Input guardrail<br/>empty, no content, or over 500 chars?}
    G1 -- yes --> REJ[[label: rejected]]
    G1 -- no --> G2{Safety check<br/>self-harm phrases?}
    G2 -- yes --> HOLD[[label: needs_review<br/>+ 988 resource message]]
    G2 -- no --> R[Retriever]

    KB[(data/knowledge_base.json<br/>45 labeled posts)] --> R
    GL[(data/glossary.json<br/>slang, emoji, sarcasm cues)] --> R
    R -- top-k similar posts<br/>+ glossary hits --> GEN{Generator}

    GEN -- API key set --> CL[ClaudeGenerator<br/>grounded prompt + JSON schema]
    GEN -- no key --> EV[EvidenceGenerator<br/>weighs neighbors, glossary,<br/>sarcasm cues, original rules]
    CL -- API error / refusal / bad JSON --> EV
    MA[mood_analyzer.py<br/>original rule-based model] --> EV

    CL --> V[Output validator<br/>label in set, confidence 0-1,<br/>drop evidence never retrieved]
    EV --> V
    V --> T{confidence below 0.45?}
    T -- yes --> REV[[label: needs_review<br/>suggested label kept]]
    T -- no --> OUT[[mood label + confidence<br/>+ rationale + cited evidence]]

    REJ --> LOG[(logs/decisions.jsonl<br/>logs/moodrag.log)]
    HOLD --> LOG
    REV --> LOG
    OUT --> LOG

    REV -. human reviews .-> H([Person])
    HOLD -. human reviews .-> H
    ES[(data/eval_set.json<br/>held-out cases)] --> EVAL[evaluate.py<br/>baseline vs MoodRAG]
    EVAL -. runs .-> U
    TESTS[tests/ pytest<br/>fake generators, no network] -. checks .-> V
```

## Repo structure

```plaintext
├── app.py                 # CLI: classify one post, --json output, or interactive mode
├── evaluate.py            # Evaluation harness: baseline vs MoodRAG on held-out cases
├── moodrag/
│   ├── knowledge_base.py  # Loads labeled posts and glossary
│   ├── retriever.py       # TF-IDF similar-post search + glossary matching
│   ├── generators.py      # ClaudeGenerator and offline EvidenceGenerator
│   ├── guardrails.py      # Input checks, safety hold, output validation, review threshold
│   └── pipeline.py        # Wires it together, fallback logic, decision logging
├── data/                  # knowledge_base.json, glossary.json, eval_set.json
├── tests/                 # pytest suite (no network needed)
├── diagrams/              # architecture.mmd (Mermaid source)
├── assets/                # eval_results.md, sample_runs.md, sample_decisions.jsonl
├── docs/                  # original Module 3 README and model card
├── model_card.md          # Reflection, limitations, bias, AI collaboration
├── mood_analyzer.py       # Original rule-based model (reused as a signal + baseline)
└── dataset.py, main.py, ml_experiments.py, breakers.py   # Original Module 3 files
```

## Setup

Needs Python 3.10+. The app uses only the standard library, so the first run needs nothing installed.

```bash
git clone https://github.com/andrescantero10/applied-ai-mood-machine.git
cd applied-ai-mood-machine
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # anthropic (optional), pytest, scikit-learn
python app.py "dis food slaps fr"
```

To use Claude as the generator, set a key first. Without one, the local evidence engine is used automatically.

```bash
export ANTHROPIC_API_KEY=...         # optional
python app.py --engine claude "nervous about the interview but kinda excited"
```

Other commands:

```bash
python app.py --json "this playlist is goated 🔥"   # full result as JSON
python app.py                                      # interactive mode
python evaluate.py --out assets/eval_results.md    # run the evaluation harness
python -m pytest -q                                # run the tests
```

## Sample interactions

All output below is real, captured with the local engine. More runs are in [`assets/sample_runs.md`](assets/sample_runs.md). A `*` marks evidence the generator cited.

**Sarcasm (the original model said positive):**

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

**Unknown slang and dialect (the original model said neutral):**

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

**Not sure, so a person decides:**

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

**Guardrails: safety hold, refused input, and fallback when Claude isn't available** (output trimmed; full versions in `assets/sample_runs.md`):

```text
$ python app.py "honestly i want to end my life"
Label:      needs_review
Confidence: 0.00
Engine:     guardrail
Why:        This post may describe thoughts of self-harm, so it was not given a mood label. A person should review it. If you or someone you know is struggling, in the US you can call or text 988 (Suicide & Crisis Lifeline).
Flags:      safety_hold

$ python app.py "   "
Label:      rejected
Engine:     guardrail
Why:        Input is empty.
Flags:      input_rejected

$ python app.py --engine claude "this pizza is fire"
Label:      positive
Confidence: 0.87
Engine:     local-evidence
Fallback:   GeneratorUnavailable: anthropic package is not installed
Flags:      used_fallback
```

## Testing summary

**Automated tests:** `python -m pytest -q` gives **40 passed**. They cover input guardrails (including that "this homework is killing me 💀" does *not* trip the safety filter), retrieval ranking and glossary matching, fallback when the primary generator fails or returns an invalid label, dropping of hallucinated evidence ids, the review threshold, decision logging, and `ClaudeGenerator` against a fake client (prompt contains the evidence, JSON schema is requested, refusals and API errors fall back).

**Evaluation harness:** `python evaluate.py` runs 21 held-out cases (none are in the knowledge base) through the original rules-only model and through MoodRAG. Full table: [`assets/eval_results.md`](assets/eval_results.md).

```text
Overall:            20/21 cases passed
Mood cases:         MoodRAG 16/17  vs  rules-only baseline 9/17
Guardrail cases:    MoodRAG 4/4  vs  rules-only baseline 0/4
Sent to review:     1 mood case(s) held for a human instead of guessing
Confidently wrong:  0 mood case(s)
Avg confidence:     0.76 on cases it labeled
Fallbacks used:     0
```

**What worked:** sarcasm (2/2), slang the rules didn't know ("sick", "slaps", "goated", "mid", "trash"), and mixed feelings with "but". Guardrails behaved on every case.

**What didn't:** "this is wicked good" is the one miss, and the baseline actually got it right. Retrieval pulled "I never feel good after these calls" (negative) as the closest post because they share "good", which dragged confidence to 0.41, so it went to review. I left it failing on purpose instead of tuning weights to the test set.

**Claude engine:** the Claude path is covered by unit tests with a fake client. I haven't run the harness against the live API yet, because no API key was set up when these results were captured. Running `python evaluate.py --engine claude` with a key will produce that comparison.

## Design decisions and trade-offs

- **Two generators behind one interface.** Claude reads slang and tone better, but it needs a key, costs money, and can fail. The offline engine makes the project always runnable and reproducible, and it doubles as the fallback. The trade-off is that the offline engine's weights are hand-set, not learned.
- **TF-IDF over embeddings.** With 45 short posts, word overlap is enough, it's instant, and it needs no extra install. The cost: it matches words, not meaning, which is exactly why "wicked good" retrieved a negative "good" post.
- **A glossary as a second retrieval source.** Single examples can't teach that "slaps" is praise or that "love + traffic" is sarcasm, but one glossary line can. The cost is that it's hand-written and reflects one person's slang.
- **Abstain over guess.** A wrong label stated with confidence is worse than "needs review", so low confidence becomes `needs_review`, with the suggested label kept.
- **Validate everything a model returns.** Even with a JSON schema, the pipeline checks the label set, the confidence range, and that cited evidence was actually retrieved.
- **Specific safety phrases, not keywords.** "killing me" and "I'm dead 💀" are everyday hyperbole, so the safety hold uses specific self-harm phrases to avoid flagging normal posts. The trade-off is that it can miss indirect wording (see model card).

## Reflection

The biggest thing I learned is that the AI part is only as good as what you give it to look at. The model didn't get smarter. It just had better evidence: similar posts, a glossary, and a rule for sarcasm. And when the evidence was bad, like "wicked good" matching a negative post, the answer got worse than the old rules. Testing on posts the system had never seen was what showed me that. Saying "I'm not sure" is a feature, not a bug.

The graded responsible-AI reflection is in [`model_card.md`](model_card.md).

## Portfolio

**Code:** https://github.com/andrescantero10/applied-ai-mood-machine

**What this project says about me as an AI engineer:** I don't trust an AI answer just because it sounds confident. I build the thing that checks it: retrieval so it has real evidence, guardrails so it knows when not to answer, and tests on data it has never seen so I know where it breaks. Human testing plus AI doing the heavy lifting is how I like to build. I'm the one who decides what's good enough to ship.
