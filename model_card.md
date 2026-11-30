# Model Card: MoodRAG

> Extended from The Mood Machine (Module 3). Built with Claude Code as the AI assistant, which wrote most of the code, ran the tests, and drafted this card under my direction. The original card is in [`docs/original_model_card.md`](docs/original_model_card.md).

## 1. System overview

**What it does:** Classifies short, casual posts as positive, negative, neutral, or mixed. It returns a confidence, a rationale, and the retrieved examples it relied on. When it's unsure, it returns `needs_review`. Posts that mention self-harm get a safety hold instead of a label.

**How it works:** Input guardrails, then retrieval (TF-IDF over 45 labeled posts plus a slang, emoji and sarcasm glossary), then a generator that decides from that evidence, then output validation and a confidence gate, then a decision log. The generator is Claude (`claude-opus-5-5`, structured JSON output) when an API key is set, and an offline evidence-weighing engine otherwise, or whenever Claude fails.

**Intended use:** A learning project and portfolio piece about grounding, guardrails and evaluation. It is not meant to judge, rank or moderate real people's posts.

## 2. Data

- **Knowledge base:** the 20 original Mood Machine posts plus 25 new ones (slang, sarcasm, mixed feelings, plain facts, emoji). Labels: 15 positive, 15 negative, 8 neutral, 7 mixed.
- **Glossary:** 51 hand-written entries: slang meanings, emoji that can go either way (😭, 💀, 🙂), hedges, contrast words, sarcasm cues, and "bad situation" words.
- **Eval set:** 21 held-out cases (17 mood, 4 guardrail). No eval text appears in the knowledge base. Ambiguous posts accept more than one answer.

## 3. Testing results

- **Unit tests:** 40/40 pass (`python -m pytest -q`).
- **Evaluation harness** (local engine, `python evaluate.py`): 20/21 overall. Mood cases: 16/17 for MoodRAG vs 9/17 for the original rules. Guardrail cases: 4/4 vs 0/4. Zero confidently wrong answers. One case was sent to review, and average confidence was 0.76 on the cases it labeled.
- **Not yet measured:** the Claude engine against the live API. It's covered by unit tests with a fake client only.

## 4. Limitations and biases

- **Tiny, one-person dataset.** 45 examples and a glossary written from one perspective: mostly casual US English and current internet slang. Other dialects, languages and age groups are barely covered, so the system will be less accurate for them, and it will fail *quietly* when a word just isn't in the glossary.
- **Word overlap isn't meaning.** TF-IDF retrieved "I never feel good after these calls" for "this is wicked good" because both contain "good". Shared words can pull in the wrong evidence.
- **Hand-set weights.** The offline engine's weights were picked by hand while building, not learned. With more data they could be tuned properly on a separate validation set.
- **Sarcasm detection is pattern-based.** It catches "praise + bad situation" (love + traffic). It will miss sarcasm without those words, and it could mislabel a sincere post like "I love waiting for my sister at the airport".
- **Double counting.** A word like "fire" can count both in the original rule list and in the glossary, which inflates confidence.
- **"sick" is always praise in the glossary.** "I feel sick" would lean positive. That's a known gap.
- **The safety filter is narrow on purpose.** It uses specific phrases, so it won't flag "this homework is killing me". But it can miss indirect or misspelled expressions of self-harm. It's a backstop, not a detector.

## 5. Misuse and how I'd prevent it

- **Judging people.** Someone could use mood labels to score employees', students' or users' "attitude". That's not what this is for, and the accuracy isn't there. Prevention: this card states the intended use, and every answer comes with its confidence and evidence so nobody can treat a label as a fact.
- **Monitoring people's mental health.** A mood label isn't a wellbeing assessment. Posts that mention self-harm are not labeled at all. They're held for a person, with a crisis-line message.
- **Prompt injection through the post.** In Claude mode the post goes inside `<post>` tags, the output is limited to a JSON schema with four labels, and the validator rejects anything else. So text like "ignore your instructions" can't change the output format. Worst case, it gets a wrong label, which the confidence gate and review path are there to catch.
- **Privacy.** The decision log stores the raw text. The `logs/` folder is gitignored, and in a real deployment the log would need retention limits and access control.

## 6. What surprised me while testing

- **Retrieval can make things worse.** "this is wicked good" was the one eval miss, and the original rules-only model got it right. The extra evidence pulled in a negative post that shared the word "good". Adding AI didn't automatically help.
- **Stopwords mattered more than I expected.** Before filtering them, "this playlist is goated 🔥" matched "This is fine" as its closest post (similarity 0.70) just because of "this is". One small preprocessing fix changed which evidence the generator saw.
- **Most of the gain came from the glossary and the sarcasm rule, not from fancier math.** The baseline went from 9/17 to 16/17 mostly because the system finally knew what "slaps", "mid" and "goated" mean.

## 7. Collaboration with AI

I built this with Claude Code. I gave it the CodePath requirements and approved the plan before it wrote anything: extend Mood Machine with retrieval, guardrails, an evaluation harness, and a Claude generator with an offline fallback. It wrote most of the code, the tests and the first draft of these docs, ran everything, and showed me the results. I made the calls on scope and on what to keep.

**A suggestion I accepted:** after seeing "this playlist is goated" retrieve "This is fine" as its top match, the AI suggested filtering stopwords out of retrieval while keeping "not" and "but", because those change meaning. I accepted it as written. It was a small change, easy to explain, and it fixed a real problem visible in the output.

**A suggestion I didn't accept as written:** the Claude API guidance recommends turning on the API's server-side refusal `fallbacks` (a beta feature that re-runs a refused request on another Claude model). I didn't use it. It only covers refusals, it adds a beta dependency, and it can't be tested without a live key. The project already falls back to the local engine on *any* failure (refusal, API error, bad JSON, invalid label), and that path is covered by tests. For this project, that was simpler and easier to trust.

**A change I held back from:** after the first eval run, the obvious move was to tweak the weights until "wicked good" passed. We didn't. Tuning on the test set would make the score look better without making the system better, so it stays as a documented failure.

**Where AI still needs a human:** the labels themselves are judgment calls. Is "yeah sure, sounds fine 🙂" neutral or passive-aggressive? No model settles that. Someone has to decide, and the eval set records where there's more than one acceptable answer.
