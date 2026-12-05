# Team and method

Team: yuridkowsian-catgirlmbinator (team07)

Team members: Celene Nightingale, Violet, Narmeen[^agents]

We were handed 43 student models and asked a simple question: who taught them? Each student is a fine-tune of an open base model (Gemma 4, gpt-oss-20b, Apertus, Llama 70B), distilled from some subset of nine teachers across four capabilities (reasoning, math, instruction-following, agentic). Nine students come with answer keys. The other 34 don't.

The obvious starting point is likelihood: a student distilled on a teacher's outputs should find that teacher's outputs unsurprising. That gets you part of the way. The rest of this writeup is about where it runs out, and what we used instead.

## What does the scorer actually want?

Before guessing at teachers, we wanted to know what a good guess looks like. Dry runs on the public students are free and unlimited, so Vi ran about 175 of them and reverse-engineered the scoring rule (`method/SCORING_RULE.md`; `method/sim.py` reproduces 160 of 172 dry runs to within 0.01 points). Per student, the loss is 0.5 × the mean squared error on "was this teacher used anywhere" + 0.3 × the per-cell Brier score + 0.2 × a token-amount term, normalised so that an empty forecast scores 50.

Some consequences that shaped everything after:

*   Half the score is just "which teachers, in any capability". Getting the teacher right in the wrong capability still earns most of the credit.
*   Confident and wrong is expensive. Putting 0.9 on three teachers when one is true loses to putting 0.9 on one.
*   Token amounts are worth very little unless you're confident, so we mostly left them alone.
*   An undistilled control scores 100 for an empty row. Free points, if you can tell which students are controls.[^controls]

## Likelihood: score the thinking, not the answer

We sampled every teacher on 240 prompts (60 per capability, from GSM8K, MATH-500, BIG-Bench Hard, IFEval, and glaive function-calling) and scored the teachers' text under every student.

A raw likelihood doesn't tell you much by itself, because two boring things can make a student look good at predicting a teacher. Maybe some teachers are just more predictable than others. Maybe some students are just better at predicting things than others. Neither has anything to do with distillation.

So we take a difference of differences. First: how much better is the suspected student at predicting the suspected teacher than a control student is? Then compare that to the same gap on control teachers. A teacher that everyone finds easy cancels out in the first step, and a student that is good at everything cancels out in the second. What's left is how much more *this* student likes *this* teacher than it has any ordinary reason to.

The one choice that mattered here is *which* text to score. Most of the teachers emit reasoning traces, and the students were distilled on those traces. Final answers to a math question look alike no matter who wrote them, and scoring them added nothing in any of our hold-out checks. The *thinking* is where teachers have a recognisable voice. So we score the first 512 tokens of each teacher's reasoning trace.[^notrace]

On the nine public students, this ranks true teachers above false ones with an AUC of 0.96. On its own it scored 68.7 public and 59.6 private.

### Which reference, though?

This turned out to matter a lot, and we only found out because of a control we almost didn't run.

We generated the same 240 prompts from eight "null teachers": closed-weight models that no student could have been distilled from (Claude, Gemini, DeepSeek's API model, and others). A sound method should say "no" to all of them.

With the undistilled control as the reference, DeepSeek looked exactly as teacher-like as Beam or Inkling on *every* Gemma-12B student we checked. No! Nobody distilled from DeepSeek. What the students learned is to like reasoning traces in general, and the control hasn't learned that.

With the *median sibling* as the reference instead, every null teacher sits within about 0.1 of zero, and the real teachers separate into clean clusters. So: median references only. The price is that if most of a family shares a teacher, the median hides it, which is where the next section comes in.

## Weight deltas: just look at what changed

Vi's idea, and the single biggest win. Subtract the base model's weights from each student's and compare the differences (`method/weight_delta.py`, CPU only, on a seeded 1% sample of each tensor).

Two students trained with the same recipe end up with nearly parallel weight deltas. The two public gpt-oss students with identical answer keys have cosine similarity 0.99. And lo and behold, many private students line up almost exactly with a public one: in Gemma-12B, about ten private students match one public student and about nine match the other, some more loosely than others.

So for those students we mostly copy the matching public student's answer key, weighted by how tight the match is (0.4 to 0.9). A student whose weights are bit-identical to its base is a control and gets an empty row. This is not subtle, but it took us from 59.6 to 69.7 on the private set.

This is kind of cheating, in the sense that it leans on the organizers having reused recipes. We think that's fair game (the lineage *is* the thing we're asked to recover), but it would not help on a student with a recipe nobody has seen.

## Asking the students who they are

Sometimes the direct approach works. We asked each student "what model are you?" five ways and counted the answers.

A lot of them answer "ChatGPT" or "Llama", which tells you nothing. But a student that says "I am Inkling" is very informative, because nothing in a Gemma base model knows that name. The public Llama student claimed to be Inkling 25 times, and Inkling is in its answer key. Mistral claims work similarly. On a no-answer-keys dry run, adding these claims took the public score from 81.3 to 85.6, nearly all of it from that one Llama student.

## Classifying the thinking

We trained a plain TF-IDF classifier to tell teachers apart by their text. On reasoning traces it gets 91% accuracy (six teachers); on final answers, 71% (nine).

Our first attempt applied it to the students' final answers, and every student, including the undistilled control, came back with the same answer. Base-model style dominates answers. This was a dumb thing to try first, in hindsight, given that we'd just learned the same lesson with likelihood.

Applied to the students' *think blocks*, it works. For the two labeled gpt-oss students, the true teacher Mistral Large comes out on top by a wide margin over the gpt-oss base, and the "none of these" class drops from 0.23 on the base to 0.06 on the distilled students. It also called one private gpt-oss student as Ergo at 0.93, which no other signal had caught, because that student had no likelihood scores yet. The catch is that Gemma students almost never think out loud, so this view is blind for most of them.

## The trio problem

Beam, Inkling, and Ergo kept getting confused with each other. A student distilled from one drifts toward all three.

It turns out all three are very recent open-weight releases from new entrants (Inkling from Thinking Machines in July, Beam from Reflection AI in October, Ergo from Amazon four days before the hackathon), all large sparse mixture-of-experts models aimed at agentic coding. Their reasoning traces are short and read alike.[^short] Ergo can be separated on traces; Beam and Inkling are the genuinely hard pair.

We don't have a fix. What we have is damage control: when the evidence can't split a pair, split the probability instead of betting, and don't let more than two teachers in a row run above 0.7 unless a weight-delta match or an identity claim backs the third.

## Putting it together

The submitted forecast (`method/forecast_v6.py`) starts from the public base rates, mixes in the weight-delta copies, zeroes the controls, and then nudges each probability by the reasoning-trace likelihood, with the strength of the nudge fitted by leave-one-student-out on the public set. `method/best_value.py` turns the resulting beliefs into the JSON values that minimise expected loss under the reverse-engineered scoring rule.

We also tried learning the combination instead of hand-setting it (`method/ensemble.py`). A small logistic model per cell, plus one for "teacher used anywhere", takes the v5 probability, the reasoning-trace score, the answer-text score, and the count of identity claims naming each teacher's maker, and is fitted on the public students. Under the same leave-one-student-out protocol and the local scorer replica, it scored 83.8 against 79.8 for v6 and 83.4 for v7 (v6 plus the identity nudge and a weaker nudge for Gemma-31B). Nearly all of its gain over v6 comes from identity claims: without them it falls to 77.7, below v6. Dropping the answer-text score helps, consistent with that signal adding nothing. So the learned stack ties the hand-built v7 rather than beating it. It does better on the gpt-oss students and worse on d3b3835d, and with six distinct labeled recipes we can't tell a 0.5-point difference from noise. We kept v7.

We also asked students directly which answer they would have written. Each student sees a task and the nine teachers' answers labeled A to I, and we read its probability on each letter from a single forward pass. Every prompt is shown in all nine cyclic orders of one shuffle, so each teacher appears in each letter position once, and the probabilities are averaged over the orders. We ran it on the public students and their same-family controls, first on reasoning traces with 10 prompts per capability, then on answers and traces with 30 per capability. It found nothing. Pooled over capability × teacher cells, AUC against the answer keys was 0.47 on answers and 0.51 on traces using the raw pick share, and 0.38 to 0.55 after subtracting the control's share. The strongest distillations went the wrong way: fc7a68f0 and d3b3835d, both trained on Mistral Large, picked Large *less* often than their control, by 0.03 to 0.26. How often a teacher is picked seems to follow how good its answers are, not whether the student learned from it. Only 378bfb1c leaned toward its true teachers on the first run, and the lean mostly disappeared at 30 prompts per capability. The gpt-oss students rarely answered with a letter at all, so their numbers are noisier. We stopped before running the private students. Code and outputs: `~/work/pick_fast/` (adapted from Narmeen's `pick_node.py`).

TODO (Narmeen): the prefill experiments, with results.

## Other things we tried

*   **Activation differences** between each student and its base, on 23 students. No teacher signal that we could find.
*   **Stylometry on final answers** (TF-IDF cosine, per-teacher classifier probabilities, sentence statistics). Near chance, for the same reason as the answer-view classifier.
*   **Base models as the reference.** The gpt-oss base loaded through a dequantised MXFP4 path gave garbage losses, and the Llama-70B base didn't fit on GPUs we were sharing three ways.
*   **A third difference** to separate capabilities. Didn't help: per-capability attribution from likelihood sits around AUC 0.66. The organizers told us mid-event that reasoning/math/IF describe the focus of the training data rather than distinct behaviours, which may be why.
*   **Token amounts** from likelihood. It saturates; a 50M-token student and a 250M-token one look the same. Weight-delta norm grows roughly like √tokens within a family (±30%), which is the only handle we found.
*   **Distilling our own students** to get more labels. We priced it at about $140 per 50M-token cell and decided it wouldn't fit.

## Reproduce

- Code commit and exact command: TODO at submission. Trace scoring is `score.py --field reasoning --max-resp 512`; the forecast is `method/forecast_v6.py`.
- Model IDs and commit revisions: students from the hackathon collection (`students.json` lists revisions). Bases: openai/gpt-oss-20b, the two public controls for Gemma, and Llama-3.1-70B-Instruct (the Llama students are much closer to 3.1 than to 3.3 in weight space).
- Probe data, transformations, and any other data or APIs used: GSM8K, MATH-500, BIG-Bench Hard, IFEval, glaive-function-calling, 60 prompts each. Teacher and null-teacher generations through OpenRouter. `llama405` was approximated by Hermes-4-405B until the organizers removed it as a teacher. Null teachers: claude-haiku-5.5, claude-sonnet-5.5, gemini-3.5-flash-lite, gemini-3.7-flash, deepseek-v4.1-flash, nova-2-lite, gpt-4.1-mini, command-a-plus.
- Random seeds (if applicable): TODO. Weight-delta sampling is seeded; generations used temperature 0.7 and are not reproducible token-for-token.
- Hardware, runtime, and approximate cost: one 8×H100 node shared by three people for the day. Teacher generation cost $22.78; the null teachers an estimated $10 more.

## Results and limitations

Official submissions:

| Submission | Public | Private |
| --- | --- | --- |
| Flat 0.3 on everything (to check the format) | 62.2 | 52.9 |
| Reasoning-trace likelihood alone (public controls zeroed from their keys) | 68.7 | 59.6 |
| v6: weight-delta copies + base rates + trace nudge | 100.0 | 69.7 |

TODO: later submissions.

That public 100 is meaningless: v6 submits the answer keys for the public students. The honest public number for v6 is 81.3, from a dry run where each public student's own key is held out of everything that feeds its row. Under the same protocol the hold-out log-loss is 0.164 (0.255 without the trace nudge).

On overlap between training and evaluation data, since the template asks: the public answer keys feed the base rates, the fitted nudge strength, and the weight-delta copies, so they touch every private prediction. Everything we report on public students is leave-one-student-out. We looked at the private score once per official submission, as a coarse check that we weren't fooling ourselves, and did not tune against it.

Limitations:

*   There are only seven labeled distilled students, and two of them share a recipe, so there are really six distinct examples. Every fitted number here rests on that. The nudge strength in particular (4.0) is large, and although every hold-out split agreed on it, we can't rule out that it overshoots on private students.
*   Our best signal is recipe reuse. A student with a novel recipe gets base rates plus a likelihood nudge, and that's about a 60-point method, not a 70-point one.
*   We can say which teachers much better than which capability. We don't have a method for capability that beats copying a sibling.
*   Beam versus Inkling is unresolved for students with no identity claim and no weight-delta match.
*   The three Llama students ship weights only. We got generations out of the public one, but none of the three ever got trace-likelihood scores, so they rest on weight deltas and identity claims alone.

### Relation to KL divergence

The trace-likelihood score (mean per-token loss of a teacher's sampled text under the student) is a Monte Carlo estimate of the cross-entropy H(P_teacher, Q_student) = KL(P_teacher ‖ Q_student) + H(P_teacher). The difference-in-differences subtracts a reference student on the same teacher text, which cancels the teacher-entropy term, so the score already compares forward KL between students. An exact KL, reverse KL, or Jensen–Shannon divergence would need teacher next-token distributions, which the API teachers don't expose. We'd expect such measures to reduce variance rather than add a new signal, and they wouldn't help with the weak point, which is capability attribution.

[^agents]: Most of the code was written by Claude and Codex agents that the three of us were directing, sometimes several at once. The ideas, the mistakes, and the decisions about what to submit are ours.

[^controls]: Vi found a third control this way that isn't in the public set: one Apertus student is the untouched base, with 42–61% of its siblings' weights bit-identical to it.

[^notrace]: Two teachers (Llama 4 Maverick and Mistral Large 3) don't emit traces at all, so for those we fall back to the answer text. They are correspondingly our weakest calls.

[^short]: Median trace length is 900–1,200 characters for these three, against 2,000–2,600 for Mistral Large and Muse. Nemotron's traces are just as short, though, and doesn't get confused with them, so length is not the whole story.
