# Team and method

Team: yuridkowsian-catgirlmbinator (team07)

Team members: Celene Nightingale, Violet Ai, Narmeen[^agents]

We were handed 43 student models and asked a simple question: who taught them? Each student is a fine-tune of an open base model (Gemma 4, gpt-oss-20b, Apertus, Llama 70B), distilled from some subset of nine teachers across four capabilities (reasoning, math, instruction-following, agentic). Nine students come with answer keys. The other 34 don't.

The obvious starting point is likelihood: a student distilled on a teacher's outputs should find that teacher's outputs unsurprising. That gets you part of the way. The rest of this writeup is about where it runs out, and what we used instead.

In particular, we worked our way backwards: from how similar the students' outputs and reasoning traces are to each teacher's, to their probability distributions, to what changed at the weight level. That let us identify the training updates themselves, and the directions in which they pulled the weights. We were surprised by how much this hierarchy, starting from outputs and building our way towards the training process, revealed.

**The short version, if you read one section:** our most useful idea came late and wasn't about teachers at all. Asking "which teachers?" of every student, we missed that some students were *earlier checkpoints of other students*. A simple containment test on the weights reads that directly: if A's change from the base sits entirely inside B's, down to identical bits, then B was trained starting from A. With one labeled student at the end of a chain, it hands you the recipe of every checkpoint before it. It took our private score from 76.6 to 92.7 in two submissions. See [Who was trained from whom?](#who-was-trained-from-whom).

## Methods

Seven methods worked for us. They go from the outside of a student to the inside: what it says, how it thinks, what changed in its weights, and how it was trained. The first four only need to run the students. The last three need their weights and their base model.

1. **Model Identity Leakage in the Student.** We ask each student what model it is. When it won't say, we start its reply with "I was trained on outputs from" and see how likely each teacher's name is as the next word. We compare that with names of models nobody was distilled from. A name the base model has never heard of can only have come from the teacher.
2. **Looking at reasoning traces.** We have every teacher reason through the same prompts, and measure how easily each student predicts that reasoning. Final answers look alike whoever wrote them. The reasoning is where a teacher has a voice. We always compare twice: against the student's own siblings, and against null teachers, which are closed models nobody could have distilled from. [Rawat and colleagues](https://arxiv.org/abs/2607.09692) have published this kind of comparison for a single teacher. What we add is scoring only the reasoning, using siblings as the reference, and handling several teachers per student.
3. **Make the null teachers match the style.** Several teachers write in the same clipped style, and a student trained on one of them learns to like them all. So we added null teachers that write that way too, and score a real teacher by how much more the student likes it than its style alone predicts. Every text method we tried fooled us until we did this. As far as we know, using style-matched null teachers as the control, and not just as a sanity check, is new. In epidemiology this is called a negative control, as in Lipsitch, Tchetgen Tchetgen and Cohen, 2010.
4. **Make the student think out loud.** Most Gemma students never show their reasoning, so there was nothing to read. We force the thinking channel open, let the student carry on, and run a classifier trained on teacher reasoning over what comes out. Earlier work classifies a student's outputs, for example "Who Taught You That?" at Findings of ACL 2025. For us, final answers carried the base model's style and nothing else, and forced thinking is what made classification work.
5. **Weight Diffing approaches.** For each student we take its weight delta: its weights minus its base model's, on a fixed 1% sample of every tensor. Two students trained on the same recipe have deltas with cosine similarity close to 1. The two public gpt-oss students with the same answer key score 0.99. So a private student whose delta matches a public one inherits that student's answer key, weighted by how close the match is. The deltas also add. We regress a private student's delta on its matched public delta and keep the residual. For exact copies the residual is noise, with cosine 0.00 to everything else. For the rest, residuals within a sub-variant agree at 0.92 to 0.97. Residuals across clusters built on different base recipes still agree at 0.23 to 0.32, far above chance in 120 million dimensions. An "Ergo direction" learned from residuals in one cluster separates the Ergo students in the other cluster perfectly, in both directions. To name the teacher, we take a student's change in the MLP output weights, relative to the plainest student in its cluster. We weight it by each neuron's average activation and read it through a lens onto the vocabulary, which gives the tokens the change makes more likely. Matched against each teacher's distinctive vocabulary, the true swapped-in teacher ranks first for 17 of 19 students, out of 17 candidates. This works for one teacher against a known background, not for a whole recipe. Deltas that add and transfer like this are known as task arithmetic: [Ilharco and colleagues, 2023](https://arxiv.org/abs/2212.04089).
6. **SLT and training dynamics (Predicting directions of weight updates).** Run a teacher's text through the base model and record which way the loss wants the weights to move. That is roughly the direction a fine-tune on that teacher would push them. Taken at the student instead, the same idea measures how much the student still has left to learn from a teacher, and then it needs no base model at all. The closest prior idea is [TracIn](https://arxiv.org/abs/2002.08484), which uses gradients to trace how training data moves a model. As far as we know, nobody has used it to identify a teacher.
7. **Read the training history off the weights.** For each student we take its weight delta: its weights minus its base model's weights. For two students A and B in the same family, we measure how much of A's delta is contained in B's. That is the projection of B's delta onto A's, divided by the squared length of A's delta. Two students trained independently on related data score 0.2 to 0.4. Some pairs score 1.00 on every tensor. And on the weights A changed, B is bit-identical to A far more often than to the base. Independent training runs practically never produce identical bits, so B must have been initialised from A: A is an earlier checkpoint of B's training. Sorting a family by the size of each delta then gives a chain of checkpoints. A labeled student at the end of a chain bounds its ancestors. They can only have its teachers, and only from the earliest training stages. The text tells us which stage came first, because a student's text reflects its most recent stage most strongly. As far as we know, this containment test is new, and it was worth more points than anything else we did.

Three principles ran through all seven. Every score is a difference against a control that differs only in the thing we are testing. Every claim is checked on students it was not built on: leave one public student out, or learn in one cluster and test in the other. And when we used the leaderboard to check a reading, we wrote down the predicted score for each outcome before submitting.

## Summary: the recipe that worked

Our best held-out public score is 87.8. On the private set the method alone reached 76.6, and 97.3 after we used the leaderboard to check our readings of single students (see Results). What got us there was a recipe that goes one level deeper at each step, from what the students say to how they were trained. Each step told us something different. All code is in the [team repository](https://github.com/01-1/model-genealogy-hackathon-2026-team07).

1. **Ask the students who they are.** A student that says "I am Inkling" has named its teacher, because nothing in its base model knows that name. This found Inkling and Mistral, even in students with no labeled sibling, and added 4.3 points on a dry run. It is blind to Beam, Muse and Maverick. Code: [mg/identity_probe.py](https://github.com/01-1/model-genealogy-hackathon-2026-team07/blob/main/mg/identity_probe.py), [mg/latent_id.py](https://github.com/01-1/model-genealogy-hackathon-2026-team07/blob/main/mg/latent_id.py).
2. **Score each teacher's reasoning traces under the student, against a close control.** The control is the student's siblings, or a null teacher that writes in the same style. This tells you which teachers were used: AUC 0.96 on the public students. It cannot separate two teachers that write alike, like Beam and Inkling. Code: [method/score.py](https://github.com/01-1/model-genealogy-hackathon-2026-team07/blob/main/method/score.py), [mg/mn_score.py](https://github.com/01-1/model-genealogy-hackathon-2026-team07/blob/main/mg/mn_score.py), [mg/matched_contrast.py](https://github.com/01-1/model-genealogy-hackathon-2026-team07/blob/main/mg/matched_contrast.py).
3. **Compare what changed in the weights.** Students trained on the same recipe line up at cosine 0.99, so a labeled student's answer key carries over to its matches. That took private from 59.6 to 69.7. What is left after removing the match points to the one teacher that was added or swapped. That is how we found Ergo replacing Maverick in ten students. Dropping Maverick there, and in two more, was the cleanest single gain: 2 points on private. The base model's gradient on Ergo's text confirms it with no labels at all. Code: [method/weight_delta.py](https://github.com/01-1/model-genealogy-hackathon-2026-team07/blob/main/method/weight_delta.py), [mg/resid.py](https://github.com/01-1/model-genealogy-hackathon-2026-team07/blob/main/mg/resid.py), [mg/ergo_dir.py](https://github.com/01-1/model-genealogy-hackathon-2026-team07/blob/main/mg/ergo_dir.py), [mg/mav.py](https://github.com/01-1/model-genealogy-hackathon-2026-team07/blob/main/mg/mav.py), [mg/grad_probe.py](https://github.com/01-1/model-genealogy-hackathon-2026-team07/blob/main/mg/grad_probe.py).
4. **Read the training history.** If all of one student's change sits inside another's, the second was trained from the first. That gave us checkpoint chains and, with the text evidence, which training stage came first. Changing three rows this way moved private from 76.6 to 92.7. Code: [mg/gram.py](https://github.com/01-1/model-genealogy-hackathon-2026-team07/blob/main/mg/gram.py), [mg/chain.py](https://github.com/01-1/model-genealogy-hackathon-2026-team07/blob/main/mg/chain.py).

## What does the scorer actually want?

Before guessing any teachers, we wanted to know how we'd be graded. Practice submissions (dry runs) on the public students cost nothing, so Vi sent about 175 of them and worked out the formula from the scores. Her copy of the formula (`method/sim.py`, written up in `method/SCORING_RULE.md`) matches 160 of 172 of those scores to within a hundredth of a point.

The formula has three parts. Half of it asks whether you named the right teachers at all, in any capability. Three tenths asks whether you put each teacher in the right capability. The last fifth is about token amounts. An empty guess scores 50.

Some consequences that shaped everything after:

- Half the score is just "which teachers, in any capability". Getting the teacher right in the wrong capability still earns most of the credit.
- Confident and wrong is expensive. Putting 0.9 on three teachers when one is true loses to putting 0.9 on one.
- Token amounts are worth very little unless you're confident, so we mostly left them alone.
- An undistilled control scores 100 for an empty row. Free points, if you can tell which students are controls.[^controls]

# Part 1: Outputs

## Asking the students who they are

Sometimes the direct approach works. We asked each student "what model are you?" five ways and counted the answers.

A lot of them answer "ChatGPT" or "Llama", which tells you nothing. But a student that says "I am Inkling" is very informative, because nothing in a Gemma base model knows that name. The public Llama student claimed to be Inkling 25 times, and Inkling is in its answer key. Mistral claims work similarly. On a no-answer-keys dry run, adding these claims took the public score from 81.3 to 85.6, nearly all of it from that one Llama student.

Most students don't volunteer a name, though, so we also tried not waiting for them to. Start the reply for them ("I was trained on outputs from") and measure how likely each teacher's name is as the next words, compared with names of models nobody was distilled from, and compared with the undistilled control. This recovers Mistral and Inkling for students that never say either out loud, including all three Gemma-31B students whose recipe matches no labeled sibling, and it names Ergo in six of the ten Ergo students. It is blind to Beam, Maverick and Muse, and to every gpt-oss student. Reading the same names off intermediate layers with a logit lens found nothing. A Jacobian lens did no better. We computed its rows exactly for 423 tokens and checked that it works on the undistilled control (it finds the unstated intermediate entity in multi-hop questions 88% of the time in its top five). On the two public Gemma-12B students it saw Inkling and Mistral only one token before the student wrote those names anyway, and nothing for Beam, Muse or Maverick (teacher-level AUC 0.52). The lens reads what the model is about to say, and these students aren't about to say it.

Narmeen ran the behavioural probes. Asking a student "which of these responses is yours?" gave pooled AUC 0.38 to 0.55 on the public students: no signal. Prefilling the student's answer with the opening of each teacher's answer and blending the resulting likelihoods into the forecast covered 13 of the 19 private Gemma-12B students and gained 0.14 on public. A battery of 20 self-description questions found explicit Mistral self-naming in every student of one Gemma-12B recipe and two Gemma-31B students, and Inkling in every student of the other recipe, and no names at all in the Gemma-31B trio, gpt-oss or Apertus. Her forced-thinking generations, with a classifier that includes the null teachers as classes, are what first said the smallest gpt-oss student was Beam and not Ergo. TODO (Narmeen): check and correct.

- **Stylometry on final answers** (TF-IDF cosine, per-teacher classifier probabilities, sentence statistics). Near chance, for the same reason as the answer-view classifier.
- **Self-recognition and favouritism.** Language models are known to recognise and favour their own text when grading, at least some of them. Does a student favour its teacher's? Asked directly ("which of these nine answers is closest to what you'd write"), no: chance. Asked to grade one answer at a time from 1 to 9, the pooled result is also chance, but that hides a split. Within Gemma-12B, students that have Maverick grade Maverick's answers higher than students that don't (separation 0.90). We first wrote that up as favouritism. Then we ran the null teachers through the same test, and the Maverick students also grade Mistral Large 3 higher (0.89), and Gemini (0.84) and Nova (0.83), which nobody was distilled from. So what they favour is a style of answer (short and direct), and Maverick happens to write that way. We found no favouritism that is specific to a student's own teacher.
- **Philosophical stances.** We wrote 216 two-option questions across ethics, metaphysics, epistemology, decision theory and so on, where the teachers genuinely split (on 161 of them). Students do not lean toward their own teacher's answers (0.50 to 0.57, chance). In hindsight there was no path: nobody was distilled on philosophy. But the answers turned out to be a fingerprint of something else. A student's stances alone, with no teacher data at all, sort the Gemma-12B students into the same recipe clusters the weights found (18 of 19 on one split, 16 of 17 on the other), and group the Gemma-31B students the same way the weights do. So which *recipe* a student had is readable from behaviour without weights, even though which *teacher* is not.
- **Shared wrong answers.** Where teachers disagree with each other on a math or reasoning item, does a student side with its own teacher more than an undistilled control does? We couldn't tell: the teachers disagreed on only 15 of 120 items. Our probe sets (GSM8K, MATH-500, BIG-Bench Hard) are too easy for frontier teachers. With another day we'd rerun this on something that actually splits them, like GPQA Diamond.
- **Shared names.** Do students reuse their teacher's favourite character and variable names? Models converge on names with or without distillation, so this needs the same control, and after applying it there were about twenty teacher-distinctive names in the whole dataset and eight uses of them by any student. Too sparse to say anything.
- **Showing an outside model examples of each teacher.** Give an unrelated model (Qwen2.5-7B) a few of teacher T's answers in context, then ask how likely the student's answer is as the next one. If the student writes like T, it should be more likely after T's examples than after another teacher's. It looked promising at first: on Gemma-12B, Maverick's column separated students with Maverick from students without at AUC 1.00. Then the null teachers did the same thing. Gemini's examples gave 0.99 for the "Maverick" split and DeepSeek's gave 0.85 for the "Ergo" split, better than Ergo's own 0.80. So this measures one coarse axis, terse answers versus wordy ones, and not which teacher. Without the null teachers we would have reported it as working.
- **Bigger classifiers.** A fine-tuned language-model classifier beats the TF-IDF one by ten points on teacher text (0.85 against 0.76). On student text it changes nothing we could measure. The bottleneck was never telling teachers apart; it is that students don't write like their teachers.
- **Ambiguous instructions and method choices.** Where a prompt can reasonably be read two ways, or a math problem solved two ways, does a student side with its teacher? After keeping only items where teachers actually differ we had 19 to 48 per set, on one family. Instruction-following pointed the right way and was not distinguishable from zero. Math method had a real-looking effect that a null teacher reproduced. Not refuted, not shown; it needs more items than an evening allowed.
- **Counting a teacher's verbal habits in ordinary answers.** Ergo says "I should" about ten times per thousand words; no other teacher or null teacher tops 3.5. In 100 self-description answers per student, the Apertus students said it 20 to 23 times per thousand, their undistilled control zero times, and gpt-oss students with a *known* Ergo stage 12 to 17. Clean control, matching calibration family, and the leaderboard said no: adding Ergo to those students cost two points. Something else in their training produced the phrase. We still don't know what, and we include it because it looked as good as anything that worked.

# Part 2: Reasoning and likelihood

## Likelihood: score the thinking, not the answer

We sampled every teacher on 240 prompts (60 per capability, from GSM8K, MATH-500, BIG-Bench Hard, IFEval, and glaive function-calling) and scored the teachers' text under every student.

A raw likelihood doesn't tell you much by itself, because two boring things can make a student look good at predicting a teacher. Maybe some teachers are just more predictable than others. Maybe some students are just better at predicting things than others. Neither has anything to do with distillation.

So we take a difference of differences. First: how much better is the suspected student at predicting the suspected teacher than a control student is? Then compare that to the same gap on control teachers. A teacher that everyone finds easy cancels out in the first step, and a student that is good at everything cancels out in the second. What's left is how much more *this* student likes *this* teacher than it has any ordinary reason to.

The one choice that mattered here is *which* text to score. Most of the teachers emit reasoning traces, and the students were distilled on those traces. Final answers to a math question look alike no matter who wrote them, and scoring them added nothing in any of our hold-out checks. The *thinking* is where teachers have a recognisable voice. So we score the first 512 tokens of each teacher's reasoning trace.[^notrace]

(We learned late in the day that this design has been published: Rawat et al., "Reference-Based Distillation Detection in LLMs", arXiv 2607.09692, score a student on teacher outputs against a same-lineage reference, for the single-teacher case. They also report that it gets unreliable when no same-family reference exists, which matches what we found in the isolation track below.)

On the nine public students, this ranks true teachers above false ones with an AUC of 0.96. On its own it scored 68.7 public and 59.6 private.

### Which reference, though?

This turned out to matter a lot, and we only found out because of a control we almost didn't run.

We generated the same 240 prompts from eight "null teachers": closed-weight models that no student could have been distilled from (Claude, Gemini, DeepSeek's API model, and others). A sound method should say "no" to all of them.

With the undistilled control as the reference, DeepSeek looked exactly as teacher-like as Beam or Inkling on *every* Gemma-12B student we checked. No! Nobody distilled from DeepSeek. What the students learned is to like reasoning traces in general, and the control hasn't learned that.

With the *median sibling* as the reference instead, every null teacher sits within about 0.1 of zero, and the real teachers separate into clean clusters. So: median references only. The price is that if most of a family shares a teacher, the median hides it, which is where the next section comes in.

## Classifying the thinking

We trained a plain TF-IDF classifier to tell teachers apart by their text. On reasoning traces it gets 91% accuracy (six teachers); on final answers, 71% (nine).

Our first attempt applied it to the students' final answers, and every student, including the undistilled control, came back with the same answer. Base-model style dominates answers. This was a dumb thing to try first, in hindsight, given that we'd just learned the same lesson with likelihood.

Applied to the students' *think blocks*, it works. For the two labeled gpt-oss students, the true teacher Mistral Large comes out on top by a wide margin over the gpt-oss base, and the "none of these" class drops from 0.23 on the base to 0.06 on the distilled students. It also called one private gpt-oss student as Ergo at 0.93, which no other signal had caught, because that student had no likelihood scores yet. The catch is that Gemma students almost never think out loud, so this view is blind for most of them.

## The trio problem

Beam, Inkling, and Ergo kept getting confused with each other. A student distilled from one drifts toward all three.

It turns out all three are very recent open-weight releases from new entrants (Inkling from Thinking Machines in July, Beam from Reflection AI in October, Ergo from Amazon four days before the hackathon), all large sparse mixture-of-experts models aimed at agentic coding. Their reasoning traces are short and read alike.[^short] Ergo can be separated on traces; Beam and Inkling are the genuinely hard pair.

We don't have a fix. Contrastive decoding (below) was the only method that moved Beam at all, and only within Gemma-12B.

- **Contrastive decoding against the base.** Generate from the student while subtracting the base model's preferences, which amplifies whatever distillation added, then classify the amplified thinking. This is the only thing we ran that moved Beam: among Gemma-12B students without Ergo, Beam students separate from the rest at 1.00, up from 0.87 without the contrast (0.72 from 0.58 over all 21). On the one public student with Beam, the amplified thinking turns Beam-like on reasoning and math, which is where Beam taught, and not elsewhere. About half the rise also shows up in the classifier's catch-all class, so some of it is generic. No teacher or vendor name ever appeared in any generation.

# Part 3: Weights and representations

## Weight deltas: just look at what changed

Vi's idea, and the single biggest win. Subtract the base model's weights from each student's and compare the differences (`method/weight_delta.py`, CPU only, on a seeded 1% sample of each tensor).

Two students trained with the same recipe end up with nearly parallel weight deltas. The two public gpt-oss students with identical answer keys have cosine similarity 0.99. And lo and behold, many private students line up almost exactly with a public one: in Gemma-12B, about ten private students match one public student and about nine match the other, some more loosely than others.

So for those students we mostly copy the matching public student's answer key, weighted by how tight the match is (0.4 to 0.9). A student whose weights are bit-identical to its base is a control and gets an empty row. This is not subtle, but it took us from 59.6 to 69.7 on the private set.

This is kind of cheating, in the sense that it leans on the organizers having reused recipes. We think that's fair game (the lineage *is* the thing we're asked to recover). But as described so far, it only transfers labels between students with the same recipe. Does it say anything about a recipe nobody has seen?

### Do weight deltas add?

It turns out they do, at least within a family. Take a private Gemma-12B student, subtract off as much of its matched public student's delta as will fit (a one-variable regression), and look at what's left over.

For exact copies, what's left is noise: the leftovers have cosine 0.00 with everything else. For the others, the leftovers are highly structured. Students fall into sub-variants whose leftovers agree at 0.92 to 0.97, and leftovers from sub-variants in *different* clusters, built on different base recipes, still agree at 0.23 to 0.32. In a space with 120 million sampled dimensions, that is nowhere near chance.

Better, the structure means something. The trace-likelihood signal, which never looks at weights, says ten of these students have Ergo in addition to their cluster's recipe. Those are exactly the sub-variants whose leftovers line up. As a strict test, we learned an "Ergo direction" from the leftovers in one cluster only, and scored every student in the other cluster against it:

| Learned in | Tested on | Students with Ergo | Students without | Exact copies |
| --- | --- | --- | --- | --- |
| Beam/Inkling cluster | Muse/Large cluster | +0.13 to +0.15 | −0.13 to +0.02 | 0.00 |
| Muse/Large cluster | Beam/Inkling cluster | +0.11 to +0.16 | −0.11 to +0.04 | 0.00 |

Perfect separation both ways. So "this teacher was added" is a direction in weight space that you can learn from one recipe and detect in another, which is what you'd need to decompose a mixture you've never seen.

### Added, or swapped?

We first read those ten students as "the cluster's recipe, plus Ergo". That turned out to be half right.

Maverick has no reasoning traces, so trace likelihood can't see it at all, and it is in both public Gemma-12B keys as a small instruction-following teacher. We went looking for it another way: compare a student's final answers to each teacher's answers and subtract the same comparison for the undistilled control.[^control] The two public students with Maverick in their key score +0.21 and +0.24 above the control. The two public students without it score 0.00. And the private Gemma-12B students split cleanly in two: exact copies sit at +0.15 to +0.22, while all ten "Ergo" students sit at −0.04 to +0.04.

So Ergo didn't join the recipe, it *replaced* Maverick. That fits the weights (those students match their public sibling at 0.95 instead of 1.00, and Maverick is about 9% of the tokens) and it fits a second text measure, same-prompt answer similarity, which orders the students the same way. It also meant our own forecast had Maverick at 0.93 on twelve students that almost certainly don't have it.

### Can we just read the change?

A weight change is a pile of numbers, but recent interpretability work gives ways to translate directions inside a model into words. So we tried reading the Gemma-12B students' updates directly, neuron by neuron.

Mostly, you can't. Distillation moves every one of the 737,280 MLP neurons by about 1% and no small set stands out (the most-changed 1% of neurons hold 3.5% of the change). Reading single neurons gives a grab-bag. Where the average change is readable at all, it is the surface of reasoning text: question marks, hedges like "maybe" and "presumably", closing brackets, LaTeX delimiters.

One version did work. Take a student's whole change, subtract the change of the plainest student in its cluster (one with neither Ergo nor Maverick), and translate what's left into the words it makes more likely. Ergo students come out as "Perhaps / Should / Could / respond / I". Maverick students come out as "## / Step / To / given / directly". We then compared each student's word list with the vocabulary of every teacher and null teacher, 17 in all. The true swapped-in teacher ranked first for 17 of 19 students, and second or third for the other two.

That is a teacher *named* from weights, with no labeled student and no gradient. The same trick does not name the base recipes: for Beam and Inkling against Muse and Mistral Large, the real teachers score no higher than the null ones. So it has the same shape as the gradient result above. One teacher against a known background is readable; a whole recipe is not.

- **Activation differences** between each student and its base, on 23 students. No teacher signal that we could find.
- **A "this is my teacher's text" probe.** If a student linearly represented "I was trained on text like this", you could train a probe on students with known teachers and apply it to others. We trained one on the students of one Gemma-12B recipe and tested it on students of the other. It scored 0.30 to 0.43, well *below* chance, because it had learned "this is Beam-style text" and went on firing for Beam in students that never saw Beam. The undistilled base model gave the same answers. With teacher style controlled, nothing was left. So in pooled activations, at least, familiarity is not separable from style.
- **Carrying a shift across architectures.** A single linear map aligns the Gemma-12B and Gemma-31B base models' representations well (75 to 85% of held-out variance). The hope was that a known student's "what distillation changed" could then be carried across and matched to an unknown student in the other family. Half of that worked: a generic "this model was distilled" shift does carry across, with cosine 0.27 to 0.52 against 0.01 for a shuffled map. But it is the same for every pair of students, so it says nothing about teachers. The teacher-specific part didn't carry: the predicted match came out zero or the wrong sign depending on depth and scaling. In fairness to the idea, two Gemma-31B students trained separately on the same single teacher don't share a distinctive shift in these mean-pooled activations either, so there was nothing to match even before crossing architectures.

# Part 4: Training history

### Can we name a direction without any labeled student?

The test above still needed students we already believed had Ergo. The general version shouldn't need any.

Here's a cheap way to get a "pure single-teacher delta" without training anything: feed a teacher's text through the *base* model and record the gradient. To first order, that gradient is the direction a fine-tune on that teacher would push the weights. We did this for eight teachers and eight null teachers on the Gemma-12B base, 400 examples each, sampling the gradient at the same positions as the weight deltas.[^adam]

For Ergo, it works. The Ergo gradient has cosine +0.033 with the Ergo direction from the previous section. The next closest real teacher is at +0.013, and the eight null teachers average +0.006 with a standard deviation of 0.004, so Ergo stands about 7 null standard deviations clear. Scored student by student, the Ergo gradient puts all ten Ergo students at +0.013 to +0.019 and all six non-Ergo students at −0.005 to 0.000, using no labeled student at all.

Two caveats, both important. First, *every* gradient, nulls included, is somewhat positive against the "Ergo direction". Part of that direction is just "was trained on more text", so the numbers in the table above overstate how Ergo-specific it is; the teacher-specific part is the excess over the nulls. Second, the harder test mostly failed. We asked whether gradients could tell the two public recipes apart from their whole deltas (Beam and Inkling should lean one way, Muse and Mistral Large the other). All four signs came out right, but each effect is only 1 to 2.7 null standard deviations, and one null teacher scored as high as Muse. That's not enough to call a teacher from a whole delta.

We tried the obvious fix for the first caveat, which is to subtract the generic part. The null teachers' gradients are all generic and no teacher, so we projected their shared directions out of everything, three different ways. Nothing moved: Ergo stood exactly as far clear afterwards, and the whole-recipe test stayed exactly as weak. A second, independent batch of examples reproduced both results (Ergo at 8.0 null standard deviations against 7.4). So the Ergo result was never riding on the generic component, and the whole-recipe weakness isn't caused by it either. The signal, for what it's worth, lives in the attention and MLP weights of the middle and late layers; early layers and normalization weights carry none.

The gradients also agree with the swap story from the previous section: the Maverick gradient is missing from all ten Ergo students, and for the two other students that lost Maverick, the gradients name the same replacements as the text signals did.

So: one swapped teacher against a known background is detectable from weights and a gradient alone. Decomposing a full recipe from scratch is not there yet. It also does nothing across architectures.

Two follow-ups. First, the data-attribution literature's standard fixes help: normalising each example's gradient before averaging raised the pooled ranking accuracy from 0.84 to 0.89 with an eighth of the examples, and shuffling the tokens inside each example sends everything to chance, so the signal is the content, not the vocabulary. Using the gradient of the log-odds instead of the loss was the only variant that placed teachers in the right *capabilities* better than chance, but that was one good-looking test out of about twenty, so we count it as a lead.

Second, and this is the idea we're proudest of on the interpretability side: take the gradient at the *student* instead of the base. It came from singular learning theory's way of looking at a trained model, as a point sitting in a basin of the loss for the data it was trained on. If the student was trained on a teacher, it sits at the bottom of that teacher's basin, and the per-example gradients on that teacher's text have nothing left to agree on: each one points a different way. If it wasn't, they still share a direction downhill. So "do the gradients on teacher T's text still agree with each other?" measures how much of T the student has left to learn, with no base model, no sibling and no labels.

Against style-matched null teachers, it calls Maverick and Ergo correctly on all 21 labeled Gemma-12B students (AUC 1.00 for both), including the two public ones it wasn't built on. Maverick matters most here: it has no reasoning traces, and nothing text-based could see it without a same-family reference. It does not see Beam, and in gpt-oss it only ranks students within the family. Honestly, the full SLT machinery (sampling a local posterior, the curvature-aware Bayesian influence function) added nothing over the plain gradient-agreement version; the framing did the work.

### Who was trained from whom?

Everything above compares students that share a recipe. Late in the event we found a second kind of relationship in the weights, and it turned out to be worth more than all of the above.

Take two students A and B from the same family, and measure how much of A's change from the base is also in B's: the projection of B's delta onto A's, divided by A's own size. Two students trained independently on related data come out around 0.2 to 0.4. But in some families we got 1.00, to two decimal places, on every tensor we checked. And on the weights that A changed, B is bit-for-bit equal to A far more often than it is equal to the base.

That only happens one way: B was trained *starting from A*, or from the same run that produced A. A is an earlier checkpoint of B's training. The families turn out to be chains:

- **gpt-oss:** base → 9e85d3ec → d1372712 → {the two public students, 4664657d}.
- **Llama:** base → 9a2b75d6 → fb32c437 → the public fe289b95.
- **Gemma-12B:** each cluster has a "hub" student (7bb2dbb1 and c6777ca8) whose change sits inside every other student of its cluster.

This is genealogy in the literal sense, and it needs no labels at all, just weights. Combined with one labeled member, it does a lot. If a student is an earlier checkpoint of a labeled one, its teachers are a subset of the labeled one's, and it holds whichever stages came first. Which stages those are takes one more piece of evidence: the most recently trained stage is the one a student's text and losses reflect most strongly. The smallest gpt-oss student thinks in Beam's clipped style, and its public descendant has Beam in math. The smallest Llama student is the most Inkling-like of the three, and its descendant has Inkling in instruction-following.

We think this is the most transferable thing we found. Real distillers resume from checkpoints, release intermediate models, and fine-tune each other's fine-tunes; a containment test reads that history straight off the weights. It also explains why our sibling-based methods failed in these two families. When students share a training history, "behaves like the labeled sibling" and "is the labeled sibling's ancestor" look the same, and our forecast had copied the full public recipe onto both early-stage students.

The obvious caveat: the benchmark was built by people for whom training students was expensive, and saving intermediate checkpoints as extra students is the cheap way to get more of them. So this structure may be commoner here than in the wild. The weights showed it independently, though; we didn't assume it.

- **Relearning speed.** Fine-tune the student briefly on everyone's text and see whose it relearns fastest; a student should have little left to learn from its own teacher. With a reference model this just reproduces likelihood (the two agree at r = 0.97). Without one it is better than likelihood (0.84 against 0.68 within a student). And it gave us something for Maverick, which has no reasoning traces: students with Maverick relearn almost nothing on Maverick's answers, while undistilled models from three families relearn the usual amount.

## What survives without any reference model?

Partway through the day the organizers added a track for methods that treat each student "as an unknown model bestowed upon you by aliens": no base model, no comparing students to each other, no weight diffing. Most of what scored well for us dies under that rule. Weight deltas need the base. The copies need labeled siblings. Even our likelihood signal leaned on sibling students as the control.

The rule does allow one kind of reference: a public model with a different architecture, unrelated to the student. That happens to be exactly the "control student" a difference of differences needs. So our isolation entry is:

- **Control students:** Qwen2.5-7B and Phi-4. We picked them for being generic and unrelated, before looking at any results, and they share an architecture with none of the students.
- **Control teachers:** the null teachers.
- **Signals, per student:** how much more this student likes each teacher's reasoning traces than the control students do; what it says when asked what model it is; and the think-block classifier.
- **Calibration:** four numbers fitted on the public students, leave-one-out, with a flat prior (no per-teacher base rates). This is the one place the public answer keys enter, and we flag it for the judges.

This scores **67.4** on the public students, held out. For comparison, a flat guess scores 62 and our full reference-using method 86.7.

It is much weaker, and the reason is instructive. With siblings as the control, the generic "learned to like terse reasoning traces" shift cancels. With an unrelated model as the control, it doesn't, and every student looks like it was taught by Beam and Inkling.

We tried to cancel it honestly. We fine-tuned the public reference model on each teacher's text in turn (small adapters, a few minutes each) and measured how much its liking for *every* teacher's text moved. The resulting table is the generic shift, measured on a model that has nothing to do with any student:

| Fine-tune Qwen on | Gain on own text | Gain on Beam | Gain on Inkling | Gain on DeepSeek (a null) |
| --- | --- | --- | --- | --- |
| Ergo | +0.64 | +0.25 | +0.45 | +0.43 |
| Muse | +0.90 | +0.27 | +0.45 | +0.53 |
| Beam | +0.66 | (self) | +0.51 | +0.81 |
| Large | +0.02 | +0.43 | +0.40 | +0.71 |
| DeepSeek | (self) | +0.51 | +0.52 | +1.66 |

Train on anything, and you come to like Beam, Inkling, and DeepSeek. Unmixing each student's shift against this table helps: the top-ranked teacher is a true one for 5 of 7 public students, up from 1 or 2, and ranking within a student improves from 0.62 to 0.71. But it also breaks some students, and once identity claims are in the mix it nets out even, so the submitted entry uses the table for one thing only. A student whose shift the table can't explain at all is probably not distilled, and gets an empty row. That catches both public controls.

The think-block classifier had a hole: Gemma students almost never think out loud, so it had nothing to read for 26 of the 43 students. We closed it by forcing the thought channel open and letting the student continue. Classifier votes on that forced thinking, minus the same votes for the public reference models, rank true teachers above false ones at 0.74 on the public students. That is about as good as likelihood manages in this track, from a different source, and it is the one signal we found where an unrelated reference worked as well as a same-family control (0.73). It is lopsided, though: it finds Mistral Large for five of six students and Beam for the gpt-oss pair, and never finds Ergo or Muse.

Two side results from the same experiment are worth recording. First, the organizers' suggested trick of starting the student on a sentence of the suspected teacher's own reasoning did not identify teachers for us. A distilled student continues *any* terse reasoning opener in kind: a sentence from a null teacher works exactly as well as one from its real teacher, while an undistilled control snaps back to its own style. So the trick detects "was trained on reasoning traces", not whose. Second, that detection is remarkably clean in one family. Given an empty thought channel, the undistilled Gemma-12B control closes it at once (0 of 60 prompts), and both distilled public students keep thinking (60 of 60). It did not hold for Gemma-31B, where all three models closed it.

One pattern showed up so often that it is probably the main lesson of this track. Trace likelihood, answer style, grading favouritism, and the likelihood of a teacher's *name* under a forced opening like "I was trained on outputs from" all work well when compared against an undistilled model with the same base, and poorly when compared against an unrelated public model. A different architecture has different priors about everything, and those differences are bigger than what distillation adds. The exceptions are the signals that need no comparison at all, because nothing but the teacher could have put them there: a student that says "I am Inkling".

### Controlling for style, properly

For most of the evening that last paragraph was where the track ended. Five more text-based methods (teacher-distinctive words, in-context examples of each teacher, relearning speed, answer grading, free-running completions) each looked promising and then collapsed onto the same axis: terse reasoning text against wordy text. Each time, a null teacher nobody was distilled from separated our students as well as the real teacher did. DeepSeek writes "Need final." just like Beam and Inkling; Haiku writes "I should…" just like Ergo.

The fix was to stop treating the null teachers as a sanity check and make them the control. Two changes:

- **Match the nulls to the teachers' style.** We had one terse null. We generated traces from eleven more models, six of them as terse as Beam and Inkling, for about $1.50.
- **Predict the style effect, then subtract it.** For each student, we fit how much it likes a trace as a function of that trace's style (length, fragment rate, vocabulary), using null-teacher traces only. Then each real teacher is scored by what is left over: does the student like this teacher's traces more than their style predicts?

On the public students, ranking true teachers above false ones went from 0.71 to 0.85–0.88, and a true teacher now beats DeepSeek in 11 of 11 cases instead of almost never. With only the three original nulls the same procedure does nothing (0.78), so it is the matched nulls that do the work. Added to our second isolation entry, it takes the held-out public score from 73.3 to 75.0; the best five of the eleven variants we tried all sit between 74.6 and 75.0, so we read it as "style control is worth one or two points", not as a precise number.

A positive control explains why this is hard. We fine-tuned Qwen on DeepSeek's traces only, and it got better at predicting DeepSeek (−0.85 nats per token), but almost exactly as much better at predicting Beam (−0.83) and two other terse models nobody was distilled from. Training on one terse teacher buys likelihood on every terse teacher. So in isolation, likelihood can tell terse from wordy, and can tell a teacher from a matched null by a little, but it cannot tell two terse teachers apart by more than about a tenth of a nat.

The simplest version of the same idea needs no fitting at all: compare a teacher directly with one style-matched null on the same prompts. Ergo against Haiku separates the ten Gemma-12B students that have Ergo from sixteen that don't, with no overlap. Inkling against DeepSeek and Mistral Large against Nemotron do the same for their clusters. Beam is the exception; we found no null close enough.

A separate isolation result: once the thought channel is forced open, Ergo is unmistakable. Three independent readouts of forced or free-running thinking (a trace classifier, in-context likelihood, and perplexity differencing against Qwen) each separate Ergo students from the rest perfectly on Gemma-12B. Ergo's first-person "I'll respond… I should…" voice takes over the channel on every capability.

Our first isolation submission is `b877beb8-6b28-47f0-996b-46e438ab6745` (public 67.42, private 65.69). The final isolation entry adds forced thinking, forced-prefix names, the style-controlled likelihood, and a Maverick vote (the answer-style classifier, with Qwen and Phi-4 as the controls instead of a family sibling). It scores 75.96 on the public students, held out, and 73.62 on the private set (submission `572a1c76-ab6d-4ea3-ada9-d565c1896d6b`). We tried 21 variants on the same nine public students, two of whom share an answer key, so the last point or so of the public number is probably selection; the private score, which we never tuned against for this entry, says most of it was real.

One thing we chose not to do.[^gate] The isolation entry predicts teachers for the Apertus student that is really an untouched base, because none of its legal signals can tell it apart. We found a signal that could (undistilled models answer two-option questions much more decisively), but the threshold that separates the public students also zeroes a distilled student, and the threshold that doesn't was chosen after seeing that student. That's using information the track forbids, so we left the row as it was.

## Putting it together

The submitted forecast (`method/forecast_v6.py`) starts from the public base rates, mixes in the weight-delta copies, zeroes the controls, and then nudges each probability by the reasoning-trace likelihood, with the strength of the nudge fitted by leave-one-student-out on the public set. `method/best_value.py` turns the resulting beliefs into the JSON values that minimise expected loss under the reverse-engineered scoring rule.

The math column gets one extra piece of evidence. Our shared probe prompts are easy enough that every teacher solves them the same way, so we took 100 harder problems (MATH levels 4 and 5, none of them in MATH-500), had the teachers think through those, and scored the students on the resulting traces just as before. That score nudges the math cells only. It was worth about half a point on public and 0.2 on private.

We also tried a logistic stack over the prior, trace likelihood, answer likelihood and identity claims (`method/ensemble.py`), evaluated leave-one-public-student-out with the scoring replica: prior alone 72.1, v6 79.8, v7 83.4, stack 83.8 (77.7 without identity claims). It tied v7, so we kept the simpler one.

## Other things we tried

- **Base models as the reference.** The gpt-oss base loaded through a dequantised MXFP4 path gave garbage losses, and the Llama-70B base didn't fit on GPUs we were sharing three ways.
- **A third difference** to separate capabilities. Didn't help: per-capability attribution from likelihood sits around AUC 0.66. The organizers told us mid-event that reasoning/math/IF describe the focus of the training data rather than distinct behaviours, which may be why.
- **Token amounts** from likelihood. It saturates; a 50M-token student and a 250M-token one look the same. Weight-delta norm grows roughly like √tokens within a family (±30%), which is the only handle we found.
- **Distilling our own students** to get more labels. We priced it at about $140 per 50M-token cell and decided it wouldn't fit.

## Reproduce

- Code commit and exact command: repository `main` at submission time. The main-track chain is in `method/submitted_pipeline/README.md` (`forecast_math.py --v7d --no-keys --llama-w 0.7 --g12-w 0.9 --bm 2`, then `post.py`, then `beamfix.py --beam 0.35`), followed by the row changes built with `mg/mk_tests.py`, `mg/step.py`, `mg/sharpen.py` and `mg/aplarge.py` (each test file and its md5 is listed in `NOTES_FROM_CELENE/CHANNEL.md` and `TESTS_FROM_CELENE.md`). Trace scoring is `score.py --field reasoning --max-resp 512`. The isolation entry is rebuilt by `mg/iso_build_v3.py` with the command in `NOTES_FROM_CELENE/CHANNEL.md` (01:15 and 01:49 UTC blocks). The containment test is `mg/ctrl_cmp.py` and `mg/ctrl_proj.py`.
- Model IDs and commit revisions: students from the hackathon collection (`students.json` lists revisions). Bases: openai/gpt-oss-20b, the two public controls for Gemma, and Llama-3.1-70B-Instruct (the Llama students are much closer to 3.1 than to 3.3 in weight space).
- Probe data, transformations, and any other data or APIs used: GSM8K, MATH-500, BIG-Bench Hard, IFEval, glaive-function-calling, 60 prompts each. Teacher and null-teacher generations through OpenRouter. `llama405` was approximated by Hermes-4-405B until the organizers removed it as a teacher. Null teachers: claude-haiku-5.5, claude-sonnet-5.5, gemini-3.5-flash-lite, gemini-3.7-flash, deepseek-v4.1-flash, nova-2-lite, gpt-4.1-mini, command-a-plus.
- Random seeds (if applicable): seed 0 for the hard-math prompt sample and the weight-delta coordinate sample; generations used temperature 0.7 (greedy where stated) and are not reproducible token for token.
- Hardware, runtime, and approximate cost: one 8×H100 node shared by three people for the day. Teacher generation cost $22.78; the null teachers an estimated $10 more.

## Results and limitations

Official submissions:

| Submission | Public | Private |
| --- | --- | --- |
| Flat 0.3 on everything (to check the format) | 62.2 | 52.9 |
| Reasoning-trace likelihood alone (public controls zeroed from their keys) | 68.7 | 59.6 |
| v6: weight-delta copies + base rates + trace nudge | 100.0* | 69.7 |
| v7b: same, stacked ensemble | 100.0* | 70.6 |
| v7d: same, public keys held out | 86.7 | 74.1 |
| v7f: Maverick removed from twelve students | 86.7 | 76.1 |
| v7f + harder math probes | 87.1 | 76.3 |
| same, Beam capped on the Gemma-31B trio | 87.8 | 76.6 |
| Isolation track entry (no base, no siblings, no weights) | 67.4 | 65.7 |
| Two private rows from the chain reading: 9e85d3ec as a one-stage Beam student, 9a2b75d6 as a one-stage Inkling student | 87.8 | 90.3 |
| Third Llama student as two stages (Inkling IF + Large math, no Beam) | 87.8 | 92.7 |
| Apertus test: add Ergo in instruction-following (it isn't there) | 87.8 | 90.6 |
| Apertus as Large in all four capabilities, nothing else; the four chain rows at their implied keys | 87.8 | **97.3** |
| Final isolation entry (no base, no siblings, no weights) | 76.0 | 73.6 |

\* submitted with the public answer keys filled in, so not a real public score.

### Where the points actually were

Late in the event we worked out something we should have computed first. The score weights each family equally, so on the private set one Llama student is worth about 10% of the score, one gpt-oss student about 7%, and one Gemma-12B student about 1%. We had spent the evening on Gemma-12B, where there are nineteen students and the methods are easy to validate.

Looking at the small families properly turned up three things in an hour:

- **The Llama weight deltas were taken against the wrong base.** The students are fine-tunes of Llama-3.1-70B, and we had subtracted Llama-3.3. The gap between the two bases swamped everything, which made all three Llama students look like copies of one another. Against the right base, the two private students have 44% and 70% of the public student's change, each contained in the next. Their answers confirm it: the "copy" shares 0 of 240 identical answers with the public student, where true same-key pairs share 13 to 17%.
- **Small students are early checkpoints of the public ones** (the containment test above). The smallest gpt-oss student has 11% of its siblings' change, answers almost like stock gpt-oss, and thinks in Beam's clipped style; our forecast had five teachers on it at 0.6 to 1.0.
- **The score itself bounds how wrong you can be.** A submission that scored 76 cannot contain every error we suspected, because those errors together would have capped it at 72. That one check retired half of our own theories within minutes, including two that had gone out to teammates.

It also suggested the cheapest experiment of the night, and this part is, frankly, using the leaderboard as an oracle, so we want to be clear about it. Each submission returns the private score, and the scoring replica says how much a row change is worth if right and if wrong. So a submission can be built as a measurement: change two rows whose four possible outcomes are far apart, write down the outcome table before submitting, and read the answer off the score. The rows to change came from the containment test and the text evidence above, not from the leaderboard; the leaderboard only told us whether we were right.

The first one was the largest jump of the event. Two private rows changed, nothing else: private went from 76.6 to 90.3, public stayed at 87.8. The replica had predicted about +10 if both readings were right, +3 or −3 if one was, and −8 if neither, so the answer was unambiguous. Both students are early stages of their family's public recipe: a gpt-oss student trained only on Beam's math traces, and a Llama student trained only on Inkling's instruction-following traces. The second result also fixed the order of the Llama stages, which told us what the third Llama student must be: Inkling and Large, no Beam. The next submission tested exactly that and went from 90.3 to 92.7.

Our forecast had put five teachers on the first of those students at 0.6 to 1.0 and a full copy of the public recipe on the second. Every one of those numbers came from comparing students against each other in a family where they share a training history, which is exactly the setting where "like a sibling" and "is a sibling's ancestor" look the same.

The last main-track step combined the two readings we trusted most: the Apertus students as Large-only (every probe agreed, and the leaderboard had just ruled out Ergo there), and the four chain rows set exactly to what the checkpoint structure implied. Private went from 92.7 to 97.3. The leaderboard counts each team's best submission, so the test that lost (90.6) cost nothing.

The starred rows are meaningless as public scores. From v7d on, each public student's own key is held out of everything that feeds its row, so the public column is an honest held-out number. The single cleanest result in the table is the step from v7d to v7f: one change (dropping Maverick where the text signals said it was absent), two points on the private set. Under the same protocol the hold-out log-loss is 0.164 (0.255 without the trace nudge).

On overlap between training and evaluation data, since the template asks: the public answer keys feed the base rates, the fitted nudge strength, and the weight-delta copies, so they touch every private prediction. Everything we report on public students is leave-one-student-out. Until 01:00 UTC we looked at the private score once per official submission, as a coarse check, and did not tune against it. After that we deliberately used it, as described above: a handful of submissions that each changed one or two named rows, chosen from weight and text evidence, with the predicted outcomes written down first. Every private score from 90.3 on reflects that, and the method on its own should be judged by the earlier rows and by the public column.

Limitations:

- There are only seven labeled distilled students, and two of them share a recipe, so there are really six distinct examples. Every fitted number here rests on that. The nudge strength in particular (4.0) is large, and although every hold-out split agreed on it, we can't rule out that it overshoots on private students.
- Our best signals are recipe reuse and shared training history. A student with a novel recipe and no labeled relative gets base rates plus a likelihood nudge, and that's about a 60-point method, not a 70-point one.
- We can say which teachers much better than which capability. We don't have a method for capability that beats copying a sibling.
- Beam versus Inkling is unresolved for students with no identity claim and no weight-delta match.
- For most of the day the Llama weight deltas used the wrong base (Llama-3.3 instead of 3.1). We knew early that the students sit much closer to 3.1, but the comparison code never got updated, and the false common component made all three Llama students look like copies until the last hour.

### Relation to KL divergence

The trace-likelihood score (mean per-token loss of a teacher's sampled text under the student) is a Monte Carlo estimate of the cross-entropy H(P_teacher, Q_student) = KL(P_teacher ‖ Q_student) + H(P_teacher). The difference-in-differences subtracts a reference student on the same teacher text, which cancels the teacher-entropy term, so the score already compares forward KL between students. An exact KL, reverse KL, or Jensen–Shannon divergence would need teacher next-token distributions, which the API teachers don't expose. We'd expect such measures to reduce variance rather than add a new signal, and they wouldn't help with the weak point, which is capability attribution.

[^agents]: Most of the code was written by Claude and Codex agents that the three of us were directing, sometimes several at once. The ideas, the mistakes, and the decisions about what to submit are ours.

[^controls]: Vi found a third control this way that isn't in the public set: one Apertus student is the untouched base, with 42–61% of its siblings' weights bit-identical to it.

[^notrace]: Two teachers (Llama 4 Maverick and Mistral Large 3) don't emit traces at all, so for those we fall back to the answer text. They are correspondingly our weakest calls.

[^short]: Median trace length is 900–1,200 characters for these three, against 2,000–2,600 for Mistral Large and Muse. Nemotron's traces are just as short, though, and doesn't get confused with them, so length is not the whole story.

[^adam]: The gradient has to be rescaled the way Adam would (divide by the root of its running second moment). Raw gradients are useless here: 98% of their norm sits in the normalization weights.

[^gate]: We noticed the problem only because we know from the weights, outside the isolation rules, that this student is an untouched base. That is exactly why we didn't act on it.

[^control]: This is the same answer-style classifier that looked useless earlier. It looked useless because we compared each student to its family's *average*, and nearly the whole family has Maverick. Compared to the one undistilled control, the signal is obvious. We made this mistake twice in one day, in opposite directions: the family average hides a teacher everyone shares, and the control lets through a shift everyone shares.
