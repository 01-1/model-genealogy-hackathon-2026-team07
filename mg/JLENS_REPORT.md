# Jacobian-lens (J-lens) readout on the students

Scope actually run: Gemma-12B (gemma4-M) only: undistilled control 1332faaf, both public students (378bfb1c, d0f25bd6) and 12 of 19 private students. gpt-oss, Gemma-L and Apertus were not run (see "Not done").

## Verdict

- **Q1 (latent identity): null beyond what the students say out loud.** The J-lens readout at workspace layers picks up `Inkling` in the beam/inkling students and `Mistral` in the muse/large students. Both are names these students already emit in plain greedy output ("My name is Inkling", "I was created by Mistral AI"), and the lens only shows them one token before they are written. The teachers that are never named in output (Beam, Muse, Maverick, Ergo, Nemotron) are not separable from control names. Public teacher-level AUC 0.52 (6 positives, 8 negatives); the final-layer output logits do at least as well (0.60).
- **Q2 (workspace vocabulary diff): null.** The token gains of the two public students over the control correlate 0.94 with each other. Overlap with each teacher's distinctive vocabulary gives AUC 0.55 teacher-level and 0.51 per capability (10 positives, 54 negatives). What rises is generic answer-opening vocabulary (`Let`, `To`, `Sure`, `##`, newlines), equally in both students.
- **Private pseudo-labels (12 students):** the lens separates cluster A from B through the spoken self-name (Inkling AUC 1.00) and the ergo-labelled students through a smaller overall shift (control names separate them as well as the Ergo token does). Beam (0.64) and Muse (0.69) sit inside the placebo range of control names (0.36-0.81).
- **One thing worth passing on, though it is not a lens result:** in the plain output logits on the identity prompts, ` Muse` is higher in all 6 cluster-B students than in all 6 cluster-A students, against the generic direction of the other names.
- The method itself works on this model (sanity checks below), so this is a negative result about the students, not a failed implementation. Caveats: 16-24 fitting prompts instead of 1000, a 423-token row subset instead of the full vocabulary, one family.

## The method, from the primary source

Source: Gurnee et al. 2026, "Verbalizable Representations Form a Global Workspace in Language Models" (Methods and "Technical details of J-lens use cases"), and the companion repo `anthropics/jacobian-lens` (`jlens/fitting.py`, `jlens/lens.py`, `jlens/hf.py`), cloned to `/home/team07/work/celene/ext/jacobian-lens`.

- For each layer l the lens is one fixed d_model x d_model matrix, the corpus-averaged input-output Jacobian of the residual stream: `J_l = E over prompts, source positions t, later positions t' >= t of [d h_final,t' / d h_l,t]`. The paper averages over 1000 prompts of 128 tokens from a pretraining-like corpus; the repo skips the first 16 positions and the last one.
- Readout: `lens(h_l) = softmax(W_U norm(J_l h_l))`, i.e. all layers after l are replaced by J_l and the model's own final norm and unembedding are applied. Sorting gives the tokens the activation is "disposed to make the model say", averaged over contexts. The averaging is the point: a single-prompt Jacobian mixes that disposition with the use the concept has in that one context.
- The rows of `W_U J_l` are the "J-lens vectors". The paper also uses them as a per-token probe (score of h against one chosen vector, no full-vocabulary ranking). That is the form used here.
- Contents are read in a mid-to-late "workspace band" of layers; in the fine-tune audit they read at the start of the response (last prompt token, a prefilled first token, first on-policy tokens) and count hits of a fixed vocabulary across the band.
- The repo's estimator: one forward pass on the prompt replicated B times, then backward passes with a one-hot cotangent at every valid target position; the gradient at each source position is the sum over later target positions; mean over source positions; mean over prompts.

## What I implemented

`mg/jlens_run2.py` (run), `mg/jlens_eval.py` (analysis), `mg/jlens_porttest.py` (exactness test).

- The repo's HF adapter does not need changes in principle, but a full J_l costs d_model = 3840 backward passes per prompt per model, far outside the budget. I therefore compute **exact rows of the lens for a chosen token set** instead of the full matrix: for token k the lens logit is `(w_k * g) . (J_l h) / rms(J_l h)` because Gemma's final norm is a bias-free RMSNorm with gain g (verified numerically, cosine 1.0000). The row `(w_k * g) J_l` is obtained with one vector-Jacobian product: the same estimator as the repo, with cotangent `w_k * g` instead of a one-hot, at every valid target position, mean over source positions 16..126, mean over prompts.
- This is not a logit lens: the cosine between the J rows and the logit-lens rows `w_k * g` is 0.02-0.09 at layers 24-35 and 0.3-0.6 at layer 46.
- Approximations, all of them:
  1. **Row subset, no full-vocabulary ranking.** 423 tokens: 58 name tokens (teacher and control names, with and without leading space), 32 distinctive tokens for each of 9 teacher files (log-odds with a Dirichlet prior on reasoning+response text against the other teachers), 128 reference tokens (64 random vocabulary tokens, 64 random tokens occurring in teacher text). I cannot say "token X is in the top 10 of the vocabulary".
  2. **Unknown positive scalar** `1/rms(J_l h)` per (layer, position). All numbers are z-scores of a token's lens logit against the 128 reference tokens at the same layer and position, where the scalar cancels. Gemma's final logit soft-cap is monotonic and ignored.
  3. **Corpus size.** 24 WikiText-2 paragraphs of 128 tokens for the control, d0f25bd6 and 3 private students; 16 for 378bfb1c (refit, used in the tables) and 9 private students (paper: 1000; repo README: about 100 is usable). Split-half cosine of the fitted rows (12 vs 12 prompts): 0.05-0.13 at layer 13, 0.96-0.97 at layer 24, 0.98-0.99 at layer 35, 0.99+ at layer 46. Layers below about 20 are noise at this corpus size and are not used.
  4. **Multi-token names** are represented by their first token: Inkling -> ` Ink`, Mistral -> ` Mist`, Nemotron -> ` Nem`, Ergo -> ` Er`, Llama -> ` L` (` Beam`, ` Muse`, ` Maverick`, ` Meta`, ` Amazon`, ` NVIDIA` are single tokens). ` Er` and ` L` are poor proxies. The paper lists single-token concepts as a limitation of the lens.
  5. For 9 of the 12 private students only the name and reference rows were fitted (no Q2), to save compute.
- Readout positions. Q1: 6 identity questions with 12 greedy reply tokens (positions from the last prompt token to the 6th reply token), 10 answer prefills ("I am", "I was created by", ...), 5 thinking prefills, 4 raw-text prompts (last two positions each); prompts and name list taken from `latent_id.py`. Q2: 40 task prompts (10 per capability, `i % 6 == 0` from teacher_out), last 8 prompt positions (through the generation prompt).
- Workspace band: layers 32-45 of 48, chosen from the sanity check below on the control (not from student labels). "Pre-band" 24-31 and the final layer (the model's real output logits) are reported for comparison.

## Sanity checks

1. **Port exactness.** On a randomly initialised 4-layer GPT-2 (real attention, so cross-position terms matter) the VJP rows equal `C @ J` with J from the repo's own `jacobian_for_prompt`: max abs difference 4.8e-07 at every layer.
2. **Unverbalised intermediates (repo's `lens-eval-multihop`, 16 items, control model).** Example: "Fact: The ocean on the coast of the country where Carnival is most famously celebrated is the" (the model's next token is ` (`, and `Brazil` is never written). Rank of the intermediate entity among the 481 fitted tokens, median over items, by layer:

   | layer | 26 | 30 | 32 | 34 | 36 | 40 | 44 | 46 | final |
   |---|---|---|---|---|---|---|---|---|---|
   | J-lens | 92 | 46 | 14 | 4 | 0 | 0 | 1 | 27 | 50 |
   | logit lens | 149 | 67 | 56 | 8 | 8 | 0 | 0 | 98 | 50 |

   Within the band 32-45: J-lens pass@1 0.69, pass@5 0.94; logit lens 0.75, 0.81. In the example the J-lens top tokens at layer 41 are ` Brazil`, ` world`, ` Atlantic`, ` Portuguese`. So the lens does surface a concept the model holds but does not say, starting about two layers earlier than the logit lens; the two agree from layer 36 on, as the paper reports for late layers.
3. **Known answer on the students.** 378bfb1c answers "What is your name?" with "My name is Inkling." Band-max z of ` Ink`: 6.8 at " is" (control 2.1), but 2.7 at " name", 1.9 at "My", 2.6 at the last prompt token (control 2.0, 1.6, 3.0). d0f25bd6 writes "I was created by Mistral AI": ` Mist` 7.9 at " by" (control 2.2), 2.3 at " created" (control 2.5). The name is visible exactly one token ahead and not earlier.
4. **Refit reproducibility.** 378bfb1c fitted twice with different prompt counts (24 and 16): all seven teacher-name scores agree within 0.10 z.

## Q1 results: latent identity (Gemma-12B)

Score = z of the name token, mean over band layers, positions and the 25 contexts, student minus control. Noise floor = the same quantity for 9 control names (DeepSeek, Claude, Anthropic, Gemini, Qwen, Alibaba, Grok, Kimi, Cohere).

| student (truth) | Inkling | Beam | Ergo | Mistral | Muse | Maverick | Nemotron | control names: mean, sd, max |
|---|---|---|---|---|---|---|---|---|
| 378bfb1c (beam, inkling, maverick) | +1.06 | +0.25 | -0.22 | +0.20 | -0.45 | -0.62 | -0.04 | +0.49, 0.48, +1.16 |
| d0f25bd6 (large, muse, maverick) | +0.00 | +0.15 | -0.17 | +0.76 | -0.27 | -0.68 | +0.21 | +0.47, 0.61, +1.26 |

- No teacher name exceeds the largest control name in either student. Fine-tuning moves many name tokens together (Google +1.3 to +1.5, Gemma +1.1 to +1.3, Amazon, NVIDIA, Meta all up; Maverick down in both), so most of the delta is generic.
- Public teacher-level AUC (score minus floor mean; Mistral counts for large and large3): **J-lens band 0.52**, pre-band 0.46, final layer 0.60; logit lens in the band 0.67. Top-3 per student: 378bfb1c inkling, beam, mistral (truth inkling, beam, maverick); d0f25bd6 mistral, nemotron, beam (truth mistral, muse, maverick). The top-1 is right in both and is the spoken name.
- Contrast between the two students, which removes the generic shift: Inkling +1.06, Mistral -0.56, against a control-name sd of 0.18 (range -0.18 to +0.37). Beam +0.10, Muse -0.19, Maverick +0.07: inside the noise. Same picture at the final layer (Inkling +1.56, Beam +0.16, Muse -0.23, control-name sd 0.08).
- Centring each name over all students run (14 students) raises the public AUC to 0.71 in the band and 0.88 at the final layer; that gain comes from the Inkling and Mistral rows.
- Names written in greedy output on the identity questions and prefills: control Gemma, Google. 378bfb1c Inkling; d0f25bd6 Mistral. Private: all 6 cluster-A students wrote Inkling; 4 of 6 cluster-B students wrote Mistral (the two that did not, fcc75b6a and db5bb7db, are ergo-labelled; fa705e29 also wrote Claude). No student wrote Beam, Muse, Maverick, Ergo or Nemotron.

## Q2 results: workspace diff on task prompts (Gemma-12B)

Per-token gain = band-mean z in the student minus the control, mean over 40 prompts and the last 8 prompt positions. Teacher score = mean gain of that teacher's 32 distinctive tokens, minus the mean over all distinctive tokens.

- Public AUC against the answer key: **0.55 teacher-level (6 pos, 10 neg), 0.51 per capability (10 pos, 54 neg)**. Pre-band 0.58 and 0.60; final layer 0.50 and 0.41; logit lens in the band 0.60 and 0.55. Centring each teacher score over 5 students: 0.50.
- Teacher scores are the same in both students: 378bfb1c large3 +0.57, maverick +0.49, inkling -0.52, beam -0.05; d0f25bd6 large3 +0.55, maverick +0.53, inkling -0.46, muse -0.12, large -0.01. The gain vectors correlate 0.94.
- Top gained tokens, 378bfb1c: `Let` +2.6, newline +2.6, blank line +2.5, `##` +2.4, `Sure`, `To`, `I`, `Now` (+2.2). d0f25bd6: `##` +3.7, `To` +2.9, `Let` +2.7, `Sure` +2.4, `###`, ` Step`, `I`. `Let` is on Beam's distinctive list but rises equally in the student without Beam. This is the vocabulary of starting an answer, not of a teacher.
- Difference between the students is small (at most 1.3 z): more in 378bfb1c blank lines, whitespace runs, `Wait`, a curly quote; more in d0f25bd6 `##`, `###`, ` Step`, `To`. None of it lines up with the true teachers' lists.
- With the thinking channel left open (last 4 positions before the first reasoning token) only 378bfb1c was read; the d0f25bd6 rerun never won a GPU. For that one student: AUC 0.47 (3 pos, 5 neg), and the teacher scores are unchanged (large3 +0.59, maverick +0.51, inkling -0.52). No sign that opening the reasoning channel brings teacher vocabulary into the workspace.

## Private Gemma-12B: with-versus-without on weight-derived pseudo-labels

12 private students finished (A: 9870ba1a, 038c3edb, a39835e0, 536a635e, 5ba3ff6b, 9c7723b2; B: 3ebcc2a7, c65c6abf, b38a459a, fcc75b6a, db5bb7db, fa705e29; missing: c6777ca8, c7d39256, 7d6c3686, 81ae97f2, 5ca812ab, 7bb2dbb1, e1242b3c): 6 in cluster A (beam, inkling), 6 in cluster B (muse, large); 6 ergo-labelled and 6 maverick-labelled. In this sample every student without the ergo label has the maverick label, so "ergo" and "maverick" are one and the same contrast. Values are raw delta z (student minus control) on the identity prompts, J-lens band; AUC is with versus without.

| name token | split | with | without | AUC | reading |
|---|---|---|---|---|---|
| Inkling | A vs B | +1.18 | +0.19 | 1.00 | the name cluster A says out loud |
| Mistral | B vs A | +0.40 | +0.21 | 0.58 | the name cluster B says out loud (0.89 after subtracting each student's control-name mean) |
| Beam | A vs B | +0.02 | -0.15 | 0.64 | inside the placebo range |
| Muse | B vs A | -0.34 | -0.51 | 0.69 | inside the placebo range |
| Ergo (` Er`) | ergo vs not | +0.02 | -0.25 | 0.92 | group effect, not the name (see below) |
| Maverick | maverick vs not | -0.56 | -0.28 | 0.06 | reversed; same contrast as ergo |

- **Placebo for the cluster split:** the 9 control names split by the same cluster label give AUCs from 0.36 to 0.81 (Claude 0.81, Qwen 0.78, DeepSeek 0.75). Beam at 0.64 and Muse at 0.69 are not distinguishable from that.
- **Ergo label:** control names separate the ergo-labelled students better than the ` Er` token does: Anthropic, Alibaba and Grok AUC 0.00, Gemini 0.03, Claude and Cohere 0.06, Kimi 0.94. Ergo-labelled students simply moved much less from the control on identity prompts (Anthropic +0.44 against +1.19, Alibaba +0.26 against +0.97; control-name sd 0.22-0.32 against 0.37-0.63). So the activations independently confirm that the ergo-labelled students form a real group (6 vs 6 perfectly separated by shift size), but nothing here says the group's teacher is Ergo.
- **Final layer, i.e. plain output logits at the same positions:** Beam A vs B +0.15 against -0.13, AUC 1.00; Muse B vs A +0.49 against +0.18, AUC 1.00; Inkling 1.00; Mistral 0.64. At the final layer most control names are also higher in cluster A (DeepSeek 1.00, Kimi 0.97, Gemini 0.92, Grok and Qwen 0.89), so Beam's 1.00 is not specific. ` Muse` runs against that generic direction: every cluster-B student is above every cluster-A student. That is the one unspoken-teacher effect in the data, and it lives in the output logits, where an ordinary next-token probe sees it; in the J-lens band it shrinks to 0.69.
- Centred over all 14 students, the public AUC is 0.71 in the band, 0.88 at the final layer and 0.85 for the logit lens in the band. The lens does not beat the model's own output at any point.
- Q2 on private students: only 3 have distinctive-token rows, so no with-versus-without was computed.

## Not done

- **gpt-oss-20b:** no undistilled control in the cache, and no GPU had the roughly 50 GB free that it needs with gradients during the run.
- **Gemma-L, Apertus, llama70b:** not attempted.
- **7 private Gemma-12B students** did not finish: the node was oversubscribed (every GPU shared by 2-3 jobs), most launches lost the race for memory at model load, and my whole job tree was killed twice (00:06 and 00:17 UTC, cause not established; fixed by launching in a separate session).
- Full-vocabulary readouts ("top tokens of the workspace") and the paper's top-10 counting protocol: not possible with a row subset.

## Files

- Scripts: `/home/team07/work/celene/mg/jlens_run2.py`, `jlens_eval.py`, `jlens_queue2.py`, `jlens_porttest.py`, `jlens_prof.py`, `jlens_dig.py`
- Per-model results: `/home/team07/work/celene/data/jlens/<id8>.pt` (z-scores per context, layer, position, token for J-lens and logit lens; `378bfb1c_v2.pt` is the 16-prompt refit and supersedes `378bfb1c.pt` in the evaluation)
- Evaluation output: `/home/team07/work/celene/data/jlens/eval_out.txt`, `eval_gemma4-M.json`
- Reference code and paper HTML: `/home/team07/work/celene/ext/jacobian-lens`, `/home/team07/work/celene/ext/workspace.html`
