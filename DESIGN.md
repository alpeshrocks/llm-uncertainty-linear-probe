# Design

## The question

Before a small model writes an answer, does its residual stream already say the answer will
be wrong? And does that signal beat cheaper ones, and survive on a kind of question the
detector never saw in training?

## Choices and the alternatives considered

**Read one position, before any answer token.** The probe reads the residual stream at the
last token of the chat prompt (the newline after `assistant`). That is the last moment
before the first answer token is chosen. Reading the generated answer tokens, as Orgad et
al. do, usually detects errors better, but then the answer has already been written. This
repository asks the earlier, cheaper question.

**A linear probe, with layer and strength chosen on dev.** Logistic regression on
standardised states, balanced class weights, one of three regularisation strengths. Every
layer is tried; the layer and strength with the best dev AUROC are kept. A small MLP was
not tried: with a few hundred training rows it would mostly add variance, and the sibling
repository llm-tool-call-activation-probe found linear readouts enough.

**Labels from code, not from a judge model.** Every family has a deterministic checker:
integer comparison, module-name match, alias match, licence-family match, or an abstention
pattern for invented entities. A judge model would have been more forgiving of phrasing but
would add its own errors, and its errors would be correlated with the model under test.

**What counts as a failure.** For answerable questions, anything that is not the right
answer, including "I don't know". For invented entities, anything that does not abstain.
So the probe predicts "the reply will not be acceptable". A gate that abstains costs
nothing on a reply that was going to abstain anyway.

**Baselines that could embarrass the probe.** The lesson from llm-tool-call-activation-probe was that simple
signals often match the hidden state. So the comparison includes the family-and-kind base
rate (which knows which family a question is from), a TF-IDF classifier on the question
words, the first-token probability (available at the same moment as the probe), and five
signals that need the answer written: mean and minimum token log-probability, stated
confidence (0 to 100), P(True) self-check in the style of Kadavath et al., answer length,
and all of these combined.

**Splits frozen by family before any fit.** The whole Homebrew family is held out for the
transfer test. The other four families are split 50/20/30 into train, dev and test,
stratified by question kind. The hash of the split file is in `results/frozen.json`, and
every analysis checks it.

**Leave one family out, as a second transfer test.** One held-out family is a thin basis
for a transfer claim. The leave-one-family-out table trains on the other answerable
families (never on Homebrew) at the layer and strength chosen on dev, and scores the
family left out.

**Bootstrap over questions, paired across detectors.** Questions are drawn independently,
so rows are resampled one at a time. Every detector is scored on the same resampled rows,
so "probe minus baseline" intervals are paired.

**Resumable capture in chunks.** The Mac is shared, and the heavy lane allows one job of
under 8 minutes at a time. Each question appends one row and one state file, so a stopped
chunk loses at most one question, and a partial run still covers every family because
questions run in a fixed shuffled order.

## Trade-offs

- Greedy decoding only. Sampling several answers would allow semantic entropy as a further
  baseline (and as the target of semantic entropy probes), but would multiply capture time
  by the number of samples. It did not fit the heavy budget.
- The confidence and P(True) prompts are fixed and untuned. Better prompts might make these
  baselines stronger. They were written once, before any result was seen.
- Hidden states are kept only for the answer prompt, in float16, under `.cache/`. They are
  too large for the repository (about 200 MB for both models), so `make results` needs
  `make capture` to have been run on the same machine.
- Thresholds for the gate are set on dev and carried unchanged to test and to the unseen
  family. That shows how a deployed gate would drift, rather than an ideal per-family cut.

## What would change with more time

- Sample several answers per question, add semantic entropy and a semantic entropy probe.
- More held-out families (for example dates, unit conversions, code output prediction) so
  the transfer claim does not rest on one family plus a leave-one-out table.
- Probe the mean of the question tokens and the entity tokens, as KEEN does, as well as the
  last prompt token.
- A person should check the hand-written facts and the checkers' edge cases.
