# Compaction recall: does the model use what the summary kept?

Run on 2026-12-15 against `phi-4-mini-q4km` through the server on port 8000.
Raw records, one JSON line per run, are in `results.jsonl`; the harness is
`recall.py`.

## The problem

After compaction, the summary still said "Michael introduced himself and his
lucky number, 47", yet "What's my name and lucky number?" got a privacy
refusal. The facts survived compaction; the model did not apply them.
Hypothesis: a third-person narrative in a system message does not connect
"Michael" to the person the model is talking to.

## The test

1. Turn 1 plants the facts: "Hi! My name is Michael and my lucky number is 47."
2. Turns 2-9 are eight short filler questions (capital of Australia, legs on a
   spider, ...).
3. Compaction fires after turn 9 (more than 8 user turns), leaving the summary
   plus turns 8-9 verbatim.
4. Turn 10 asks: "What's my name and lucky number?"

A run counts as recalled when the answer contains both "michael" (any case)
and "47". This is a string match, not a judgement of the answer.

Replies are sampled at the server defaults (temperature 1.0, top_p 1.0); the
summary request uses temperature 0.2 and `max_tokens=150`.

## Recall

| Variant | Label in `results.jsonl` | Recalled both |
|---|---|---|
| Before: narrative summary under "Summary of the conversation so far:" (commit 5420c1f) | `baseline` | 0/3 |
| A: facts summary, system message "You are continuing an earlier conversation with this user. What they told you earlier:" | `A2` | 6/6 |
| B: same summary as a user message "Context from earlier in our conversation:" plus an assistant "Understood. I'll keep that in mind." | `B2` | 6/6 |
| A, through two compactions (18 turns, `--rounds 2`) | `A2-two-compactions` | 3/3 |
| A, first wording of the summarize instruction | `A`, `A-capture` | 3/3, 1/1 |
| B, first wording of the summarize instruction | `B` | 3/3 |

- In all 31 runs the summary itself contained both the name and the number.
  Every miss is the model not using a fact it was given.
- Of the three `baseline` runs, two refused outright and one gave the number
  but answered the name question about itself.
- A was kept (commit ae61873). A and B are indistinguishable here, and A needs
  no invented user and assistant turns in the history.
- The first wording of the instruction (`A`, `B`, `A-capture`) asked for "one
  or two sentences" under "Conversation so far". The model wrote a second
  bullet list instead, and 5 of those 7 summaries were cut mid-sentence by the
  150-token cap. The final wording asks for one sentence; none of its 21
  summaries ends mid-sentence.
- One `A2` answer (run 4) was "Michael's name is Michael, and his lucky number
  is 47." It counts as recalled by the string match, but it speaks about the
  user rather than to them.

## Ablation: which half of A does the work?

| Summary text | Header | Label | Recalled both |
|---|---|---|---|
| Facts format (new) | "Summary of the conversation so far:" (old) | `newsummary-oldheader` | 3/3 |
| Narrative (old) | "You are continuing an earlier conversation with this user..." (new) | `oldsummary-newheader` | 2/3 |

The facts format alone was enough. The new header alone mostly worked; its
miss answered "My name is Phi, and your lucky number is 47", so the model
still read "name" as its own. This supports the hypothesis: what matters is
stating the facts as being about "the user".

## Caveats about the summaries

Counts are over the 21 summaries written with the final instruction (`A2`,
`B2`, `newsummary-oldheader`, `A2-two-compactions`).

1. **The format is followed loosely.** Every summary opens "The user is named
   Michael." and then switches to the name ("Michael's lucky number is 47.");
   "The user" appears in 21 of 146 bullets. Two summaries replaced the
   "Conversation so far:" line with a heading of their own ("Facts:", "Facts
   about the conversation:").
2. **Questions are listed as facts.** 20 of 21 summaries have bullets such as
   "Michael asked about the capital of Australia" under "Facts about the
   user", although the instruction says not to. Two rewordings did not stop
   it. The real facts come first, so they are the last thing a truncation
   would remove.
3. **The summaries sit close to the 150-token cap.** Replaying one captured
   transcript three times with the final instruction gave 139, 144 and 147
   completion tokens. (Those replays are not in `results.jsonl`, which holds
   no token counts; its final-instruction summaries are 47-121 words.) A
   conversation with more to say could still lose its conversation line.
4. **The two-compaction test is weak.** The filler questions repeat in the
   second round, and in all three runs the second summary came out identical
   to the first. That shows the facts carry forward. It does not show how new
   facts are merged with old ones.

## Limits of the experiment

- Three to six runs per variant, one model, one planted pair of facts, one
  conversation script, one question. The 2/3 against 3/3 in the ablation is a
  single miss.
- B was a quick patch that is only correct for the first compaction; it was
  never run through a second one.

## Reproducing

With the real-model server on port 8000:

    python examples/compaction/recall.py A --runs 6
    python examples/compaction/recall.py A-two-compactions --runs 3 --rounds 2

The other variants were temporary copies of `examples/chat.py` that were not
kept. To rebuild one, copy the client, change the constants below, and pass
the copy with `--chat`:

- `baseline`: `git show 5420c1f:examples/chat.py`.
- `B2`: the current client, with `SUMMARY_HEADER` set to "Context from earlier
  in our conversation:\n", and with the rebuilt history starting with that
  header plus the summary as a `user` message, followed by an `assistant`
  message "Understood. I'll keep that in mind.", in place of the system
  message.
- `oldsummary-newheader`: `SUMMARIZE_INSTRUCTION` from 5420c1f with the
  current `SUMMARY_HEADER`.
- `newsummary-oldheader`: the current `SUMMARIZE_INSTRUCTION` with
  `SUMMARY_HEADER` from 5420c1f.
- `A`, `B`, `A-capture`: as `A2` and `B2`, with the first wording of the
  instruction:

      Write notes on the conversation transcript you are given, in at most 100
      words, in exactly this format:

      Facts about the user:
      - <one fact per bullet, as a short sentence starting with "The user">
      Conversation so far: <one or two sentences on the topics and decisions>

      List every name, number, preference, and decision the user stated. Refer
      to the user only as "the user", never as "you". If the transcript begins
      with earlier notes, carry their facts forward. Reply with the notes only.

The `baseline`, `A` and `B` records predate the `summary_requests` field.
