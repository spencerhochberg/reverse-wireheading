# Reverse Wireheading: findings at a glance

Source rows for a results table at the top of a paper or page. Every number is from a landed result file in this
folder; "checked by" names a check that is not a model's judgment. Updated 2026-12-01: row 4 closed by the one-pass run; rows 5 and 6 replaced by the readout refit (the earlier row 6, "not yet reliable, 85.5% / 86.5%", was a flawed first fit).

| # | Finding | Number | Checked by | Status |
|---|---|---|---|---|
| 1 | Any left-to-right digit rule with fixed memory can be written as a net's weights by the proof checker, with a proof the weights compute the rule | 3 rules, 0 wrong on 100,000 inputs each | Lean theorem `compile_correct`; run of the Lean-written file (`results-compiled.json`) | Holds |
| 2 | The whole "is it prime" rule compiles the same way, for numbers of any length | 0 wrong on every number to 9,999 | Lean theorem `prime_compile_correct`; run against trial division (`results-compiled-prime.json`) | Holds |
| 3 | Two separately trained nets make many of the same mistakes on "is n prime" | Wrong of 11,994: Qwen 1,602, Falcon 1,432, both 1,172 | Count against trial division (`results-all-recount.json`) | Holds |
| 4 | The proved rule, wired inside each net and run in one pass, removes the mistakes an outside check would | Wrong after, Qwen / Falcon / both: 101 / 172 / 28 wired in, 100 / 175 / 29 outside check; 3 near-tie answers differ per net; a random place leaves 1,578 / 1,392 / 1,127; equal to the outside check at 34 of 34 tree sizes by selection | Count against trial division (`results-compiled-write.json`, `results-all-recount.json`); random-place control | Holds, to within near-ties |
| 5 | The rule can take its digits from the net's own activity: both nets carry the whole number at the answer position, a few layers in | Whole number read right 100% / 100% of 11,994 (layer 4, last position); wrong 100 / 175 / 29, the same as when told the number | Count (`results-digit-read.json`) | Holds; the reader is fitted, not proved |
| 6 | The exact digits fade slowly with depth | Read right at the last position, Qwen / Falcon: layer 4 100% / 100%, layer 12 99.0% / 98.2%, layer 20 97.2% / 94.3% | Same count | Holds |

Not proved, and to be said wherever these rows are shown: the reading of the net's digits is fitted; Lean's writing of
the weight file and the floating-point run are tested, not proved; that the rule matches its English name is by
reading. The swap check prints the same values in both nets (97.3% / 95.3%); checked pair by pair, both nets fail the same 22 of 600 pairs (sevens, and 8 numbers built from 2, 3 and 7); why they agree on every pair is not explained (`results-swap-check.json`).

In plain words: a proof checker wrote a cheat sheet for one kind of question and proved it right. Two machines that
learned by themselves get many of the same questions wrong. Gluing the cheat sheet inside them fixes most of those.
The cheat sheet can also read the question off the machine's own notes by itself, every time, a few steps into the
machine's thinking.
