<p align="center"><img src="assets/yo-dawg.jpg" alt="Yo dawg, I heard you like proofs, so we put Lean in your LLM so you can prove while you prompt." width="520"></p>

<p align="center"><sub><i>Strictly: Lean proved the rule once, before any prompt. The model then runs that proved rule inside every forward pass.</i></sub></p>

# Reverse Wireheading

### Wiring a proved rule inside a language model

<p align="center"><img src="assets/lights-out.svg" alt="1,172 mistakes two language models share, drawn as lights. With a proved rule wired inside, all but 28 go out. Wired into a random place, 1,127 stay lit." width="100%"></p>

Two language models share 1,172 wrong answers on "is n prime?". A rule that a proof checker proved correct, wired inside each model, leaves 28 of them. Wired into a random place, it leaves 1,127.

*Each grid holds the numbers 0 to 19,999, 200 to a row. Grey dots are the 11,994 numbers neither model was fitted on. Each amber light is one number both models got wrong. The picture is drawn from the per-number scores of the run ([Qwen](raw/dell/wire-test-20261130/gate-qwen.json), [Falcon](raw/dell/wire-test-20261130/gate-falcon.json)); [`assets/make_hero.py`](assets/make_hero.py) recounts them by trial division and refuses to draw unless they equal [`results-compiled-write.json`](results/results-compiled-write.json).*

## The story in five steps

**1. Two models, same mistakes.** Two language models that learned on their own, Qwen2.5-7B and Falcon3-7B, answered "is n prime?" for [11,994](results/results-all-recount.json) numbers neither was fitted on. Qwen got [1,602](results/results-compiled-write.json) wrong, Falcon [1,432](results/results-compiled-write.json), and [1,172](results/results-compiled-write.json) are the same numbers. Two models that fail together cannot check each other.

**2. A rule written as weights, and proved.** A proof checker, Lean, writes the rule "does a prime up to 139 divide n?" as a network's weights, and [proves](lean/PrimeCompiler.lean) the stored weights give the rule's answer for numbers of any length. Run on every number to 9,999, it gets [0](results/results-compiled-prime.json) wrong. None of its weights is trained.

**3. Wired inside, one pass.** That part is wired inside each model and runs in the same pass. Where it finds a factor, it writes "has a factor" into the place the model uses for that. Shared mistakes go from [1,172 to 28](results/results-compiled-write.json), about what a check from outside gets ([29](results/results-compiled-write.json)). Wired into a random place, it does almost nothing: [1,127](results/results-compiled-write.json). The 28 left are primes both models call composite; the rule only ever says "has a factor", so it never touches a prime.

**4. The name.** AI safety calls a system that wires itself to its own reward "wireheading", and treats it as unstable: the system stops tracking the world. Here the designer wires in a rule that is proved. Same wire, sign flipped.

**5. Published as it happens.** Every run is in the [record](notes/RECORD.md) as it finished, failures included: a first reader fit that was flawed, a run that sat silent for 3.5 hours, and a swap-check question that is still open.

## The gate

Wrong answers out of 11,994 held-out numbers ([`results-compiled-write.json`](results/results-compiled-write.json)):

| Setup | Qwen2.5-7B | Falcon3-7B | Both |
|---|---:|---:|---:|
| The models alone | 1,602 | 1,432 | 1,172 |
| **The proved rule wired inside, one pass** | **101** | **172** | **28** |
| Answers checked from outside instead | 100 | 175 | 29 |
| Wired into a random place (control) | 1,578 | 1,392 | 1,127 |

## Six findings

| # | Finding | Number | Checked by | Status |
|---|---|---|---|---|
| 1 | Any left-to-right digit rule with fixed memory can be written as a net's weights by the proof checker, with a proof the weights compute the rule | 3 rules, [0 wrong on 100,000](results/results-compiled.json) inputs each | Lean theorem [`compile_correct`](lean/Compiler.lean); run of the Lean-written file | Holds |
| 2 | The whole "is it prime" rule compiles the same way, for numbers of any length | [0 wrong](results/results-compiled-prime.json) on every number to 9,999 | Lean theorem [`prime_compile_correct`](lean/PrimeCompiler.lean); run against trial division | Holds |
| 3 | Two separately trained nets make many of the same mistakes on "is n prime" | Wrong of 11,994: Qwen [1,602](results/results-all-recount.json), Falcon [1,432](results/results-all-recount.json), both [1,172](results/results-all-recount.json) | Count against trial division | Holds |
| 4 | The proved rule, wired inside each net and run in one pass, removes the mistakes an outside check would | Wrong after, Qwen / Falcon / both: [101 / 172 / 28](results/results-compiled-write.json) wired in, [100 / 175 / 29](results/results-compiled-write.json) outside check; 3 near-tie answers differ per net; a random place leaves [1,578 / 1,392 / 1,127](results/results-compiled-write.json); equal to the outside check at [34 of 34](results/results-all-recount.json) tree sizes by selection | Count against trial division; random-place control | Holds, to within near-ties |
| 5 | The rule can take its digits from the net's own activity: both nets carry the whole number at the answer position, a few layers in | Whole number read right [100% / 100%](results/results-digit-read.json) of 11,994 (layer 4, last position); wrong [100 / 175 / 29](results/results-digit-read.json), the same as when told the number | Count | Holds; the reader is fitted, not proved |
| 6 | The exact digits fade slowly with depth | Read right at the last position, Qwen / Falcon: layer 4 [100% / 100%](results/results-digit-read.json), layer 12 [99.0% / 98.2%](results/results-digit-read.json), layer 20 [97.2% / 94.3%](results/results-digit-read.json) | Same count | Holds |

The rows, with their checks, are also in [`FINDINGS.md`](FINDINGS.md).

## Not proved

- The place the rule writes into is learned.
- The digit reader is fitted.
- The Lean-written weight file and the floating-point run are tested, not proved.
- The swap check is real but its cause is open: both nets fail the same [22 of 600](results/results-swap-check.json) pairs, and why they agree on every pair is not explained.

Not measured: whether the wired model is more stable. This result is a cut in mistakes, not a stability test.

## On the name

> I think I would call this technique wireheading your language model, where you're building the binary tree from first principles to ground it. … Your neurons are going to fly the fuck away if you don't hold on to them. Lasso those guys. You got to hold them down.

> Because it is the opposite of what I mean, that means it's kind of the proof, because they point out the problem and they just forgot to multiply it by -1, which is overly simplistic, but also narratively true.

Spencer Hochberg, 2026-12-01 (dictated; filler "like" dropped).

## Files

- [`results-compiled-write.json`](results/results-compiled-write.json): the one-pass run behind the picture and the gate table.
- [`results-all-recount.json`](results/results-all-recount.json): the recount at every tree size, wired inside and checked from outside.
- [`results-compiled.json`](results/results-compiled.json), [`results-compiled-prime.json`](results/results-compiled-prime.json): the Lean-written weights run on every input.
- [`results-digit-read.json`](results/results-digit-read.json): the digits read from each model's own activity.
- [`results-swap-check.json`](results/results-swap-check.json): the swap check, pair by pair.
- [`code/`](code/): the experiment scripts. [`results/`](results/): every result file.
- [`lean/`](lean/): the proofs. [`raw/`](raw/): the runs as they came off the machine, with checksums.
- [`notes/RECORD.md`](notes/RECORD.md): the full lab record, every run in order.

Measured on one machine: Qwen/Qwen2.5-7B and tiiuae/Falcon3-7B-Base, layer 22, last position, one learned 32-dimension place per model, one seed, numbers 11 to 19,999. The checks that are not a model's judgment are the Lean kernel, the count against trial division and the random-place control.

## Credits

Footage and music

Promotional photograph for Gridiron Gang (2006), photographer not named, Xzibit, pictured: Xzibit, promotional photograph for Gridiron Gang (2006), as the Yo Dawg image macro. The photo under the meme at the top of the page; caption text by Spencer Hochberg. https://knowyourmeme.com/memes/xzibit-yo-dawg
