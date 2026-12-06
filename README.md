
# Location of Processed Data
```
/home/jwdase/orcd/pool/fog-of-war/processed
```

# Predicting the hidden board

`src/model.py`, `src/preprocess.py` and `src/train.py` train a network to answer
`P(a piece is on a square)` from white's point of view, given only what white can
see.

## The model

64 tokens, one per square, each the sum of the four encoders:

| encoder        | values                                               |
| -------------- | ---------------------------------------------------- |
| `e_piece`      | empty, pawn, bishop, knight, rook, queen, king       |
| `e_square`     | one of 64, learned                                   |
| `e_visibility` | `0` hidden, `1` visible                              |
| `e_side`       | `+1` white, `-1` black (`0` for an empty square)      |

Three pre-norm transformer layers over those tokens, then a 13-way softmax per
square - empty, white's six, black's six - so a query is one entry of the
output:

```python
probabilities = model.predict(piece, side, visibility)
probability_of(probabilities, 'a7', game.PAWN, -1)   # P(black pawn on a7)
```

**49,205 parameters**: 3,040 in the embeddings, 15,184 per layer, 613 in the
final norm and head. `python -m src.model` prints the breakdown.

The budget went into depth rather than width - `d_model=40`, three layers -
because working out what is behind the fog is a multi-hop argument and each
layer is one round of squares asking each other questions.

Note that `e_side` writes white as `+1`, which is the opposite of the sign
convention inside `src/game.py`, where a board array writes white *negative*.
`src/preprocess.py` is the only place the two meet.

## The data

`src/data.py` saved what white could see but not *where it could see*, and a `0`
on the board means both "visibly empty" and "hidden".
`preprocess.visibility_mask` rebuilds the missing mask as a vectorised
ray-march - the same pseudo-legal-move rule `ChessState.visible_squares` uses,
en passant included - and `tests/test_preprocess.py` checks it square for square
against `ChessState` on real games, then checks `truth * mask == view` on a
whole shard. `src/train.py` re-runs the second check at the start of every run.

The ~21 GB of compressed shards are held in RAM for the length of a run, so the
shared filesystem is read once rather than once per pass.

## Running it

```bash
# End to end on a login node - a few shards, 30 steps, no RAM cache.
python -m src.train --smoke --device cpu

# The real thing: 12h of gradient steps on one H100, in a 13h allocation.
sbatch scripts/train_model.sbatch
```

Everything a run produces lands in `logs/<name>-<jobid>/`: `train.log`,
`metrics.csv`, `val.csv`, `progress.json` (latest numbers only, for watching a
running job), `config.json`, `env.json` and `checkpoints/{last,best}.pt`. The
job catches `SIGUSR1` from SLURM, checkpoints, and `--resume auto` picks the run
up where it stopped, so a requeue costs a few minutes rather than the run.

### Reading the numbers

`acc` over all 64 squares is not the metric - white can see about 45 of them and
copying its own input is free. The `hidden_*` columns are the task, and
`baseline` is what to compare them against: the accuracy of answering "empty"
for every hidden square. `hidden_piece_acc`, over the hidden squares that
actually hold something, is the hard half.

# The bot's model: the opponent's board, from both sides, for as long as it takes

`src/train_hidden.py` is the run that feeds the fog-of-war bot. It keeps the
history model of `src/regressive.py` - a window of `T` plies, factorised
space-then-time attention, a causal time axis so every ply in the window is a
training target - and changes four things about how it is trained.

**A seven-way head.** `{empty, p, n, b, r, q, k}`: the *opponent's* pieces and
nothing else. The observer's own pieces are inputs, never targets. That is not
a simplification, it is the removal of dead weight: over
fowhist-23105760's 1,991,578 hidden squares, the number holding one of the
observer's own pieces is **zero**, because a player computing its own legal
moves can see everything it owns. Six of the 13-way head's classes were
unreachable. The loss is cross entropy over hidden squares alone - see the
docstring of `src/hidden.py` for why there is no honest alternative once the own
-piece classes are gone.

**Both colours.** The shards hold `black_board` and `src/preprocess.py` never
used it. `src/history.py` canonicalises black's samples - rank flip and colour
negate, `preprocess.canonicalise`, files *not* mirrored - so the observing
player is always "us" and every tensor downstream is unchanged.
`tests/test_perspective.py` checks black's rebuilt mask against
`ChessState.visible_mask(game.BLACK)` square for square on replayed games,
which is the only check that catches a mask that is wrong about an *empty*
square. `--perspective both` is the default, and validation reports white and
black separately.

**The opening.** A `T`-ply window needs `T` plies, so the old loader dropped
every game's first `T - 1` positions - which is every game's opening, the plies
where the bot knows least. `--pad-early` (on by default) fills the missing slots
with the starting position and marks them `keep=False`, so they carry history
without entering the loss or any denominator. `START_BOARD` canonicalises to
itself, which is why one fill works for both colours.

**A schedule in steps, not hours.** `--schedule wsd --max-steps N` is warmup,
stable, then decay, and it is read off `samples / planned_global_batch` rather
than off a step counter. One run therefore spans as many allocations as it
needs, and a checkpoint written on two GPUs resumes on one and lands on the
same point of the learning-rate curve.

## Running it

```bash
# Everything but the GPUs, on a login node: both perspectives, padding,
# checkpoint, resume. About a minute.
python -m src.train_hidden --smoke --device cpu

# The parts that need two cards: NVLink, 1-vs-2 scaling, SIGUSR1 under DDP,
# a 2-GPU checkpoint resumed on 1, and how big a model trains here.
sbatch scripts/smoke_hidden.sbatch

# One allocation to decide the size before spending five on it - see
# "And whether it should be" below.
sbatch scripts/capacity_ab.sbatch

# The real run.  512x6 and --max-steps 3000000 are set in the script; see
# "And whether it should be" for why that size.  Any flag passed here wins.
sbatch scripts/train_hidden.sbatch
```

### Where it writes

Runs go to `~/orcd/pool/fog-of-war/runs/<name>-<run id>/`, not into the repo:
HOME is at 68% of a 200 GB quota, and a run that spans a week writes a
checkpoint every `--checkpoint-minutes`. A full HOME would not merely stop the
logging, it would stop the run being able to *resume*, which is the one thing
this design exists for. Override with `FOW_LOGS`. SLURM's own `.out`/`.err`
stay in the repo's `logs/`, where they are small and next to the code.

| config | checkpoint | `keep=3` + `best.pt` |
| ------ | ---------- | -------------------- |
| 320x6  | 0.11 GiB   | 0.4 GiB              |
| 512x6  | 0.28 GiB   | 1.1 GiB              |
| 640x6  | 0.44 GiB   | 1.8 GiB              |
| 768x8  | 0.85 GiB   | 3.4 GiB              |

### Every rank decides together, or none of them does

Job 31663977 ran 6,600 good steps, reached a validation loss of 0.2851, and
then sat on two H100s doing nothing for an hour before NCCL killed it. One
line:

```python
if (time.monotonic() - last_checkpoint) / 60 >= args.checkpoint_minutes:
    rngs = cluster.gather_objects(rng_state())        # a collective
```

`time.monotonic()` is per-process. "Twenty minutes are up" is a question each
rank answers for itself, and they do not answer it on the same step - rank 0
starts its timer last, because it alone builds the `RunLog`, writes `env.json`
and logs the config before the loop. At the twenty-minute mark rank 1 entered
`all_gather_object` and rank 0 entered the next step's gradient all-reduce.
Mismatched collectives do not raise. They block, in silence, until NCCL's
watchdog aborts both ranks an hour later.

So every clock-derived decision - the checkpoint timer, `--hours`,
`--smoke-minutes` - is now resolved by one `Cluster.any_many` all-reduce on the
`--stop-check-every` cadence, the way the stop signal always was. Step-counted
decisions (`--max-steps`, `--stop-after-steps`) need no agreement: `samples`
and `step` advance in lockstep, so the ranks agree by construction.

The lesson generalises past this bug: **a collective behind an `if` is only
safe when every rank evaluates that `if` the same way.** A wall clock never
does. `tests/test_collectives.py` reproduces the deadlock with a forced
inter-rank skew and a timeout, so the failure is a failed test rather than a
hung one - and it was checked against the unfixed line, not merely against the
fixed one.

### One run, many allocations

The partition's limit is 24 hours and the schedule is not. Each allocation
submits its successor with `--dependency=afterany` and carries the run id
across in `FOW_RUN_ID`, so one directory - `runs/fowhid-<first job id>/` -
accumulates the whole run: one `metrics.csv`, one `val.csv`, one checkpoint
directory, no gaps and no duplicated steps.

Chaining rather than `scontrol requeue` because this cluster sets
`MaxBatchRequeue=5`, which would cap a run at six allocations.

The decision to chain is read from `status.json`, not from an exit code:
`torchrun` reports its own exit 1 for any worker that exits non-zero, so the
trainer's 42 never reaches the batch script. `status.json` also distinguishes
the case an exit code cannot - `clean: false` means the process never reached
its own wind-up, so a crash stops the chain instead of resubmitting itself into
the same crash for a week.

### Extending a run that has finished

Raise `--max-steps` and resubmit with the same run id:

```bash
FOW_RUN_ID=24001234 sbatch scripts/train_hidden.sbatch --max-steps 600000
```

`check_resumable` allows that and says so in the log. The split is exactly
`RegressiveConfig`: everything in it sizes a tensor, so a change to any of
`d_model`, `n_heads`, `n_layers`, `d_ff` or `history` is refused - `history`
especially, which would load without error and mean something different. The
schedule lives outside that config precisely so extending a run is a supported
operation rather than something you get away with.

To get an eval point without ending the run, branch a short decay off a
stable-phase checkpoint. The original is untouched and can go on being
extended:

```bash
RUNS=~/orcd/pool/fog-of-war/runs
mkdir -p $RUNS/fowhid-eval1/checkpoints
cp $RUNS/fowhid-24001234/checkpoints/ckpt-000240000.pt $RUNS/fowhid-eval1/checkpoints/
FOW_RUN_ID=eval1 sbatch scripts/train_hidden.sbatch --max-steps 250000 --decay-steps 10000
```

### The baseline to beat

`src/eval_hidden.py` scores any checkpoint on the held-out shards in the
seven-class format, folding a 13-way head down by selecting its seven reachable
logits - a softmax over a subset *is* the mask-and-renormalise, so the old model
is handed the knowledge that its own classes cannot occur. Generous on purpose.

```bash
python -m src.eval_hidden --checkpoint logs/fowhist-23105760/checkpoints/best.pt
```

fowhist-23105760 at step 428,000, on 65,536 windows (`logs/eval/baseline-fowhist.json`):

| slice                                | hidden_loss | hidden_acc | piece_acc | baseline |
| ------------------------------------ | ----------- | ---------- | --------- | -------- |
| `fair` (white, full windows)         | 0.2414      | 0.9091     | 0.7738    | 0.7136   |
| `white`                              | 0.2423      | 0.9094     | 0.7893    | 0.6937   |
| `black`                              | 0.2942      | 0.8903     | 0.7452    | 0.7030   |
| `ply_lt8`                            | 0.2887      | 0.9016     | 0.8831    | 0.4662   |
| `ply_8_30`                           | 0.2618      | 0.8985     | 0.8790    | 0.5124   |
| `ply_30plus`                         | 0.2685      | 0.8999     | 0.6521    | 0.7852   |

`fair` is the slice to quote: it is what `logs/fowhist-23105760/val.csv`
measured, and it agrees with it to within noise (0.2427 / 0.7745 there). The
other rows are the headroom `--perspective both` and `--pad-early` are for -
black costs the white-only model 0.052 of loss and 4.4 points of piece accuracy,
and the endgame is where the task is actually hard.

### How big the model may be

The bot gets two cores, four GiB and about two seconds a move, and the sampler -
Hungarian assignment over the per-square log-probabilities, with Gumbel noise -
wants most of that, because a board is sampled many times per move. So the
network gets ~300 ms, judged on the **int8** graph, which is what deploys.

```bash
# The ladder, pinned to two cores, with the widest rung that fits named at the end.
OMP_NUM_THREADS=2 taskset -c 0,1 python -m src.export_onnx --sweep \
    --threads 2 --require-pinned --out logs/onnx/ladder.json
```

This is an *architecture* constraint and it is measurable before a single
gradient step, since the shape of the graph decides the time and not the values
in it. Two things to know before reading the table:

- The answer depends on which host the bot lands on, by a factor of four or
  five. On the H100 hosts' Xeon 8462Y+ *every* rung fits, the widest (168M
  parameters) at 118 ms, because AMX makes the int8 speedup climb with width -
  1.6x at `d_model` 192 to 4.4x at 1024. The AMD hosts (EPYC 7713, Zen 3) have
  no AMX and the speedup is a flat ~1.8x at every width, so the two diverge
  exactly where it matters. The budget has to be met on the slower one:

| config  | params | Intel int8 | AMD int8 | AMD p95 | ratio | fits 300 ms |
| ------- | ------ | ---------- | -------- | ------- | ----- | ----------- |
| 1024x10 | 168.1M | 118.2      | 563.4    | 565.3   | 4.8x  | no          |
| 1024x8  | 134.5M | 91.6       | 452.5    | 454.8   | 4.9x  | no          |
| 896x8   | 103.0M | 76.1       | 354.6    | 357.4   | 4.7x  | no          |
| 768x10  | 94.6M  | 79.1       | 338.6    | 340.9   | 4.3x  | no          |
| 768x8   | 75.7M  | 60.8       | 268.6    | 273.2   | 4.4x  | **yes**     |
| 768x6   | 56.8M  | 47.3       | 201.3    | 202.0   | 4.3x  | yes         |
| 640x6   | 39.5M  | 35.3       | 146.4    | 147.5   | 4.1x  | yes         |
| 512x6   | 25.3M  | 25.5       | 100.8    | 102.4   | 4.0x  | yes         |
| 320x6   | 9.9M   | 15.2       | 45.5     | 46.3    | 3.0x  | yes         |

  Milliseconds, median, batch 1, one 8-ply window to `[64, 7]`, two pinned
  physical cores. `logs/onnx/ladder-spr.json` and `logs/onnx/ladder-amd.json`
  hold the full tables. **768x8 is the widest rung that fits on the slower
  host**, with 10% of the budget left over; 768x6 is the widest with a third of
  it left over.

  Measure two physical cores, not two hyperthreads of one: SLURM will hand out
  siblings given the chance, and `--hint=nomultithread` is what stops it. The
  same ladder on CPUs 26 and 154 of a 128-core node - one core, two threads -
  is a different and much worse table.
- Fitting the CPU budget is not the same as fitting the *training* budget.
  fowhist-23105760 was data-limited, not capacity-limited: 20% of one
  white-only epoch in 24 hours, with validation loss still falling. Phase E of
  `scripts/smoke_hidden.sbatch` measures the other half of the decision on the
  real hardware - job 31659467, two H100s on one node, NVLink NV6:

| config  | params | batch/GPU | windows/s | peak GiB/rank | windows per 24 h | of one epoch |
| ------- | ------ | --------- | --------- | ------------- | ---------------- | ------------ |
| 320x6   | 9.9M   | 512       | 10,071    | 24.8          | 861M             | 0.198        |
| 512x6   | 25.3M  | 512       | 5,992     | 39.9          | 512M             | 0.118        |
| 640x6   | 39.5M  | 512       | 4,511     | 50.0          | 386M             | 0.089        |
| 768x6   | 56.8M  | 512       | 3,426     | 59.2          | 293M             | 0.067        |
| 768x8   | 75.7M  | 384       | 2,565     | 59.5          | 219M             | 0.050        |
| 1024x8  | 134.5M | 192       | 1,734     | 40.5          | 148M             | 0.034        |

  One both-perspectives epoch is 26,309 training shards x ~165,500 windows =
  **4.35 B windows**; fowhist saw 440M of them. Step time grows noticeably
  *slower* than the parameter count - 2.6x the parameters from 320x6 to 512x6
  costs 1.68x the time - because the wider GEMMs use the card better. 768x6
  measured 3,410 windows/s at batch 384 and 3,426 at batch 512, so by that
  width the card is saturated and the extra 15 GB buys nothing; 1024x8's row
  ran at batch 192 to fit and understates itself.

  Two GPUs measured **1.985x** one GPU at the same per-GPU batch (5,073 ->
  10,069 windows/s), and `data_wait_frac` was under 0.1% at every rung, so the
  loader is nowhere near the limit and the second card is doing real work.

### And whether it should be

Fitting both budgets is not a reason to use all of the capacity. The
single-position capacity ladder in this repo is the evidence, and it is easy to
misread:

| params | hidden_loss | hidden_piece_acc | run             |
| ------ | ----------- | ---------------- | --------------- |
| 49k    | 0.4402      | 0.6126           | fow50k-23054447 |
| 1.0M   | 0.3952      | 0.6522           | fow1m-23053070  |
| 4.8M   | 0.3807      | 0.6640           | fow5m-23053071  |
| 9.9M   | 0.3785      | 0.6668           | fow10m-23053970 |
| 49.3M  | 0.3868      | 0.6622           | fow50m-23053989 |

It is tempting to read that as saturation above 4.8M and a regression at
49.3M. It is not, and the trap is in the columns the table above leaves out:

| params | batch  | lr      | hidden_loss |
| ------ | ------ | ------- | ----------- |
| 49k    | 16,384 | 3.0e-3  | 0.4402      |
| 1.0M   | 16,384 | 1.5e-3  | 0.3952      |
| 4.8M   | 16,384 | 1.2e-3  | 0.3807      |
| 9.9M   | 8,192  | 7.1e-4  | 0.3785      |
| 49.3M  | 4,096  | 4.0e-4  | 0.3868      |

Every point above 4.8M changed the batch size *and* the learning rate as well
as the width - 49.3M ran at a quarter of the batch and a third of the rate. The
only segment where width is the only thing varying is 49k through 4.8M, and
there it improves monotonically with diminishing returns. **There is no clean
evidence that width stops paying; there are two confounded points that look
like it.**

Two other things point the same way. Those runs saw one position, where this
one sees eight plies through two attention axes - whatever width that needs, it
is not less. And this run's distribution is about twice as wide: both colours
instead of one, every game's opening instead of its 8th ply onward.

Against that, fowhist was *data*-limited - 0.10 of a both-colour epoch with
validation still falling - so trading data for parameters would be the wrong
trade. 512x6 is not that trade: six allocations is 3.07 B windows, **7x the
data fowhist ever saw**, with 2.6x the capacity. 768x8, the widest rung the
300 ms budget allows, would see 1.3 B to buy capacity nothing here asks for.

So the run is **512x6, 25,271,815 parameters**, and the budget it leaves is
deliberate: 101 ms int8 on the slower host is a third of the move budget rather
than 90% of it, and 39.9 GiB of an 80 GB card leaves room for the axis the
evidence actually favours. Eight plies was never tuned. History was worth 36%
where width was worth 4%.

`scripts/capacity_ab.sbatch` is still there if the question is worth one
allocation: 320x6 against 640x6, same seed and data order, half an allocation
each, compared at **matched samples** - the only fair comparison when one is
2.2x slower per step.
