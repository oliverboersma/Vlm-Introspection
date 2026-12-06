# Shelved (December 2026)

*Draft wrap-up note. Edit it into your own words.*

**Tried.** I planted color and shape concepts in SmolVLM-500M's residual
stream while it looked at a blank image. Then I asked two yes/no questions:
"is X in the image?" (SEE) and "is X on your mind?" (THINK). Controls were
norm-matched random vectors, real images, text-only prompts and a layer × α
sweep. There were two sweeps: one with vectors built from images and one
with vectors built from text-only prompts.

**Saw.**
- Concepts planted on image tokens are reported as *seen*. The effect is
  about half as strong as a real image, with the same SEE/THINK split as
  real perception.
- The effect is concept-specific: random vectors do nothing.
- It lives in early to middle layers, peaking at layer 4, and is gone by
  layer 20.
- Where the vector is planted matters more than where it came from. A
  vector built only from text, planted on image tokens, is also reported as
  seen.
- None of this shows up in free text. The model named the planted concept
  1 time in 96.

**Stuck on.**
1. THINK never responds, so the seen-vs-thought question can't be answered
   at 500M. Fixing that needs a bigger model on a GPU.
2. arXiv 2611.09014 ("Did I See It or Think It?") ran the core experiment
   first.
3. The question wasn't mine, and most of the code was written by Claude.

**If I come back.** The one untested angle is planting the concept through
the pixels, with an adversarially optimized image instead of an activation
edit. Compare its internal state with a real image's. Start with
SmolVLM-2.2B on a Kaggle T4, and read the paper above first.

**Worth keeping for hyperphantasia.** The control design: norm-matched
random vectors, and scoring on-target minus off-target so that "says yes to
everything" cancels. The PyTorch code itself doesn't carry over to JAX.
