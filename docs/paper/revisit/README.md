# One Question Left

[Read the shorter draft](LastQuestion-review.pdf) · [Read the full draft](LastQuestion.pdf) · [View the LaTeX](paper.tex) · [Research log](../../exps/revisit/README.md)

We test whether changing one answer changes the interviewer's next decision. Ranking changes by complete sets helps at 4B and hurts at 8B in the primary held-out comparison. We report both directions. A separate diagnostic shows that the way a model judge begins its response can dominate its apparent reliability.

This directory contains an ACL-format working paper. The shorter draft uses the same main article with a selected appendix. Neither PDF is an acceptance notice. All interviews used here are synthetic. The study makes no claim about clinical outcomes or human agreement.

## Build

With Tectonic and the standard TeX packages available, run `tectonic paper.tex` from this directory. The checked-in figure sources use the data reported in the paper. The project build runs `bash docs/paper/revisit/build.sh` from the repository root using a local TeX cache. In that environment `python -m revisit.review_bundle LastQuestion` prepares and verifies the shorter version. The local model checkpoints, raw generations, and restricted analysis archives are outside Git.

The ACL style files are from the [official distribution](https://github.com/acl-org/acl-style-files). The [research checklist](../../exps/revisit/responsible.md) records source terms, resource measurements and outstanding author checks.
