# One Question Left

[Experiment index](../docs/exps/revisit/README.md) · [Study protocol](../docs/exps/revisit/protocol.md) · [Paper and figures](../docs/paper/revisit/README.md)

We test whether changing one answer changes the interviewer's next decision. Ranking changes by complete sets helps at 4B and hurts at 8B in the primary held-out comparison. We report both directions. A separate diagnostic shows that the way a model judge begins its response can dominate its apparent reliability.

## Reproduce a check without model weights

From the repository root, activate the project environment. Run `python -m revisit.mode_audit unit` for a numerical check using constructed inputs. No GPU or public service is required. The experiment index distinguishes the local artifacts needed for larger replays. Training and evaluation drivers live under [drsi](../drsi). Older pipelines in this repository use different evaluation metrics.
