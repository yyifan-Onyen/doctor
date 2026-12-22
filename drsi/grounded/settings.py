"""Collection and training budget shared by the study, the encoder and the trainer."""
EPISODES = 2560   # selected full-score interviews per round (2026-12-01: was 1,280)
BATCH = 256       # effective batch on one GPU: microbatch 4 x gradient accumulation 64 (train.sh)
STEPS = EPISODES // BATCH   # each selected interview is trained once, so 10 updates per round
PATHS = 3         # question paths per case: one plain prompt, two with the interview prompt
DRAFTS = 2        # English replies on the selected path: one plain, one with the interview prompt
FULL = 10         # only paths whose grounded decision is fully correct are kept
CHUNK = 128       # cases collected per batch (64 complete pairs)
# Generator waves reserved per round (24 x 1,536 = 36,864 cases); a round stops once EPISODES are found.
# Qwen3-1.7B's base collector keeps ~8% of cases, so 2,560 need ~33,000 cases (12 waves held 18,432).
WAVES = 24
ROUNDS = 4        # default number of rounds (40 updates); DRSI_ROUNDS overrides it for a new run
