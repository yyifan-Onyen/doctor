.PHONY: all figures prompts gates rounds main rq2 abl cost cases clean

# The project's own interpreter (.claude/AGENTS.md: paper tables use the doctor-rsi env, never system Python).
# The scripts use the standard library only, except `main`, which also needs numpy (in that env).
PY ?= /raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/envs/doctor-rsi/bin/python

# Build HarnessRSI.pdf (main file HarnessRSI.tex, bibliography acl_bibtex.bib) with tectonic.
all: figures
	tectonic -X compile HarnessRSI.tex

# The method figure is drawn in TikZ from figures/src and lands as a PDF in figures/.
figures: figures/harnessrsi_method.pdf

figures/harnessrsi_method.pdf: figures/src/harnessrsi_method.tex
	tectonic -X compile --outdir figures $<

# Regenerate the verbatim prompt appendix (figures/prompt_templates.tex) from digital_doctor/hbench and hrsi.
# Read-only: the script parses the code with ast and reads the prompt files; it starts no model, GPU or API call.
prompts:
	$(PY) -I figures/src/prompt_templates.py

# Regenerate the per-proposal gate statistics (tables/gate_stats.tex) from RAID runs/hrsi/gate_stats/ (hrsi/gate_report.py),
# or from the frozen run ledgers for a benchmark that froze after gate_stats/ was compiled.
# Read-only: standard library; a benchmark is listed only when all of its iterations are frozen.
gates:
	$(PY) -I figures/src/gate_table.py

# Regenerate the per-round table of Section 5.2 (tables/rsi_rounds.tex) and the ledger macros quoted in the text
# (tables/rsi_facts.tex) from the frozen RAID runs/hrsi/{maque,healthbench}-rsi-s*/ ledgers.
# Read-only: standard library; refuses to write if a run is not frozen.
rounds:
	$(PY) -I figures/src/rsi_rounds.py

# Regenerate the main-table fragments from the sealed stack-A test runs (RAID runs/hbench/test, summary.sealed.json and
# grades.jsonl): tables/main_results.tex (Table 1), contrasts.tex (primary contrasts), main_vs_row1.tex, per_iteration.tex,
# main_integrity.tex and the \mt... macros quoted in the text (main_facts.tex); a machine-readable copy goes to
# RAID runs/hrsi/paper_main/main_table.json (+ main_table.md). A run counts once its summary.sealed.json exists, so
# re-run this after a pending test run seals. Read-only on the runs, CPU only (numpy), about 20 s; the first run parses
# every grades.jsonl (cache under RAID runs/hrsi/paper_main/cache, keyed by path, size and mtime).
main:
	$(PY) -I ../../../hrsi/paper_main.py

# Regenerate the RQ2 table (tables/rq2_decomposition.tex) and the \rq... macros quoted in the text (tables/rq2_facts.tex)
# from RAID runs/hrsi/rq2/results/rq2_results.json (`python -m hrsi.rq2 analyze`), the LLM-annotator agreement files
# under runs/hrsi/rq2/validation_annot*/ (Am44) and, for the reader test-retest numbers, the sealed seed-1 Test-ID runs.
# Read-only, standard library. RQ2_FLAGS=--asi-pending marks the ASI cells as pending while the ASI lane is running (obsolete: the lane is done);
# without it missing ASI cells read "n.c." (not computed).
rq2:
	$(PY) -I figures/src/rq2_table.py $(RQ2_FLAGS)

# Regenerate the ablation table (tables/ablations.tex) and the \ab... macros (tables/abl_facts.tex) from the ablation
# ledgers (RAID runs/hrsi/<bench>-abl-<ID>-s6221/, runs/hrsi/abl/) and their sealed stack-A tests
# (runs/hbench/test/learn/abl-*-s6221/), with hrsi/paper_main.py's extraction and statistics. Read-only, CPU (numpy);
# a machine-readable copy goes to RAID runs/hrsi/paper_main/ablations.json. Amendments Am41, Am43.
abl:
	$(PY) -I figures/src/abl_table.py

# Regenerate the cost table (tables/cost.tex) from the logs of the learning runs (RAID runs/hrsi/<run>/) and the sealed
# summaries of the test runs. Calls, tokens and wall-clock time only: GPU hours were not metered. Writes the numbers
# also to RAID runs/hrsi/paper_main/cost_table.json.
cost:
	$(PY) -I figures/src/cost_table.py

# Regenerate the case studies (figures/case_studies.tex): verbatim rules, harness diffs and test dialogues from the run
# ledgers and the sealed test runs; the selection rules are in the script header.
cases:
	$(PY) -I figures/src/case_studies.py

clean:
	rm -f HarnessRSI.pdf figures/harnessrsi_method.pdf
