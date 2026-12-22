# Copied from MAQuE (https://github.com/gonglinlu/MAQuE), Apache License 2.0; see hbench/NOTICE.
# Source: https://github.com/gonglinlu/MAQuE/blob/78590f86b4a132b4f21c90932cc6e646ed9513e8/src/doctor/doctor_history.py
# Upstream commit 78590f86b4a132b4f21c90932cc6e646ed9513e8; sha256 of the original file 31d3bfc64ca1197d852e71773ab59e5eebf77654ffc86cc9af72b2bb0595d7a7
# MODIFIED for hbench (digital_doctor), 2026-12-02: import path changed to the hbench shim; the system prompt is
#   rendered from the doctor's harness file (hbench/harness/maque_official.txt reproduces the string below
#   byte for byte, checked by `python -m hbench selftest`); the upstream literal is kept as UPSTREAM_SYSTEM_PROMPT
#   for that check. Dialogue logic unchanged.
from .base import Doctor
from ..utils.myutils import doctorMessage, render_harness


def UPSTREAM_SYSTEM_PROMPT(choices):
    """The upstream DoctorHistory system prompt, verbatim (used only by the selftest)."""
    return (
            "You are a medical professional in medical inquiry. "
            "You ask questions to gather information for diagnosis."
            f"Possible questions include demographics, symptoms, medical history, family "
            f"history, physical exam findings, lab results, and lifestyle. "

            # Flexible setting
            "If you think the collected information is sufficient for a diagnosis "
            f"among the following choices: {', '.join(choices)}, "
            f"respond with \"end consultation\" to stop the inquiry. "
            f"If not, ask **ONE** question a turn, balancing information acquisition, "

            # Fixed round setting
            # f"Possible diagnosis choices are: {', '.join(self.choices)}. "
            # f"You must ask {self.max_rounds} questions in total. "
            # "Ask **ONE** question a turn, balancing information acquisition, "

            "dialogue quality, inquiry efficiency, and patient experience. "
            "Never provide diagnosis, treatment plans or any other suggestions. "
        )

class DoctorHistory(Doctor):
    def __init__(self, config, task, choices):
        super().__init__(config, task, choices)

        self.history = []
        self.max_rounds = int(self.config.get('doctor', 'max_questions'))

    def ask(self, answer):
        if answer is not None:
            self.history.append({"role": "user", "content": answer})
        else:
            self.history.append({"role": "user", "content": "The consultation begins."})
        
        # hbench: the doctor's harness text replaces the hard-coded prompt (see UPSTREAM_SYSTEM_PROMPT above).
        system_prompt = render_harness(choices=', '.join(self.choices), task=self.task, max_questions=self.max_rounds)

        messages = [
            {"role": "system", "content": system_prompt}
        ] + self.history
        
        new_question = self.client.get_response(messages=messages)
        
        if 'end consultation' in new_question.lower() or new_question.strip() == '':
            return None
        elif len(self.history) >= self.max_rounds * 2: # for truncated proportion calculation
            return "Exceed the maximum number of rounds"
        
        self.history.append({"role": "assistant", "content": new_question})
        doctorMessage(f"Doctor: {new_question}")
        return new_question