# Copied from MAQuE (https://github.com/gonglinlu/MAQuE), Apache License 2.0; see hbench/NOTICE.
# Source: https://github.com/gonglinlu/MAQuE/blob/78590f86b4a132b4f21c90932cc6e646ed9513e8/src/doctor/base.py
# Upstream commit 78590f86b4a132b4f21c90932cc6e646ed9513e8; sha256 of the original file 19d2490ef06b2004ad343821fa4c2531209c7dd9cf2d027eea5a8b67524b2956
# MODIFIED for hbench (digital_doctor), 2026-12-02: import path changed to the hbench shim; logic unchanged (AIClient('role:doctor') is resolved by the shim).
from ..utils.myutils import AIClient
class Doctor:
    """
    The doctor class is responsible for responding to patient answers.
    """
    def __init__(self, config, task, choices):
        self.config = config
        self.task = task
        self.information = None
        self.choices = choices
        self.client = AIClient(model=self.config.get("doctor", "model"))
        self.additional_info = None

    def ask(self, answer):
        """
        Ask the patient a question based on the patient's answer.
        """
        return NotImplementedError("The ask method must be implemented in the subclass.")