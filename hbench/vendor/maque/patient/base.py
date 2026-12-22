# Copied from MAQuE (https://github.com/gonglinlu/MAQuE), Apache License 2.0; see hbench/NOTICE.
# Source: https://github.com/gonglinlu/MAQuE/blob/78590f86b4a132b4f21c90932cc6e646ed9513e8/src/patient/base.py
# Upstream commit 78590f86b4a132b4f21c90932cc6e646ed9513e8; sha256 of the original file 061f4a52cf043e7270a3c3d45be04d5465799e07598a759e56d76fcf64655080
# MODIFIED for hbench (digital_doctor), 2026-12-02: import path changed to the hbench shim; logic unchanged.
from ..utils.myutils import AIClient

class Patient:
    def __init__(self, config, data):
        self.config = config
        self.task = data['task']
        self.category = data['category']
        
        self.answers = []
        self.questions = []
        self.truncated = False
        
        self.case_id = data['case_id']
        self.choices = data['choices'] if 'choices' in data else None
        self.ground_truth = data['answer']
        self.informtion = data['information']
        self.atom_information = data['atomized_information'] if 'atomized_information' in data else None
        
        self.client = AIClient(config.get('patient', 'model'))
        self.additional_info = {}
        
    def answer(self, question):
        return NotImplementedError("The method 'answer' must be implemented in the child class.")
    
    def get_answers(self):
        return self.answers
            
    def get_questions(self):
        return self.questions