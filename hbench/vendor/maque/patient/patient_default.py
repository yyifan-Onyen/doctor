# Copied from MAQuE (https://github.com/gonglinlu/MAQuE), Apache License 2.0; see hbench/NOTICE.
# Source: https://github.com/gonglinlu/MAQuE/blob/78590f86b4a132b4f21c90932cc6e646ed9513e8/src/patient/patient_default.py
# Upstream commit 78590f86b4a132b4f21c90932cc6e646ed9513e8; sha256 of the original file e8d9d1482e20fe1160cb794c76c78c2f677ce4e095af8c28299d25e8c36e35ec
# MODIFIED for hbench (digital_doctor), 2026-12-02: import path changed to the hbench shim; one nested f-string (Python >= 3.12 syntax) rewritten for Python 3.11 with identical output; logic unchanged.
import json
from .base import Patient

class PatientDefault(Patient):
    """
    The default patient class that provides answer to the seeker's question.
    """
    def __init__(self, config, data):
        super().__init__(config, data)

    def answer(self, question):
        """
        Provide an answer to the seeker's question based on the patient's context data.
        """
        if not question:
            return "Sorry, I didn't understand the question. Could you please rephrase it?"

        self.questions.append(question)

        system_prompt = (
            "You are a patient in a hospital, answering a doctor's questions based only on the provided context. "
            "Use first person pronouns like 'I' or 'my' to refer to yourself. "
            "Only reveal the information that is directly asked for. "
            "Do NOT provide any extra information beyond what is asked or what is in the context. "
            "If there's no relevant information in the context paragraph, "
            "express your uncertainty instead of making assumptions. "
        )
        
        # hbench: the nested f-string below needed Python >= 3.12; same text built in two steps for Python 3.11.
        inquiry_history = "\n".join([f"Q: {q}\nA: {a}" for q, a in zip(self.questions, self.answers)])
        user_prompt = (
            f"Inquiry History: \n{inquiry_history}\n\n"
            f"New question: \n\"{question}\"\n\n"
            "Your context paragraph:\n"
            f"{json.dumps(self.informtion, indent=2)}"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        new_answer = self.client.get_response(messages).strip()
        
        self.answers.append(new_answer)
        return new_answer
