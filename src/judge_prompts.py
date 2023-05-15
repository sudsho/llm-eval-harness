"""Prompts for LLM-as-judge metrics.

Kept in one file so they are easy to iterate on.
"""

HALLUCINATION_PROMPT = """You are an evaluator. Given a question, a reference answer, and a model's answer,
decide whether the model's answer contains any claims that are NOT supported by the reference.

Answer with a single line of the form:
SCORE: <0 or 1>
REASON: <one short sentence>

Score 0 means the model's answer is fully supported by the reference (no hallucination).
Score 1 means the model's answer contains at least one unsupported claim.

Question: {question}
Reference: {reference}
Model answer: {response}
"""

HELPFULNESS_PROMPT = """You are an evaluator. Given a user request and a model's response, rate how helpful the response is.

Use this scale:
1 = unhelpful, off topic, or wrong
2 = partially helpful, missing key info
3 = mostly helpful but rough
4 = helpful and mostly correct
5 = excellent, complete, well written

Reply with:
SCORE: <1-5>
REASON: <one short sentence>

User request: {question}
Model response: {response}
"""

FACTUALITY_PROMPT = """You are an evaluator. Given a question, a reference answer, and a model answer,
decide whether the model answer is factually consistent with the reference.

Reply with:
SCORE: <0 or 1>
REASON: <one short sentence>

Score 1 = factually consistent.
Score 0 = factually inconsistent or contradicts the reference.

Question: {question}
Reference: {reference}
Model answer: {response}
"""
