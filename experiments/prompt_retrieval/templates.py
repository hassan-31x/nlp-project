"""Prompt variants for the base-model tests. Each returns the user-turn text; the image is passed separately.

The control is ``mmcqa_exp.prompts.p_new`` (what ``qwen_z1`` used). Reference answers average about 21-25 words
while the base model's ``p_new`` answers average 27-47, so most variants test length and style.
"""

from mmcqa_exp import settings as S
from mmcqa_exp.util import cap_words

V = S.VARIETY

DIALECT_NOTE = {
    "en": "",
    "msa": " Write in Modern Standard Arabic (الفصحى).",
    "arz": " Write in Egyptian colloquial Arabic (العامية المصرية), the way an Egyptian speaker would say it, "
           "not in Modern Standard Arabic.",
    "ajp": " Write in Levantine colloquial Arabic (العامية الشامية), the way a Levantine speaker would say it, "
           "not in Modern Standard Arabic.",
}


def p_length(question, track, words):
    return (f"{question.strip()}\n"
            f"Answer in {V[track]}, in one complete sentence of about {words} words. Name the specific item, place "
            "or practice and give the key cultural point. No lists, no markdown.")


def p_persona(question, track, words=20):
    return ("You are an expert on the culture, history and everyday life of the Middle East and North Africa. "
            "Look at the image and answer the question the way a concise encyclopedia would.\n"
            f"Question: {question.strip()}\n"
            f"Answer in {V[track]}, in one complete sentence of about {words} words. No lists, no markdown.")


def p_dialect(question, track, words=20):
    return (f"{question.strip()}\n"
            f"Answer in {V[track]}, in one complete sentence of about {words} words. Name the specific item, place "
            f"or practice and give the key cultural point.{DIALECT_NOTE[track]} No lists, no markdown.")


# ----------------------------------------------------------------------------- retrieval / few-shot
def examples_block(pairs, max_words=60) -> str:
    return "\n\n".join(f"Q: {q.strip()}\nA: {cap_words(a, max_words)}" for q, a in pairs)


def p_examples(question, track, pairs, answer_lang=None, examples_lang_note=""):
    """Reference examples (question, answer) from other images, then the real question."""
    lang = answer_lang or V[track]
    return ("Below are questions about OTHER images, each with its reference answer. They show the expected "
            f"answer style and length{examples_lang_note}.\n\n"
            f"{examples_block(pairs)}\n\n"
            "Now answer the new question about the image you are given. Use the examples only where they help with "
            "what you actually see; do not copy them.\n"
            f"Question: {question.strip()}\n"
            f"Answer in {lang}, in the same style and length as the reference answers. No lists, no markdown.")


# ----------------------------------------------------------------------------- recognise then answer
def p_identify(question):
    return (f"Question about this image: {question.strip()}\n"
            "Name the single most specific culturally relevant item, dish, landmark, garment, object, person or "
            "practice that this question is about. Reply with its name only (at most 8 words), in English.")


def p_with_hint(question, track, hint, words=20):
    return (f"{question.strip()}\n"
            f"A first look at the image identified: \"{cap_words(hint, 20)}\". Use it only if it matches what you see.\n"
            f"Answer in {V[track]}, in one complete sentence of about {words} words. Name the specific item, place "
            "or practice and give the key cultural point. No lists, no markdown.")


# ----------------------------------------------------------------------------- translation (text only)
def p_translate_zero(en_answer, track):
    return (f"Translate the following English answer into {V[track]}. Keep the meaning and every name exactly; write "
            "it the way a native speaker would, as one fluent answer. Output only the translation.\n\n"
            f"English: {en_answer.strip()}\n{V[track]}:")


def p_translate_fewshot(en_answer, track, pairs):
    shots = "\n\n".join(f"English: {cap_words(e, 70)}\n{V[track]}: {cap_words(t, 70)}" for e, t in pairs)
    return (f"Translate English answers into {V[track]}. Follow the style, wording and length of the examples. "
            "Keep every name and fact. Output only the translation.\n\n"
            f"{shots}\n\nEnglish: {en_answer.strip()}\n{V[track]}:")


def p_pivot_vlm(question, track, en_answer, pairs):
    shots = "\n\n".join(f"English: {cap_words(e, 70)}\n{V[track]}: {cap_words(t, 70)}" for e, t in pairs)
    return ("Examples of English answers and their reference versions in "
            f"{V[track]} (same facts, same length, reference style):\n\n{shots}\n\n"
            f"Question about the image: {question.strip()}\n"
            f"A draft answer in English: \"{cap_words(en_answer, 70)}\"\n"
            f"Check the draft against the image, then write the final answer in {V[track]} in the style of the "
            "reference versions above, keeping the draft's facts and length. Output only the answer.")
