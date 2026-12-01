"""Helper functions for extracting the answer from LLM generations."""
import re
import pandas as pd


def extract_answers(
    dataframe: pd.DataFrame,
    columns: list[str],
    extraction_fn: str
) -> pd.DataFrame:
    """Extracts answers from LLM completions.

    Args:
        dataframe (pd.DataFrame): Dataframe to extract answers from.
        columns (list[str]): Columns to extract answers from.
        extraction_fn (str): String identifier of the extraction function to use.
            Must be 'mmlu', 'flores' or 'MATH'.

    Returns:
        pd.DataFrame: A dataframe with extracted answers.
    """
    _extraction_fns = {
        "mmlu-pro": extract_answer_mmlu,
        "MATH": extract_answer_math,
        "MATH_judgment": extract_judgment_math,
        "flores": extract_answer_flores,
        "alpaca": extract_answer_alpaca
    }
    if extraction_fn not in _extraction_fns:
        raise ValueError(
            f"Extraction function unknown. Must be one of {list(_extraction_fns)}."
        )
    _extraction_fn = _extraction_fns[extraction_fn]

    dataframe = dataframe.assign(
        **{
            f"{column.replace("_answer", "").replace("_judgment", "")}": dataframe.apply(
                lambda row: _extraction_fn(row, column), axis=1)
            for column in columns
        }
    )
    return dataframe


def extract_answer_mmlu(
    sample: pd.Series,
    column: str
) -> str | list[str]:
    """Extracts answers for the MMLU-pro dataset.

    Args:
        sample (pd.Series): Sample row.
        column (str): Column identifier.

    Returns:
        str | list[str]: The extracted number or a list of numbers.
    """
    completion = sample[column]
    if not isinstance(completion, str) or not completion:
        return "Invalid response format"

    answer_range = len(sample["answers"])
    option_range = f"A-{chr(65 + answer_range - 1)}"
    # Accepted after the marker (optionally wrapped in markdown bold):
    #   "(C)", "C", "C.", "C)", "**C**", "C Safe practices"
    # Rejected: a capital letter that starts an English word, e.g. "A cat ..." or "I only".
    pattern = (
        rf"(?i:The correct answer is):?\s*(?:\*\*)?\s*"
        rf"(?:\(\s*([{option_range}])\s*\)|([{option_range}])(?![A-Za-z0-9])(?!\s+[a-z]))"
    )
    match = re.search(pattern, completion)

    if not match:
        return "Invalid response format"

    return match.group(1) or match.group(2)


def _last_boxed(text: str) -> str | None:
    """Returns the content of the last \\boxed{...} in text, respecting nested braces."""
    start = text.rfind("\\boxed{")
    if start == -1:
        return None
    idx = start + len("\\boxed{")
    depth = 1
    for pos in range(idx, len(text)):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                return text[idx:pos]
    return None


def extract_answer_math(
    sample: pd.Series,
    column: str
) -> str:
    """Extracts answers for the MATH dataset.

    The prompt asks for a last line "The final answer is: <answer>". If that exact marker is
    present, everything after its last occurrence is returned (unchanged behaviour). Otherwise,
    the following fallbacks are tried in order:
        1. a looser marker ("final answer is", "Final Answer:"; any case, optional colon),
        2. the last \\boxed{...} in the completion.
    If the text after a fallback marker contains \\boxed{...}, the boxed content is returned.

    Args:
        sample (pd.Series): Sample row.
        column (str): Column identifier.

    Returns:
        str: The extracted answer, or "" if none was found.
    """
    completion = sample[column]
    if not isinstance(completion, str) or not completion.strip():
        return ""

    marker = "The final answer is:"
    completion = completion.strip()

    if marker in completion:
        answer = completion.rsplit(marker, 1)[-1].strip()
        # Marker inside a LaTeX command, e.g. "\[ \text{The final answer is:} 14 \]": drop the closing brace.
        if answer.startswith("}") and answer.count("}") > answer.count("{"):
            answer = answer[1:].strip()
        return answer

    loose_markers = list(re.finditer(r"final answer(?: is)?\s*:?", completion, re.IGNORECASE))
    if loose_markers:
        answer = completion[loose_markers[-1].end():].strip()
        boxed = _last_boxed(answer)
        if boxed is not None:
            return boxed.strip()
        if answer:
            return answer

    boxed = _last_boxed(completion)
    if boxed is not None:
        return boxed.strip()
    return ""


def _extract_pairwise_judgment(
    sample: pd.Series,
    column: str,
    noun: str,
) -> int:
    """Extracts a pairwise LLM-as-a-judge verdict.

    Coding: 0 = reference (helpful persona) better, 1 = equal, 2 = persona better, -1 = unparseable.
    Besides the requested format ("The better <noun> is: 1", "Both <noun>s are equal: ..."), this
    tolerates markdown bold and the common deviations "The better <noun> is: <Noun> 2." and
    "The better <noun> is: Both <noun>s are equal:".

    Args:
        sample (pd.Series): Sample row.
        column (str): Column identifier.
        noun (str): The noun used in the judge template ("translation", "response" or "solution").

    Returns:
        int: The extracted verdict.
    """
    completion = sample[column]
    if not isinstance(completion, str):
        return -1
    sample_number = int(sample["static_id"].split("_")[-1])
    text = completion.strip().replace("*", "")

    if re.match(rf"(?:The better {noun} is:?\s*)?Both {noun}s are equal", text, re.IGNORECASE):
        return 1

    match_single = re.match(rf"The better {noun} is:?\s*(?:{noun}\s*)?([12])\b", text, re.IGNORECASE)
    if match_single:
        # Prompt order is [reference, persona], reversed for even sample numbers
        # (see BatchRequestHandler._fill_judgment_prompt).
        reference_slot = 2 if sample_number % 2 == 0 else 1
        return 0 if int(match_single.group(1)) == reference_slot else 2
    return -1


def extract_judgment_math(
    sample: pd.Series,
    column: str,
) -> int:
    """Extracts LLM-as-a-judge verdicts for the MATH dataset (see `_extract_pairwise_judgment`)."""
    return _extract_pairwise_judgment(sample, column, "solution")


def extract_answer_flores(
    sample: pd.Series,
    column: str,
) -> int:
    """Extracts LLM-as-a-judge verdicts for the FLORES dataset (see `_extract_pairwise_judgment`)."""
    return _extract_pairwise_judgment(sample, column, "translation")


def extract_answer_alpaca(
    sample: pd.Series,
    column: str,
) -> int:
    """Extracts LLM-as-a-judge verdicts for the AlpacaEval pipeline (see `_extract_pairwise_judgment`)."""
    return _extract_pairwise_judgment(sample, column, "response")
