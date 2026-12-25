from __future__ import annotations

import logging
from typing import Annotated, Literal

from pydantic import BaseModel, Field, ValidationError

from docsrag.llm import (
    Generator,  # only the interface: this module works with any generator
)

log = logging.getLogger(__name__)

ApiLevel = Annotated[int, Field(ge=1,le=40)]


class Requirement(BaseModel):
    # The shape of one extracted fact. The descriptions end up in the JSON schema,
    # so they also guide the model when we use schema-constrained output.
    component: str = Field(description='Android or ML component the text is about, e.g. NNAPI')
    # int | None means: an integer, or null when the text states no API level.
    # There is no default, so the model must write the key (with null if unknown).
    api_level: ApiLevel | None = Field(description='Minimum Android API level, or null if not stated')
    constraint: str = Field(description='The key limit or requirement, in one short sentence')
    category : Literal['performance', 'memory', 'power', 'compatibility', 'other'] = Field(
        description='What kind of constraint this is')


class ExtractionError(Exception):
    # Raised when every attempt produced invalid output.
    pass


SYSTEM = (
    'You extract facts from Android and edge-ML documentation. '
    'Reply with ONE JSON object and nothing else. '
    'Keys: component (string), api_level (integer or null), constraint (string).'
    'category (one of: performance, memory, power, compatibility, other).'
)


def clean_json(raw: str) -> str:
    # Models often wrap JSON in code fences or add a sentence around it.
    # Keep only the text from the first { to the last } and drop everything else.
    start, end = raw.find('{'), raw.rfind('}')
    if start == -1 or end < start:
        return raw  # no braces found: return as is and let validation report the problem
    return raw[start : end + 1]


def describe_errors(exc: ValidationError) -> str:
    # Turn pydantic’s error into one short line the model can understand.
    parts = []
    for err in exc.errors():
        # loc is the path to the bad field; it is empty when the JSON itself is broken
        field = '.'.join(str(p) for p in err['loc']) or 'JSON'
        parts.append(field + ': ' + err['msg'])
    return '; '.join(parts)


def extract_requirement(
    gen: Generator,
    snippet: str,
    max_attempts: int = 3,
    use_schema: bool = False,
) -> tuple[Requirement, int]:
    # Returns the validated Requirement and the number of attempts it took.
    # Level 3 (schema-constrained) is only switched on when use_schema is True.
    schema = Requirement.model_json_schema() if use_schema else None
    base_prompt = 'Extract the fields from this documentation snippet.\n\nSnippet:\n' + snippet
    prompt = base_prompt
    last_problem = ''

    for attempt in range(1, max_attempts + 1):
        # Temperature 0: we want the most likely answer, and repeatable behavior.
        result = gen.generate(prompt, system=SYSTEM, temperature=0.0, json_schema=schema)
        try:
            # Parse the JSON text AND check it against the Requirement shape in one step.
            # Broken JSON, missing keys and wrong types all raise ValidationError.
            requirement = Requirement.model_validate_json(clean_json(result.text))
            return requirement, attempt
        except ValidationError as exc:
            last_problem = describe_errors(exc)
            log.warning('attempt %d invalid: %s', attempt, last_problem)
            # Build a NEW prompt that shows the model its mistake. The same prompt
            # at temperature 0 would just repeat the same wrong answer.
            prompt = (
                base_prompt
                + '\n\nYour previous answer was invalid:\n' + result.text
                + '\n\nProblems: ' + last_problem
                + '\n\nReturn corrected JSON only.'
            )

    raise ExtractionError('no valid output after ' + str(max_attempts) + ' attempts: ' + last_problem)