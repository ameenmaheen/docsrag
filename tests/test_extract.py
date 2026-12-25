import json

import pytest

from docsrag.extract import ExtractionError, clean_json, extract_requirement
from docsrag.llm import GenerationResult

FENCE = '`' * 3  # three backticks, built here so the code block above stays intact

# one valid answer, written with json.dumps so we do not type JSON quotes by hand
GOOD = json.dumps({'component': 'NNAPI', 'api_level': 27, 'constraint': 'needs Android 8.1','category': 'compatibility'})


def make_result(text):
    # wrap a text in a GenerationResult, the way a real generator would
    return GenerationResult(
        text=text, model='m', prompt_tokens=1, completion_tokens=1,
        latency_s=0.1, load_s=0.0, tokens_per_s=10.0, stop_reason='stop',
    )


class ScriptedGenerator:
    # A fake Generator: returns the prepared answers one by one and records what it received.
    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []
        self.schemas = []

    def generate(self, prompt, system=None, temperature=0.0, *, seed=None,
                 stop=None, max_tokens=None, json_schema=None):
        self.prompts.append(prompt)
        self.schemas.append(json_schema)
        return make_result(self.answers.pop(0))


@pytest.mark.parametrize(
    'raw',
    [
        GOOD,                                         # already clean
        FENCE + 'json\n' + GOOD + '\n' + FENCE,        # wrapped in a code fence
        'Here is the result: ' + GOOD + ' Hope it helps!',  # prose around it
    ],
)
def test_clean_json_returns_the_object_only(raw):
    assert clean_json(raw) == GOOD


def test_valid_answer_on_first_try():
    gen = ScriptedGenerator([GOOD])
    req, attempts = extract_requirement(gen, 'snippet')
    assert attempts == 1
    assert req.component == 'NNAPI'
    assert req.api_level == 27


def test_null_api_level_is_accepted():
    answer = json.dumps({'component': 'X', 'api_level': None, 'constraint': 'c', 'category': 'other'})
    req, _ = extract_requirement(ScriptedGenerator([answer]), 'snippet')
    assert req.api_level is None


def test_retry_after_invalid_json_includes_the_error():
    gen = ScriptedGenerator(['not json at all', GOOD])
    req, attempts = extract_requirement(gen, 'snippet')
    assert attempts == 2
    assert 'not json at all' in gen.prompts[1]  # the retry shows the bad answer
    assert 'invalid' in gen.prompts[1]          # and says what was wrong


def test_wrong_type_triggers_a_retry():
    bad = json.dumps({'component': 'X', 'api_level': 'twenty-seven', 'constraint': 'c','category':'None'})
    gen = ScriptedGenerator([bad, GOOD])
    _, attempts = extract_requirement(gen, 'snippet')
    assert attempts == 2


def test_gives_up_after_max_attempts():
    gen = ScriptedGenerator(['nope', 'nope', 'nope'])
    with pytest.raises(ExtractionError):
        extract_requirement(gen, 'snippet', max_attempts=3)
    assert len(gen.prompts) == 3  # it really tried three times


def test_schema_is_sent_only_when_requested():
    off = ScriptedGenerator([GOOD])
    extract_requirement(off, 'snippet')
    assert off.schemas == [None]

    on = ScriptedGenerator([GOOD])
    extract_requirement(on, 'snippet', use_schema=True)
    assert 'component' in on.schemas[0]['properties']