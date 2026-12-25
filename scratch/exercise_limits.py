from docsrag.extract import ExtractionError, extract_requirement
from docsrag.llm import OllamaGenerator

gen = OllamaGenerator(num_ctx=4096, max_tokens=200)
# A snippet that tempts the model to copy an impossible number
snippet = 'The feature requires API level 270 on all devices.'

try:
    req, attempts = extract_requirement(gen, snippet)  # retries happen inside this call
    print('------------------------')
    print('accepted after', attempts, 'attempt(s):', req)
except ExtractionError as exc:
    print('gave up:', exc)  # the model kept answering 270