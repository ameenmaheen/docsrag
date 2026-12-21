import logging

from docsrag.llm import OllamaGenerator

logging.basicConfig(level=logging.INFO)

NEEDLE = 'The secret code is 7342.'
FILLER = 'Quantization reduces model size and speeds up inference on mobile devices. ' * 60
QUESTION = 'What is the secret code? Reply with the number only.'

PROMPTS = {
    'needle first': NEEDLE + ' ' + FILLER + QUESTION,
    'needle last': FILLER + NEEDLE + ' ' + QUESTION,
}

for num_ctx in (512, 4096):
    gen = OllamaGenerator(num_ctx=num_ctx, max_tokens=20)
    for name, prompt in PROMPTS.items():
        r = gen.generate(prompt)
        print(f'num_ctx={num_ctx:5} {name:13} prompt_tokens={r.prompt_tokens:5} answer={r.text.strip()!r}')