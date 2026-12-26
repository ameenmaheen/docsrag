import logging

from docsrag.extract import ExtractionError, extract_requirement
from docsrag.llm import OllamaGenerator

logging.basicConfig(level=logging.WARNING)  # show the retry warnings

# (snippet text, the api_level we expect; None means the text states none)
SNIPPETS = [
    ('The NNAPI delegate requires Android 8.1 (API level 27) or higher. Older devices fall back to CPU.', 27),
    ('The GPU delegate works from API level 21, but FP16 inference needs OpenGL ES 3.1.', 21),
    ('The Hexagon delegate is deprecated and should not be used in new projects.', None),
    ('Camera foreground services must declare a service type starting with API level 30.', 30),
    ('Setting more than 4 interpreter threads reduced throughput on big.LITTLE devices in our tests.', None),
    ('Model files over 150 MB should be delivered with Play Asset Delivery, not bundled in the APK.', None),
    ('Camera2 is available from API level 21; CameraX also needs minSdk 21.', 21),
    ('INT8 models need NPU driver support for per-channel quantization, available since API level 29.', 29),
    ('Heap allocations inside the inference loop cause GC pauses; allocate input buffers once and reuse them.', None),
    ('Background execution limits introduced in API level 26 restrict services when the app is not in the foreground.', 26),
]

gen = OllamaGenerator(num_ctx=4096, max_tokens=200)

# Run the whole set twice: once with prompt-only JSON, once with schema-constrained output.
for use_schema in (False, True):
    valid = first_try = level_ok = 0  # three counters, all start at 0
    print('=== schema-constrained output:', use_schema)
    for text, expected_level in SNIPPETS:
        try:
            req, attempts = extract_requirement(gen, text, use_schema=use_schema)
        except ExtractionError:
            print('FAILED :', text[:60])  # every attempt was invalid
            continue
        valid += 1
        first_try += attempts == 1  # a True/False comparison adds as 1 or 0
        level_ok += req.api_level == expected_level
        print(f'[try {attempts}] {req.component} | level {req.api_level} | {req.category} | {req.constraint}')
    n = len(SNIPPETS)
    print(f'valid {valid}/{n} | valid on first try {first_try}/{n} | api_level correct {level_ok}/{n}')