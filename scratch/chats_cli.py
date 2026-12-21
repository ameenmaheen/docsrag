from docsrag.chat import Conversation

from docsrag.llm import OllamaGenerator

NUM_CTX = 2048
REPLY_RESERVE = 300

gen = OllamaGenerator(num_ctx=NUM_CTX, max_tokens=REPLY_RESERVE)
conv = Conversation(
    system='You are a concise assistant for Android and edge ML engineers.',
    max_context_tokens=NUM_CTX,
    reply_reserve=REPLY_RESERVE,
)

print('Commands: /quit  /reset  /history')
session_in = 0
session_out = 0

while True:
    try:
        user = input('you> ').strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not user:
        continue
    if user == '/quit':
        break
    if user == '/reset':
        conv.turns.clear()
        print('(history cleared)')
        continue
    if user == '/history':
        for msg in conv.window().messages:
            role, text = msg['role'], msg['content']
            print(f'{role:9} {text[:70]}')
        continue

    conv.add_user(user)
    window = conv.window()
    print('bot> ', end='', flush=True)
    result = None
    reply = []
    try:
        for event in gen.stream_chat(window.messages, temperature=0.3):
            if event.result is not None:
                result = event.result
            else:
                reply.append(event.text)
                print(event.text, end='', flush=True)
    except ConnectionError as exc:
        print(f'(could not reach Ollama: {exc})')
        conv.turns.pop()
        continue
    print()
    conv.add_assistant(''.join(reply))
    session_in += result.prompt_tokens
    session_out += result.completion_tokens
    print(
        f'  [prompt {result.prompt_tokens} (est {window.est_tokens}) | '
        f'out {result.completion_tokens} | first token {result.ttft_s:.2f}s | '
        f'{result.tokens_per_s:.0f} tok/s | dropped {window.dropped} turns | '
        f'session {session_in} in / {session_out} out]'
    )