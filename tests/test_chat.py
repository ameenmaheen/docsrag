from docsrag.chats import Conversation, estimate_tokens


def test_estimate_tokens_grows_with_length():
    assert estimate_tokens('a' * 400) > estimate_tokens('a' * 40)


def test_system_prompt_comes_first():
    conv = Conversation(system='be brief')
    conv.add_user('hi')
    msgs = conv.window().messages
    assert msgs[0] == {'role': 'system', 'content': 'be brief'}
    assert msgs[1] == {'role': 'user', 'content': 'hi'}


def test_short_history_is_kept_whole():
    conv = Conversation(max_context_tokens=2000, reply_reserve=200)
    conv.add_user('hi')
    conv.add_assistant('hello')
    conv.add_user('how are you?')
    window = conv.window()
    assert window.dropped == 0
    assert len(window.messages) == 3


def test_old_turns_are_dropped_when_over_budget():
    conv = Conversation(max_context_tokens=300, reply_reserve=100)
    for _ in range(10):
        conv.add_user('question ' + 'x' * 200)
        conv.add_assistant('answer ' + 'y' * 200)
    conv.add_user('latest question')
    window = conv.window()
    assert window.dropped > 0
    assert window.messages[-1]['content'] == 'latest question'
    assert window.est_tokens <= conv.max_context_tokens - conv.reply_reserve


def test_latest_message_is_always_kept():
    conv = Conversation(max_context_tokens=50, reply_reserve=10)
    conv.add_user('z' * 1000)
    assert len(conv.window().messages) == 1


def test_window_never_starts_with_an_assistant_turn():
    conv = Conversation(max_context_tokens=200, reply_reserve=50)
    conv.add_user('q1 ' + 'x' * 600)
    conv.add_assistant('a1 ' + 'y' * 100)
    conv.add_user('q2')
    window = conv.window()
    assert window.messages[0]['role'] == 'user'
    assert window.messages[0]['content'] == 'q2'


def test_full_history_is_never_modified_by_trimming():
    conv = Conversation(max_context_tokens=100, reply_reserve=20)
    for i in range(6):
        conv.add_user('q' + str(i) + ' ' + 'x' * 100)
        conv.add_assistant('a' + str(i) + ' ' + 'y' * 100)
    before = len(conv.turns)
    conv.window()
    assert len(conv.turns) == before