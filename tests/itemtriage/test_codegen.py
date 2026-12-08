"""Study 3 prompts: task text and signature only, never a test assertion."""

import pytest

from itemtriage import code_data, codegen

needs_tasks = pytest.mark.skipif(not code_data.TASKS.exists(), reason="run code_data.build first")

TASK = {"task_id": "mbpp/x", "dataset": "mbpp", "text": "Write a function to add two numbers.", "signature": "def add(a, b):",
        "units": [{"code": "assert add(1, 2) == 3", "form": "flat"}], "raw_tests": ["assert add(1, 2) == 3"]}


def test_prompt_with_a_test_assertion_is_refused():
    codegen.check_code_prompt(codegen.prompt(TASK), TASK)
    leaky = dict(TASK, text=TASK["text"] + "\n  assert add(1, 2) == 3")
    with pytest.raises(AssertionError, match="test assertion"):
        codegen.check_code_prompt(codegen.prompt(leaky), leaky)


@needs_tasks
def test_every_real_prompt_passes_and_has_no_assert_line():
    for t in code_data.tasks():
        text = codegen.prompt(t)
        codegen.check_code_prompt(text, t)
        assert t["entry_point"] in text


def test_extract_takes_the_first_code_block():
    assert codegen.extract("Here:\n```python\ndef f():\n    return 1\n```\nDone") == "def f():\n    return 1\n"
    assert codegen.extract("def f(): pass") == "def f(): pass\n"
