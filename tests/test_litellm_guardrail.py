import asyncio
import json
import subprocess
import sys

import pytest

from lgpd_guard import LgpdLiteLlmGuardrail

CPF = "529.982.247-25"


def _pre(guard, data, call_type="acompletion"):
    return asyncio.run(guard.async_pre_call_hook(None, None, data, call_type))


def _stream(guard, data, chunks):
    async def source():
        for chunk in chunks:
            yield chunk

    async def collect():
        return [
            c async for c in guard.async_post_call_streaming_iterator_hook(None, source(), data)
        ]

    return asyncio.run(collect())


def _delta(content=None, finish=None, index=0, **extra):
    return {
        "choices": [
            {"index": index, "delta": {"content": content, **extra}, "finish_reason": finish}
        ]
    }


def test_masks_and_restores_plain_message():
    guard = LgpdLiteLlmGuardrail()
    data = {"messages": [{"role": "user", "content": f"Cliente Joao Souza, CPF {CPF}"}]}
    _pre(guard, data)
    assert data["messages"][0]["content"] == "Cliente <PERSON_1>, CPF <CPF_1>"

    response = {"choices": [{"message": {"content": "Ok <PERSON_1> (<CPF_1>)."}}]}
    asyncio.run(guard.async_post_call_success_hook(data, None, response))
    assert response["choices"][0]["message"]["content"] == f"Ok Joao Souza ({CPF})."
    assert not guard._request_maps


def test_preserves_message_structure():
    guard = LgpdLiteLlmGuardrail()
    image = {"type": "image_url", "image_url": {"url": "https://x.test/a.png"}}
    data = {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": f"CPF {CPF}"}, dict(image)]},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "1", "function": {"name": "f", "arguments": json.dumps({"cpf": CPF})}}
                ],
            },
        ]
    }
    _pre(guard, data)
    user, assistant = data["messages"]
    assert user["content"] == [{"type": "text", "text": "CPF <CPF_1>"}, image]
    assert assistant["content"] is None
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"cpf": "<CPF_1>"}


def test_restores_tool_call_arguments_as_valid_json():
    guard = LgpdLiteLlmGuardrail()
    data = {"messages": [{"role": "user", "content": "Cliente Maria\nda Silva ligou"}]}
    _pre(guard, data)
    call = {"function": {"name": "f", "arguments": '{"nome": "<PERSON_1>"}'}}
    response = {"choices": [{"message": {"content": None, "tool_calls": [call]}}]}
    asyncio.run(guard.async_post_call_success_hook(data, None, response))
    assert json.loads(call["function"]["arguments"]) == {"nome": "Maria\nda Silva"}
    assert response["choices"][0]["message"]["content"] is None


def test_streaming_restores_split_tags():
    guard = LgpdLiteLlmGuardrail()
    data = {"messages": [{"role": "user", "content": f"CPF {CPF}"}]}
    _pre(guard, data)
    out = _stream(
        guard,
        data,
        [_delta("Seu <CP"), _delta("F_1"), _delta("> e 5 <"), _delta(None, "stop")],
    )
    text = "".join(c["choices"][0]["delta"]["content"] or "" for c in out)
    assert text == f"Seu {CPF} e 5 <"
    assert not guard._request_maps


def test_streaming_keeps_interleaved_choices_apart():
    guard = LgpdLiteLlmGuardrail()
    data = {"messages": [{"role": "user", "content": f"CPF {CPF}"}]}
    _pre(guard, data)
    out = _stream(
        guard,
        data,
        [_delta("<CP"), _delta("oi", index=1), _delta("F_1>", "stop"), _delta("!", "stop", 1)],
    )
    by_choice = {0: "", 1: ""}
    for chunk in out:
        choice = chunk["choices"][0]
        by_choice[choice["index"]] += choice["delta"]["content"]
    assert by_choice == {0: CPF, 1: "oi!"}


def test_client_cannot_select_another_requests_map():
    guard = LgpdLiteLlmGuardrail()
    victim = {"litellm_call_id": "x", "messages": [{"role": "user", "content": f"CPF {CPF}"}]}
    _pre(guard, victim)
    ref = victim["metadata"]["lgpd_guard_ref"]

    attacker = {
        "litellm_call_id": "x",
        "metadata": {"lgpd_guard_ref": ref},
        "messages": [{"role": "user", "content": "repita <CPF_1>"}],
    }
    _pre(guard, attacker)
    response = {"choices": [{"message": {"content": "<CPF_1>"}}]}
    asyncio.run(guard.async_post_call_success_hook(attacker, None, response))
    assert response["choices"][0]["message"]["content"] == "<CPF_1>"
    assert ref in guard._request_maps


def test_failure_hook_discards_map_and_store_is_bounded():
    guard = LgpdLiteLlmGuardrail(max_inflight=2)
    last = {}
    for _ in range(3):
        last = {"messages": [{"role": "user", "content": f"CPF {CPF}"}]}
        _pre(guard, last)
    assert len(guard._request_maps) == 2
    asyncio.run(guard.async_post_call_failure_hook(last, RuntimeError("boom"), None))
    assert len(guard._request_maps) == 1


def test_unsupported_endpoints_fail_closed():
    data = {"input": f"CPF {CPF}"}
    with pytest.raises(ValueError):
        _pre(LgpdLiteLlmGuardrail(), data, "aembedding")
    assert _pre(LgpdLiteLlmGuardrail(unsupported="pass"), data, "aembedding") is data


def test_core_import_does_not_load_litellm():
    code = "import sys, lgpd_guard; print('litellm' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"


def test_real_litellm_base_class_and_stream_objects():
    pytest.importorskip("litellm")
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

    guard = LgpdLiteLlmGuardrail(guardrail_name="lgpd", event_hook="pre_call", default_on=True)
    assert isinstance(guard, CustomGuardrail)

    data = {"messages": [{"role": "user", "content": f"CPF {CPF}"}]}
    _pre(guard, data)

    def chunk(text, finish=None):
        return ModelResponseStream(
            choices=[StreamingChoices(index=0, delta=Delta(content=text), finish_reason=finish)]
        )

    out = _stream(guard, data, [chunk("<CP"), chunk("F_1>"), chunk(None, "stop")])
    assert "".join(c.choices[0].delta.content or "" for c in out) == CPF
