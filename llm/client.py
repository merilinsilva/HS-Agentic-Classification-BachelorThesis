"""
This script handles the LLM call, deciding if it goes through the fixed pipline, or agent,
what model is used, the verification, and the cost per call.
"""

######IMPORTS
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from openai import AzureOpenAI, OpenAI
#############

base_path = Path(__file__).resolve().parents[1]  # repository root, derived from this file's location
load_dotenv(base_path / ".env")

# Since for most models it is the same endpoint, i define it here
azure_endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
azure_key = os.environ["AZURE_OPENAI_API_KEY"]

# One of the models is Qwen, which i will run on a local llama.cpp server
local_url= os.environ["QWEN_LOCAL_URL"]

# Here, I define each model that I will be using and their prices in and out
models = {
    "gpt": {
        "provider": "azure",
        "deployment": os.environ["GPT_DEPLOYMENT"],
        "model_version": os.environ["GPT_MODEL_VERSION"],
        "reasoning": True,
        "price_in": 2.08,
        "price_out": 12.46,
    },
    "deepseek": {
        "provider":"azure",
        "deployment": os.environ["DEEPSEEK_DEPLOYMENT"],
        "model_version": os.environ["DEEPSEEK_MODEL_VERSION"],
        "reasoning": True,
        "price_in": 0.24905,
        "price_out": 0.99619,
    },
    "kimi": {
            "provider":"azure",
            "deployment": os.environ["KIMI_DEPLOYMENT"],
            "model_version": os.environ["KIMI_MODEL_VERSION"],
            "reasoning": True,
            "price_in": 0.788643,
            "price_out": 3.320601,
    },
    # I add the same local model once with thinking on and once off
    "qwen": {
                "provider":"local",
                "deployment": "Qwen3.5-35B-A3B",
                "model_version": "UD-Q4_K_XL (unsloth GGUF)",
                "reasoning": False,
                "thinking": False,
                "price_in": 0.0,
                "price_out": 0.0,
                # sampling recommended by Qwen for non-thinking mode, but greedy decoding is discouraged: https://huggingface.co/Qwen/Qwen3.5-35B-A3B
                "sampling": {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5, "extra": {"top_k": 20}},
    },
}

# I define a default model
default_model = os.environ.get("DEFAULT_MODEL", "gpt")

# Here I collect the clients
_clients = {}

def _get_client(model:str):
    """
    This function returns the API client for a given model, which is created once and then reused
    """
    # unknown model
    if model not in models:
        raise ValueError(f"The models need to one of these: {models}")
    provider = models[model]["provider"]
    # Not yet saved
    if provider not in _clients:
        if provider == "azure":
            _clients[provider] = AzureOpenAI(azure_endpoint=azure_endpoint, api_key=azure_key, api_version="2024-10-21", max_retries=8, timeout=1000)
        # gwen model
        else:
            # I learned that llama.ccp doesnt check the key, but SDK requires one
            _clients[provider] = OpenAI(base_url=local_url, api_key="local", max_retries=8, timeout=1000)

    if not models[model]["deployment"]:
        raise ValueError(f"No deployment found for {model}")
    return _clients[provider]

# dataclass is a shortcut that automatically generates boileplate code, such as __init__, for a class meant to store data
# https://docs.python.org/3/library/dataclasses.html
@dataclass
class ToolCall:
    """
    This class stores one tool call requested by the model, with the arguments parsed from JSON
    """
    id: str
    name: str
    arguments: dict
    raw_arguments: str
    parse_error: str | None = None

@dataclass
class LLMResponse:
    """
    This class stores what the LLM returns (for loggers or runners)
    """
    content: str | None
    # field allows me to costumize how individual attributes behaves, so that i can safely create fresh mutable defaults (empty list) for each new object, so that each new LLMResponse gets a fresh list for tool_calls 
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0 # This should include reasoning tokens too
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float | None = None
    latency_s: float = 0.0
    model_key: str = "" 
    model: str = ""
    deployment: str = ""
    model_version: str = ""

    def as_message(self) -> dict:
        """
        This function defines the assistant message to append to the convo before any tool results
        """
        # Assistant Message
        message = {"role": "assistant", "content": self.content}
        # Tools
        if self.tool_calls:
            message["tool_calls"] = [{"id": t.id, "type": "function", "function": {"name": t.name, "arguments": t.raw_arguments}} for t in self.tool_calls]

        return message

    def to_log(self) -> dict:
        """
        this returns a json-serializable summary for my jsonl log later
        """
        return {
            "content": self.content,
            "tool_calls": [{"id": t.id, "name": t.name, "arguments": t.arguments, "parse_error": t.parse_error} for t in self.tool_calls],
            "finish_reason": self.finish_reason,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cached_tokens": self.cached_tokens,
            "cost_usd": self.cost_usd,
            "latency_s": self.latency_s,
            "model_key": self.model_key,
            "model": self.model,
            "deployment": self.deployment,
            "model_version": self.model_version
        }


def _parse_tool_calls(message) -> list[ToolCall]:
    """
    This function converts the sdk tool calls into my ToolCall objects
    """
    calls = []

    for tool_call in message.tool_calls or []:
        raw = tool_call.function.arguments or "{}"
        try:
            args, err = json.loads(raw), None
        # Invalid json is stored and not raised
        except json.JSONDecodeError as e:
            args, err = {}, f"Invalid JSON arguments: {e}"

        calls.append(ToolCall(tool_call.id, tool_call.function.name, args, raw, err))

    return calls

def _cost(config:dict, prompt_tokens: int, completion_tokens: int) -> float | None:
    """
    This function gets the cost of a model call in usd, reasoning tokens are counted as completion tokens and go to output
    """
    # Without model pricing information, the cost cannot be computed
    if config["price_in"] is None or config["price_out"] is None:
        return None
    return (prompt_tokens * config["price_in"] + completion_tokens * config["price_out"]) / 1_000_000

def complete(messages: list[dict], tools: list[dict] | None = None, model: str = default_model, temperature: float | None = 0.0, 
             tool_choice: str | dict | None = None, max_tokens: int | None = None, reasoning_effort: str | None = None, 
             seed: int | None = 42, response_format: dict | None = None) -> LLMResponse:
    """
    This function sends the request to the specified model and returns the LLMResponse. 
    Parameters that a model doesn't support, are left out.
    The recommended sampling settings and thinking variant are applied for qwen.
    """
    config = models[model]
    client = _get_client(model)

    params = {"model": config["deployment"], "messages": messages}
    # If there are any tools, add them
    if tools:
        params["tools"] = tools
        # Only if tools available, tool_choice available
        if tool_choice is not None:
            params["tool_choice"] = tool_choice

    if response_format is not None:
        params["response_format"] = response_format

    # qwen model
    if config["provider"] == "local":
        # use recommended sampling settings. Temp=0 can make qwen repeat itself
        samp = config["sampling"]
        params.update(temperature=samp["temperature"], top_p=samp["top_p"], presence_penalty=samp["presence_penalty"])
        # I need to put the rest in extra_body, since these are params that OpenAI SDK doesnt know but llama.cpp accepts
        params["extra_body"] = {**samp["extra"], "chat_template_kwargs": {"enable_thinking":config["thinking"]}}
        # I set a fixed seed that makes the model runs more repeatable
        if seed is not None:
            params["seed"] = seed
        # I set a cap on the answer length
        if max_tokens is not None:
            params["max_tokens"] = max_tokens

    # azure reasoning models
    else:
        # i found that reasoning models dont accept temperature, nor max_tokens
        # there is an output cap, but it's called max_completion_tokens, which includes reasoning tokens
        if max_tokens is not None:
            params["max_completion_tokens"] = max_tokens
        # Next I define how much the model should think
        if reasoning_effort is not None:
            params["reasoning_effort"] = reasoning_effort

    # Here I send the request and measure latency
    start = time.perf_counter()
    # I use ** so it unpacks the params dict into keyword arguments
    resp = client.chat.completions.create(**params) 
    latency = time.perf_counter() - start

    # The API returns a list of choices, and I want one, so the first one is taken
    choice, usage = resp.choices[0], resp.usage
    
    # Input, output tokens
    promt_t = usage.prompt_tokens if usage else 0
    completion_t = usage.completion_tokens if usage else 0

    # Now i set the detail objects for reasoning and cached tokens
    # getattr returns None if it is missing
    details_out = getattr(usage, "completion_tokens_details", None)
    details_in = getattr(usage, "prompt_tokens_details", None)

    # Finally, I pack everything into a LLMResponse
    return LLMResponse(
        content=choice.message.content, # text answer, None if only tool called
        tool_calls = _parse_tool_calls(choice.message), # requested tool calls, arguments are parsed from JSON
        finish_reason=choice.finish_reason, # why it stopped
        prompt_tokens=promt_t, # input tokens
        completion_tokens=completion_t, # out tokens
        reasoning_tokens=getattr(details_out, "reasoning_tokens", 0) or 0, # hidden thinking tokens if reported
        cached_tokens=getattr(details_in, "cached_tokens", 0) or 0, # cached tokens if reported
        cost_usd=_cost(config, promt_t, completion_t), # cost of this call 
        latency_s=latency, # second the call took
        model_key=model, # my model short name
        model=resp.model or config["deployment"], # deployment model name from api
        deployment=config["deployment"], # general deployment name
        model_version=config["model_version"], # version from .env for reproducibility
    )

if __name__ == "__main__":
    # Here is a test, where I do a short call per model and one tool call
    import sys
    root_dir = Path(__file__).resolve().parent.parent
    sys.path.append(str(root_dir))
    from tools.schema import GET_CODE
    # Test created by Claude
    for m in models:
        if m != "qwen" and m != "qwen-thinking":
            try:
                r = complete([{"role": "user", "content": "Is 854790 a valid HS 22 code? use the tool"}], tools=[GET_CODE], model=m)
                print(f"{m:15} finish={r.finish_reason:10} tools={[(t.name, t.arguments) for t in r.tool_calls]} "
                    f"tokens={r.total_tokens if hasattr(r, 'total_tokens') else r.prompt_tokens + r.completion_tokens} "
                    f"{r.latency_s:.1f}s")
            except Exception as e:
                print(f"{m:15} FAILED: {e}")