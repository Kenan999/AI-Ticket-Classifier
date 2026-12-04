"""Local ticket classification using the shared versioned prompts."""
import json
from contextlib import nullcontext
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
from backend.core.categories import PredictionResult, CATEGORY_GUIDANCE
from ..prompts import render_prompt, DEFAULT_PROMPT_VERSION
from ..retry import LLMError
from ..gemini import configured_categories
from backend.observation.tracing import (
    _run, run_scope, observed_call, begin_attempt, received, failed,
)
from .config import configured_model, configured_endpoint, DEFAULT_LOCAL_ENDPOINT

DEFAULT_LOCAL_MODEL = configured_model()


def classify_with_local(text, *, categories, model=None, timeout=30, endpoint=None,
                        observation_source="application", prompt_version=DEFAULT_PROMPT_VERSION, **_):
    scope = (nullcontext() if _run.get() is not None else
             run_scope(observation_source,run_kind="single",prompt_version=prompt_version))
    with scope:
        return _classify(text,categories=categories,model=model or configured_model(),
                         timeout=timeout,endpoint=endpoint or configured_endpoint(),
                         prompt_version=prompt_version)


@observed_call
def _classify(text, *, categories, model, timeout, endpoint, prompt_version):
    categories = configured_categories(','.join(categories))
    if not endpoint.startswith(('http://127.0.0.1:', 'http://localhost:')):
        raise LLMError('Local model endpoint must be loopback')
    # Preserve the existing classifier instructions exactly.
    instruction = render_prompt(prompt_version, "local", categories, category_guidance=CATEGORY_GUIDANCE)
    instruction += "\nConfidence must be a JSON number between 0 and 1, never a word. "
    instruction += "ORDER includes checking where an existing order is, its status and tracking; DELIVERY covers general delivery methods and timeframes."
    payload = {'model': model, 'messages': [
        {'role': 'system', 'content': instruction},
        {'role': 'user', 'content': json.dumps({'ticket': text})}], 'stream': False, 'temperature': 0, 'max_tokens': 256}
    from backend.llms.inference import apply
    payload = apply("local", model, payload)
    req = Request(endpoint, data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    attempt=begin_attempt(req,'local',1,float(timeout))
    try:
        with urlopen(req, timeout=float(timeout)) as response:
            body=response.read()
            received(attempt,body,getattr(response,'status',200),getattr(response,'headers',None))
        result=json.loads(body)
        raw=result['choices'][0]['message']['content'].strip().replace('<|im_end|>', '').strip()
        if raw.startswith('```'):
            raw=raw.split('\n',1)[1].rsplit('```',1)[0].strip()
        data=json.loads(raw)
        category,confidence=data['category'],data['confidence']
        if category not in categories or isinstance(confidence,bool) or not isinstance(confidence,(float,int)) or not 0<=confidence<=1:
            raise ValueError('Invalid classification')
        return PredictionResult(category,float(confidence),'local:'+model)
    except HTTPError as exc:
        body = exc.read(65536)
        received(attempt, body, exc.code, exc.headers, error=exc)
        raise LLMError('Local classification failed') from exc
    except (URLError,TimeoutError,OSError,ValueError,KeyError,IndexError,TypeError) as exc:
        failed(attempt,exc)
        raise LLMError('Local classification failed') from exc
