"""Bounded multi-ticket evaluation requests to the loopback local-model server."""
import json
import hashlib
from time import perf_counter
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from uuid import uuid4
from backend.observation.tracing import best_effort, _configuration, _run
from backend.observation import store
from backend.evaluation.batching import pack, parse_results, instructions
from backend.evaluation.config import ModelLimits
from backend.llms.gemini import configured_categories
from backend.llms.local import DEFAULT_LOCAL_ENDPOINT, DEFAULT_LOCAL_MODEL
from backend.llms.retry import LLMError
from backend.evaluation.cancel import EvaluationCancelled

# Conservative operational budgets; not claims about the model's official limits.
LIMITS = ModelLimits(context_tokens=8192, output_tokens=4096, max_tickets=None,
                     input_budget=5000, answer_tokens_per_ticket=80, reserve_tokens=1024)


def run(tickets, method, env, pause, progress=None, stop_on_error=False, request_outcome=None):
    endpoint = env.get('LOCAL_LLM_ENDPOINT', DEFAULT_LOCAL_ENDPOINT)
    parsed = urlsplit(endpoint)
    if parsed.scheme != 'http' or parsed.hostname not in ('127.0.0.1', 'localhost') or not parsed.port or parsed.path != '/v1/chat/completions' or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('Local batch endpoint must be a loopback chat-completions URL')
    model = env.get('LOCAL_LLM_MODEL', DEFAULT_LOCAL_MODEL)
    categories = configured_categories(env.get('LLM_CATEGORIES', ''))
    prompt = instructions('local', method['prompt_version'], categories)
    batches = list(pack(tickets, prompt, LIMITS))
    timeout = float(env.get('LOCAL_LLM_TIMEOUT_SECONDS', '120'))
    if not 1 <= timeout <= 600:
        raise ValueError('Invalid local batch timeout')
    results = []
    state = _run.get() or {}
    execution_id = state.get('id') or uuid4().hex
    attempts = 0
    initial_requests = 0
    completed = 0
    terminal_errors = 0
    def emit():
        if progress:
            progress({'completed':completed, 'total':len(tickets), 'batches':len(batches),
                      'requests':attempts, 'retries':max(0, attempts-initial_requests), 'errors':terminal_errors,
                      'metadata_requests':0, 'limits_source':'local conservative configuration'})
    def classify(items, attempt=1):
        nonlocal attempts, completed, terminal_errors
        attempts += 1
        emit()
        body = {'model':model, 'stream':False, 'temperature':0,
                'max_tokens':min(LIMITS.output_tokens, 128 + len(items)*LIMITS.answer_tokens_per_ticket),
                'messages':[{'role':'system','content':prompt},
                            {'role':'user','content':json.dumps({'tickets':items},ensure_ascii=False)}]}
        from backend.llms.inference import apply
        body = apply("local", model, body)
        request = Request(endpoint, data=json.dumps(body).encode('utf-8'),
                          headers={'Content-Type':'application/json'}, method='POST')
        observation = best_effort(_configuration, 'evaluation')
        ident = uuid4().hex
        run_id = execution_id
        ticket_ids = [tickets[int(item['id'])].get('ticket_id') for item in items]
        run_metadata = {**state.get('metadata', {}), 'run_kind':'loop' if len(tickets)>1 else 'single',
                        'ticket_count':len(tickets), 'batch':True,
                        'prompt_version':method['prompt_version'], 'batch_size':len(items),
                        'ticket_ids':ticket_ids, 'call_id':ident, 'attempt_number':1,
                        'model':model, 'endpoint':endpoint,
                        'prompt_sha256':hashlib.sha256(json.dumps(prompt,sort_keys=True).encode()).hexdigest(),
                        'request_bytes':len(request.data)}
        started = perf_counter()
        if observation:
            best_effort(store.start, observation, ident=ident, source='evaluation', provider='local',
                        model=model, request={**body, 'tickets':items, 'prompt_version':method['prompt_version'],
                        'batch_size':len(items), '_observation':run_metadata},
                        run_id=run_id, created_at=store.timestamp())
            if state:
                state['recorded'] = True
        envelope = None
        try:
            with urlopen(request, timeout=timeout) as response:
                envelope = json.load(response)
            choice = envelope['choices'][0]
            if choice.get('finish_reason') != 'stop':
                raise LLMError('Incomplete local batch generation')
            content = choice['message']['content'].strip().replace('<|im_end|>', '').strip()
            if content.startswith('```'):
                content = content.split('\n',1)[1].rsplit('```',1)[0].strip()
            answers = parse_results(json.loads(content), items, categories)
            if observation:
                best_effort(store.finish, observation, ident,
                            {**envelope, 'results':[{'id':item['id'],'category':category,'confidence':confidence}
                                        for item,(category,confidence) in zip(items,answers)],
                             'usage':envelope.get('usage',{}),
                             '_observation':{'duration_seconds':round(perf_counter()-started,4)}},
                            None, store.timestamp())
            completed += len(items)
            emit()
            return [(category,confidence,'local:'+model+':batch-v1','') for category,confidence in answers]
        except EvaluationCancelled:
            raise
        except Exception as exc:
            if isinstance(exc, HTTPError):
                reason = f'Local runtime returned HTTP {exc.code}'
                try:
                    raw = exc.read(65537)
                    if len(raw) <= 65536:
                        envelope = json.loads(raw)
                except (OSError, ValueError):
                    pass
            elif isinstance(exc, LLMError):
                reason = str(exc)[:250]  # Validation errors contain no customer text.
            elif isinstance(exc, TimeoutError):
                reason = 'Local batch request timed out'
            elif isinstance(exc, (URLError, OSError)):
                reason = 'Local batch connection failed'
            elif isinstance(exc, json.JSONDecodeError):
                reason = 'Local batch response was not valid JSON'
            else:
                reason = 'Local batch response had an invalid structure'
            if observation:
                captured = dict(envelope) if isinstance(envelope, dict) else None
                if captured is not None:
                    captured['_observation'] = {'duration_seconds':round(perf_counter()-started,4)}
                best_effort(store.finish, observation, ident, captured,
                            {'type':type(exc).__name__, 'message':reason,
                             '_observation':{'duration_seconds':round(perf_counter()-started,4)}}, store.timestamp())
            if stop_on_error:
                # Three total attempts for this exact batch. Never split into
                # more requests or continue to the next batch on a failed test.
                if attempt < 3:
                    pause(0.5 * (2 ** (attempt - 1)))
                    return classify(items, attempt + 1)
                completed += len(items)
                terminal_errors += len(items)
                emit()
                return [('FEHLER', 0.0, 'local:' + model + ':batch-v1', reason)
                        for _ in items]
            # Legacy direct-run behavior: split incomplete groups to rescue
            # valid tickets; dashboard tests instead use stop_on_error.
            if len(items)>1:
                middle=len(items)//2
                return classify(items[:middle])+classify(items[middle:])
            completed += 1
            terminal_errors += 1
            emit()
            return [('FEHLER',0.0,'local:'+model+':batch-v1',reason)]
    emit()
    for number, items in enumerate(batches, start=1):
        initial_requests += 1
        first_attempt = attempts
        answers = classify(items)
        results.extend(answers)
        if request_outcome is not None:
            failed = next((row[3] for row in answers if row[3]), None)
            request_outcome({"number": number, "status": "failed" if failed else "success",
                             "tickets": len(items), "attempts": attempts - first_attempt,
                             **({"error": str(failed)[:200]} if failed else {})})
        emit()
        if stop_on_error and any(row[3] for row in answers):
            break
    return results
