"""Observation parity for every registered model choice; all transports and stores are isolated."""
from contextlib import closing
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

from backend.llms.local_catalog import CATALOG
from backend.tests.fixtures import active_selection
from backend.observation import dashboard, store, tracing
from backend.observation.database import initialize_database, load_config
from backend.observation.integration import install_evaluation
from backend.observation.metrics import request_metrics
from backend.observation.service import create_app


class Response(BytesIO):
    status = 200
    headers = {'x-request-id': 'test-response', 'authorization': 'private'}

    def __init__(self, body):
        super().__init__(json.dumps(body).encode())


class ObservationModelParityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        active_selection(self, self.root)
        self.db = self.root / 'isolated.sqlite'
        self.wrong_db = self.root / 'wrong.sqlite'
        self.config = {
            'database': {'type': 'sqlite', 'path': str(self.wrong_db)},
            'service': {'host': '127.0.0.1', 'port': 8510},
            'recording': {'enabled': True, 'sources': ['application', 'chat', 'evaluation'],
                          'max_content_bytes': 65536},
            'pricing': {
                'gpt-4.1-mini': {'input': 0.4, 'cached_input': 0.1, 'output': 1.6},
                'gpt-4.1': {'input': 2.0, 'cached_input': 0.5, 'output': 8.0},
                'gemini-3.5-flash-lite': {'input': 0.3, 'cached_input': 0.03, 'output': 2.5},
                'gemini-3.1-flash-lite': {'input': 0.25, 'cached_input': 0.025, 'output': 1.5},
            },
        }
        self.config_path = self.root / 'config.json'
        self.config_path.write_text(json.dumps(self.config))
        override = patch.dict(os.environ, {
            'OBSERVATION_DB_PATH': str(self.db),
            'OBSERVATION_CONFIG': str(self.config_path),
        })
        override.start()
        self.addCleanup(override.stop)
        self.models = [
            ('gemini', 'gemini-3.5-flash-lite'),
            ('gemini', 'gemini-3.1-flash-lite'),
            ('openai', 'gpt-4.1-mini'),
            ('openai', 'gpt-4.1'),
        ] + [('local', item['model']) for item in CATALOG]
        self.env = {'OPENAI_API_KEY': 'test-openai', 'GEMINI_API_KEY': 'test-gemini',
                    'OPENAI_MODEL': 'gpt-4.1-mini', 'GEMINI_MODEL': 'gemini-3.5-flash-lite'}

    def rows(self):
        with closing(sqlite3.connect(self.db)) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute('SELECT * FROM observations ORDER BY created_at')]

    def response(self, provider, model):
        if provider == 'gemini':
            return {'modelVersion': model, 'candidates': [{'finishReason': 'STOP',
                    'content': {'parts': [{'text': 'Reply'}]}}],
                    'usageMetadata': {'promptTokenCount': 10, 'candidatesTokenCount': 5,
                                      'thoughtsTokenCount': 2, 'totalTokenCount': 17}}
        return {'model': model, 'choices': [{'finish_reason': 'stop', 'message': {'content': 'Reply'}}],
                'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}}

    def record(self, provider, model, source='application', fail=False):
        if provider == 'gemini':
            url = 'https://generativelanguage.googleapis.com/v1beta/models/' + model + ':generateContent'
            payload = {'systemInstruction': {'parts': [{'text': 'existing instruction'}]},
                       'contents': [{'role': 'user', 'parts': [{'text': 'Test'}]}]}
        else:
            url = 'http://127.0.0.1:18642/v1/chat/completions' if provider == 'local' else 'https://api.openai.com/v1/chat/completions'
            payload = {'model': model, 'messages': [{'role': 'system', 'content': 'existing instruction'},
                                                  {'role': 'user', 'content': 'Test'}]}
        @tracing.observed_call
        def call():
            attempt = tracing.begin_attempt(Request(url, data=json.dumps(payload).encode()), provider, 1, 30)
            tracing.received(attempt, json.dumps(self.response(provider, model)).encode(), 200,
                             {'x-request-id': 'test', 'authorization': 'private'})
            if fail:
                raise ValueError('Invalid model output')
            return 'ok'
        with tracing.run_scope(source, run_kind='single', prompt_version='V1'):
            return call()

    def test_shared_override_covers_writer_reader_initializer_and_receiver(self):
        self.assertEqual(initialize_database(self.config_path), self.db)
        self.assertEqual(load_config()['database']['path'], str(self.db))
        self.assertEqual(dashboard.database_path(), self.db)
        client = create_app(self.config_path).test_client()
        response = client.post('/observations', json={
            'source': 'chat', 'provider': 'local', 'model': CATALOG[1]['model'], 'request': {'message': 'hello'},
        })
        self.assertEqual(response.status_code, 201)
        self.assertEqual(len(self.rows()), 1)
        self.assertFalse(self.wrong_db.exists())

    def test_all_eight_record_exact_models_usage_source_duration_and_cost(self):
        for provider, model in self.models:
            with self.subTest(model=model):
                self.assertEqual(self.record(provider, model, source='chat'), 'ok')
                row = self.rows()[-1]
                self.assertEqual((row['source'], row['provider'], row['model']), ('chat', provider, model))
                metadata = json.loads(row['request_json'])['_observation']
                self.assertEqual(metadata['prompt_version'], 'V1')
                self.assertTrue(metadata['prompt_sha256'])
                metrics = json.loads(row['response_json'])['_observation']
                self.assertEqual(metrics['requested_model'], model)
                self.assertEqual(metrics['returned_model'], model)
                self.assertEqual(metrics['input_tokens'], 10)
                self.assertEqual(metrics['output_tokens'], 5)
                self.assertGreaterEqual(metrics['duration_seconds'], 0)
                if provider == 'local':
                    self.assertEqual(metrics['estimated_standard_cost_usd'], 0)
                    self.assertIn('Hardware', metrics['cost_note'])
                else:
                    self.assertGreater(metrics['estimated_standard_cost_usd'], 0)
                self.assertNotIn('authorization', metrics['response_headers'])
                self.assertIsNone(row['error_json'])
        self.assertEqual(len(self.rows()), 8)
        self.assertFalse(self.wrong_db.exists())

    def test_all_eight_validation_failures_remain_visible_with_correct_model(self):
        for provider, model in self.models:
            with self.subTest(model=model):
                with self.assertRaisesRegex(ValueError, 'Invalid model output'):
                    self.record(provider, model, fail=True)
                row = self.rows()[-1]
                self.assertEqual(row['model'], model)
                self.assertEqual(dashboard.status(row), 'Fehler')
                self.assertEqual(json.loads(row['error_json'])['type'], 'ValueError')
                self.assertEqual(dashboard.stored_metrics(row)['http_status'], 200)
                self.assertTrue(row['completed_at'])

    def test_direct_chat_records_receive_usage_and_elapsed_without_fake_tokens(self):
        for number, (provider, model) in enumerate(self.models):
            ident = str(number)
            store.start(self.config, ident=ident, source='chat', provider=provider, model=model,
                        request={'question': 'test'}, run_id='conversation',
                        created_at='2026-11-24T10:00:00+00:00')
            store.finish(self.config, ident, self.response(provider, model), None, '2026-11-24T10:00:02+00:00')
            row = self.rows()[-1]
            metrics = dashboard.stored_metrics(row)
            self.assertEqual(metrics['duration_seconds'], 2)
            self.assertEqual(metrics['input_tokens'], 10)
        unknown = request_metrics('openai', self.models[0][1], {}, 1, {}, self.config)
        self.assertIsNone(unknown['input_tokens'])
        self.assertIsNone(unknown['estimated_standard_cost_usd'])
        local_unknown = request_metrics('local', CATALOG[2]['model'], {}, 1, {}, self.config)
        self.assertIsNone(local_unknown['input_tokens'])
        self.assertEqual(local_unknown['estimated_standard_cost_usd'], 0)

    def test_manual_selector_only_offers_three_active_models(self):
        active = {('gemini', 'gemini-3.5-flash-lite'),
                  ('openai', 'gpt-4.1'),
                  ('local', CATALOG[0]['model'])}
        with patch.object(dashboard, 'test_environment', return_value=self.env):
            config = dashboard.observation_config()
            options = {(item['id'], item['model']) for item in config['llms']}
            self.assertEqual(options, active)
            for provider, model in active:
                self.assertEqual(dashboard.selected_model(provider, model), model)
            for provider, model in set(self.models) - active:
                with self.assertRaises(ValueError):
                    dashboard.selected_model(provider, model)
            self.assertEqual(config['request_limits'][CATALOG[0]['model']]['context_tokens'], 8192)
            self.assertIn(CATALOG[0]['label'], dashboard.display_model('local', CATALOG[0]['model']))

    def test_archived_transport_can_still_dispatch_all_eight_when_explicitly_injected(self):
        from backend.llms.registry import model_configuration
        legacy = dashboard.observation_config(models=model_configuration(self.env))
        for provider, model in self.models:
            captured = []
            def opener(request, **kwargs):
                payload = json.loads(request.data)
                if request.full_url.endswith('/observations'):
                    self.assertEqual((payload['provider'], payload['model']), (provider, model))
                    return Response({'id': 'test-observation'})
                if '/observations/' in request.full_url:
                    captured.append(payload)
                    return Response({'status': 'completed'})
                if provider != 'gemini':
                    self.assertEqual(payload['model'], model)
                else:
                    self.assertIn(model, request.full_url)
                return Response(self.response(provider, model))
            with self.subTest(model=model), patch.object(dashboard, 'observation_config', return_value=legacy), patch.object(dashboard, 'test_environment', return_value=self.env), patch(
                    'urllib.request.urlopen', side_effect=opener), patch(
                    'backend.llms.local_catalog.select', side_effect=AssertionError('Selection must not change')):
                result, warning = dashboard.send_test(provider, model, 'test')
                self.assertIsNone(warning)
                self.assertEqual(result['_observation']['requested_model'], model)
                self.assertEqual(len(captured), 1)
                self.assertIn('response', captured[0])

    def test_manual_provider_error_is_saved_and_exposed(self):
        patches = []
        def opener(request, **kwargs):
            payload = json.loads(request.data)
            if request.full_url.endswith('/observations'):
                return Response({'id': 'test-error'})
            if '/observations/' in request.full_url:
                patches.append(payload)
                return Response({'status': 'completed'})
            raise HTTPError(request.full_url, 503, 'Busy', {}, BytesIO(b'{"error":{"message":"Busy"}}'))
        with patch.object(dashboard, 'test_environment', return_value=self.env), patch('urllib.request.urlopen', side_effect=opener):
            with self.assertRaises(dashboard.ProviderTestError) as caught:
                dashboard.send_test('local', CATALOG[0]['model'], 'test')
        self.assertEqual(caught.exception.details['_observation']['http_status'], 503)
        self.assertIn('error', patches[0])

    def test_chat_icons_are_distinct_from_loops_and_retries(self):
        def row(source, metadata):
            return {'source': source, 'request_json': json.dumps({'_observation': metadata})}
        chat = [row('chat', {'run_kind': 'single'})]
        self.assertEqual(dashboard.group_kind(chat), 'conversation')
        self.assertIn('conversation-static', dashboard.loop_marker(chat))
        retry = [row('application', {'run_kind': 'single', 'call_id': 'same'}) for _ in range(2)]
        self.assertEqual(dashboard.group_kind(retry), 'single')
        loop = [row('evaluation', {'run_kind': 'loop'}) for _ in range(2)]
        self.assertEqual(dashboard.group_kind(loop), 'loop')
        batch = [row('evaluation', {'run_kind': 'loop', 'batch': True, 'batch_size': 2})]
        self.assertEqual(dashboard.group_kind(batch), 'single')

    def test_evaluation_wrapper_forwards_frozen_environment(self):
        from backend.evaluation import evaluate, batching
        sentinel = {'LOCAL_LLM_MODEL': CATALOG[2]['model']}
        calls = []
        def original(tickets, provider='baseline', *, batch=False, progress=None, environment=None):
            calls.append(environment)
            return []
        # Restore globals after installing this temporary wrapper.
        with patch.object(evaluate, 'run_evaluation', original), patch.object(
                batching, 'request_batch', lambda *args, **kwargs: []):
            install_evaluation()
            evaluate.run_evaluation([], provider='baseline', environment=sentinel)
        self.assertIs(calls[0], sentinel)


if __name__ == '__main__':
    unittest.main()
