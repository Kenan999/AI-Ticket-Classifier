"""Regression: one three-model runtime shortlist across project features, with history preserved."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.app import create_app
from backend.llms.classification_selection import selected_options
from backend.tests.fixtures import ACTIVE_MODEL_IDS, active_selection
from backend.llms.local_catalog import selection_options
from backend.core.categories import PredictionResult
from backend.llms.retry import LLMError


CHOICES = ACTIVE_MODEL_IDS


class ClassificationSelectionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = active_selection(self, self.root)
        self.app = create_app(review_path=self.root/'reviews.csv',
                              priority_path=self.root/'classification_priority.json')
        self.app.config['TESTING'] = True
        self.client = self.app.test_client()
        self.selected = selected_options(self.file)
        self.assertEqual([x['id'] for x in self.selected],list(CHOICES))

    def test_fresh_checkout_uses_qwen3_without_ignored_runtime_configuration(self):
        missing = self.root / "not-configured.json"
        with patch("backend.llms.classification_selection.DEFAULT_PATH", missing):
            self.assertEqual([x["id"] for x in selected_options()], list(CHOICES))
        self.assertIn("local:qwen3", CHOICES)

    def test_curated_runtime_catalog_keeps_full_historical_registry(self):
        models = self.client.get('/providers').json['models']
        self.assertEqual([x['id'] for x in models],list(CHOICES))
        self.assertEqual(len(selection_options()),8)
        self.assertEqual(models[0]['model'],'gemini-3.5-flash-lite')
        self.assertEqual(models[1]['model'],'gpt-4.1')
        self.assertEqual(models[2]['model'],'mlx-community/Qwen3-4B-Instruct-2507-4bit')

    def test_connection_status_checks_only_selected_models(self):
        def fake_status(models=None):
            return {'models':[{'id':item['id'],'provider':item['provider'],
                               'model':item['model'],'status':'connected'} for item in models]}
        with patch('backend.llms.connectivity.statuses',side_effect=fake_status):
            response = self.client.get('/model-status')
        self.assertEqual(response.status_code,200)
        self.assertEqual([x['id'] for x in response.json['models']], list(CHOICES))

    def test_saved_order_is_the_only_classification_fallback_chain(self):
        order = [{'provider':x['provider'],'model_id':x['id']} for x in self.selected]
        def fake_status(models=None):
            return {'models':[{'id':item['id'],'status':'connected'} for item in models]}
        with patch('backend.llms.connectivity.statuses',side_effect=fake_status):
            response = self.client.post('/classification-priority',json={'order':order})
        self.assertEqual(response.status_code,200)
        self.assertTrue(response.json['active'])
        self.assertEqual(response.json['order'],order)
        with patch.dict(os.environ, {'GEMINI_API_KEY':'test-key','OPENAI_API_KEY':'test-key'}), \
             patch('backend.app.classify_with_gemini',side_effect=LLMError('simulated failure')) as primary, \
             patch('backend.app.classify_with_openai',return_value=PredictionResult('ORDER',.98,'openai:gpt-4.1')) as secondary, \
             patch('backend.app.classify_with_local') as tertiary:
            answer = self.client.post('/classify',json={'text':'Where is my order?'})
        self.assertEqual(answer.status_code,200)
        self.assertEqual(answer.json['provider'],'openai')
        self.assertTrue(answer.json['fallback_used'])
        primary.assert_called_once()
        secondary.assert_called_once()
        self.assertEqual(secondary.call_args.kwargs['model'],'gpt-4.1')
        tertiary.assert_not_called()

    def test_three_models_used_by_all_new_project_features(self):
        from backend.evaluation import sweep, evaluate
        from backend.ui.evaluation import evaluation_models, configured_versions
        from backend.ui.observation import observation_config
        from backend.llms.registry import active_model_configuration
        from backend.llms.local_catalog import listing
        from backend.llm_usage_comparison.simulator import available_models
        from backend.llms.prompts import DEFAULT_PROMPT_VERSION

        self.assertEqual(DEFAULT_PROMPT_VERSION, "V3")
        expected = [entry['model'] for entry in self.selected]
        self.assertEqual([entry['model'] for entry in evaluation_models()], expected)
        self.assertEqual(len(configured_versions()), 9)
        self.assertEqual(len(sweep.model_choices()), 3)
        self.assertEqual(len(sweep.plan(("smoke",))), 9)
        self.assertEqual([model['model'] for model in observation_config()['llms']], expected)
        self.assertEqual([model['model'] for model in available_models()], expected)
        self.assertEqual([model['model'] for group in active_model_configuration()['llms']
                          for model in group['models']], expected)
        self.assertEqual([m['id'] for m in listing(active_only=True)['models']], ['qwen3'])
        self.assertIn('openai-v1', evaluate.PROVIDERS)  # Archived V1 still readable
        self.assertIn('local-qwen3-v3', evaluate.PROVIDERS)
        self.assertEqual(len(selection_options()), 8)

    def test_api_rejects_legacy_models_even_with_explicit_override(self):
        blocked = (
            {'provider':'openai','cloud_model':'gpt-4.1-mini'},
            {'provider':'gemini','cloud_model':'gemini-3.1-flash-lite'},
            {'provider':'local','local_model':'gemma3'},
        )
        with patch('backend.app.classify_with_openai') as openai, \
             patch('backend.app.classify_with_gemini') as gemini, \
             patch('backend.app.classify_with_local') as local:
            for choice in blocked:
                with self.subTest(choice=choice):
                    result = self.client.post('/classify',json={'text':'Invoice question', **choice})
                    self.assertEqual(result.status_code,400)
                    self.assertEqual(result.json['error']['code'],'invalid_model')
            for adapter in (openai,gemini,local):
                adapter.assert_not_called()
        local_models = self.client.get('/local-models').json
        self.assertEqual([m['id'] for m in local_models['models']], ['qwen3'])
        rejected = self.client.post('/local-models', json={'id':'gemma3'})
        self.assertEqual(rejected.status_code,400)
        self.assertEqual(rejected.json['error']['code'],'invalid_model')

    def test_chosen_explicit_cloud_provider_uses_project_model(self):
        with patch.dict(os.environ,{'OPENAI_API_KEY':'fake'}), \
             patch('backend.app.classify_with_openai',return_value=PredictionResult('ORDER',.92,'openai:gpt-4.1')) as call:
            response=self.client.post('/classify',json={'text':'Track my package','provider':'openai'})
        self.assertEqual(response.status_code,200)
        self.assertEqual(call.call_args.kwargs['model'],'gpt-4.1')

    def test_unselected_model_not_allowed_in_shortlist(self):
        self.file.write_text(json.dumps({'model_ids':['local:invalid']}))
        with self.assertRaises(ValueError):selected_options(self.file)
        self.file.write_text(json.dumps({'model_ids':['gemini','gemini']}))
        with self.assertRaises(ValueError):selected_options(self.file)


if __name__=='__main__':
    unittest.main()
