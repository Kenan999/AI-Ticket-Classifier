"""Offline tests of connected individual-model priority and fallback behaviour."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('PROVIDER_ENV_FILE','/nonexistent/isolated-rollback-test.env')

from backend.app import create_app
from backend.llms.classification_priority import default_order, get_order, validate_order
from backend.llms.retry import LLMError
from backend.core.categories import PredictionResult
from backend.llms.local_catalog import selection_options


class ConnectedModelPriorityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        # Retain archived multi-model fallback coverage with an explicit isolated
        # registry override, not the Qwen3-only operational defaults.
        (root / "classification_selection.json").write_text(
            json.dumps({"model_ids": [item["id"] for item in selection_options()]}),
            encoding="utf-8",
        )
        self.saved = root / 'priority.json'
        self.app = create_app(review_path=root/'reviews.csv', priority_path=self.saved)
        self.app.config['TESTING']=True
        self.client=self.app.test_client()
        self.local_order=[x for x in default_order() if x['provider']=='local']
        self.local_ids=[x['model_id'] for x in self.local_order]

    def connected_statuses(self, connected=None):
        connected=set(self.local_ids if connected is None else connected)
        return {'models':[{'id':item['model_id'],
                           'status':'connected' if item['model_id'] in connected else 'not_configured'}
                          for item in default_order()]}

    def save(self, order=None, connected=None):
        with patch('backend.llms.connectivity.statuses',return_value=self.connected_statuses(connected)):
            return self.client.post('/classification-priority',json={
                'order':self.local_order if order is None else order})

    def test_default_order_and_legacy_migration(self):
        all_models=default_order()
        self.assertEqual(len(all_models),8)
        self.assertEqual([x['model_id'] for x in all_models[:4]],self.local_ids)
        current=self.client.get('/classification-priority')
        self.assertFalse(current.json['active'])
        self.assertEqual(current.json['order'],all_models)
        old=[all_models[0],next(x for x in all_models if x['model_id']=='openai'),
             next(x for x in all_models if x['model_id']=='gemini')]
        from backend.llms.classification_priority import save_order
        save_order(self.saved,old)
        data=self.client.get('/classification-priority').json
        self.assertTrue(data['active'])
        self.assertEqual(data['order'][:3],old)
        self.assertEqual({x['model_id'] for x in data['order']},
                         {x['model_id'] for x in all_models})

    def test_save_all_and_only_connected_models(self):
        reversed_local=self.local_order[::-1]
        saved=self.save(reversed_local)
        self.assertEqual(saved.status_code,200)
        self.assertTrue(saved.json['active'])
        self.assertEqual(saved.json['order'][:4],reversed_local)
        self.assertTrue(self.saved.exists())
        self.assertNotIn('api_key',self.saved.read_text())
        other=create_app(review_path=Path(self.saved.parent)/'reviews.csv',priority_path=self.saved)
        self.assertEqual(other.test_client().get('/classification-priority').json['order'][:4],reversed_local)

    def test_duplicate_unknown_or_unconnected_model_rejected(self):
        local=self.local_order
        bad=[[],local[:2],local+[local[0]],
             [local[0],local[0],local[2],local[3]],
             [{**local[0],'api_key':'secret'},*local[1:]],
             [{**local[0],'model_id':'bad-model'},*local[1:]],
             [local[0],local[1],local[2],{'model_id':'gemini','provider':'gemini'}]]
        for item in bad:
            with self.subTest(item=item):
                res=self.save(item)
                self.assertEqual(res.status_code,400)
        self.assertFalse(self.saved.exists())
        # A newly disconnected model cannot be saved even though its ID is registered.
        self.assertEqual(self.save(self.local_order,connected=self.local_ids[:3]).status_code,400)

    def test_one_local_primary_then_a_second_local_fallback(self):
        self.assertEqual(self.save().status_code,200)
        requests=[]
        def classify(text,*,model,**kwargs):
            requests.append(model)
            if len(requests)==1: raise LLMError('simulated primary outage')
            return PredictionResult('ORDER',.93,'local:'+model)
        with patch('backend.app.classify_with_local',side_effect=classify), \
             patch.dict(os.environ,{'OPENAI_API_KEY':'','GEMINI_API_KEY':''}), \
             patch('backend.app.classify_with_openai') as cloud:
            resp=self.client.post('/classify',json={'text':'Please cancel the order'})
        self.assertEqual(resp.status_code,200)
        self.assertEqual(resp.json['requested_provider'],'local')
        self.assertEqual(resp.json['provider'],'local')
        self.assertTrue(resp.json['fallback_used'])
        # The selected local model is configurable; fallback follows saved order.
        from backend.llms.local_catalog import selection_options
        choices = {entry['id']:entry['model'] for entry in selection_options()}
        self.assertEqual(requests, [choices[item['model_id']] for item in self.local_order[:2]])
        cloud.assert_not_called()

    def test_primary_success_does_not_request_other_models(self):
        self.save()
        with patch('backend.app.classify_with_local',return_value=PredictionResult('ORDER',.92,'local:qwen3')) as local, \
             patch('backend.app.classify_with_openai') as cloud:
            resp=self.client.post('/classify',json={'text':'My order was delayed'})
        self.assertEqual(resp.status_code,200)
        self.assertFalse(resp.json['fallback_used'])
        local.assert_called_once();cloud.assert_not_called()

    def test_connected_cloud_model_is_allowed_in_priority(self):
        cloud=next(x for x in default_order() if x['model_id']=='openai')
        order=[cloud,*self.local_order]
        self.assertEqual(self.save(order,connected=[cloud['model_id'],*self.local_ids]).status_code,200)
        with patch.dict(os.environ,{'OPENAI_API_KEY':'','GEMINI_API_KEY':''}), \
             patch('backend.app.classify_with_local',return_value=PredictionResult('ORDER',.91,'local:qwen3')) as local:
            res=self.client.post('/classify',json={'text':'My order is incorrect'})
        self.assertEqual(res.status_code,200)
        self.assertEqual(res.json['requested_provider'],'openai')
        self.assertEqual(res.json['provider'],'local')
        self.assertTrue(res.json['fallback_used'])
        local.assert_called_once()

    def test_exhausted_priority_creates_review_without_fake_prediction(self):
        self.save()
        with patch.dict(os.environ,{'OPENAI_API_KEY':'','GEMINI_API_KEY':''}), \
             patch('backend.app.classify_with_local',side_effect=LLMError('private failure')):
            resp=self.client.post('/classify',json={'text':'How do I change my order?'})
        self.assertEqual(resp.status_code,200)
        case=resp.json
        self.assertEqual(case['status'],'human_review')
        self.assertEqual(case['review_reason'],'all_models_unavailable')
        self.assertTrue(case['review_required'])
        self.assertFalse(case['reply_confirmed'])
        for field in ('category','dataset_label','confidence','model_version','provider','customer_reply'):
            self.assertIsNone(case[field],field)
        self.assertFalse(case['fallback_used'])
        self.assertEqual(self.client.get('/cases?status=human_review').json[0]['ticket_id'],case['ticket_id'])
        self.assertEqual(self.client.get('/case/'+case['ticket_id']).json['text'],case['text'])
        self.assertNotIn('private failure',resp.get_data(as_text=True))

        # No model proposed a category; approving is forbidden. A reviewer must
        # choose one of the nine categories and write the customer reply.
        base={'ticket_id':case['ticket_id'],'reviewer':'support'}
        approve=self.client.post('/review',json={**base,'decision':'approve'})
        self.assertEqual(approve.status_code,400)
        invalid=self.client.post('/review',json={**base,'decision':'correct',
            'final_category':'ORDER'})
        self.assertEqual(invalid.status_code,400)
        review=self.client.post('/review',json={**base,'decision':'correct',
            'final_category':'ORDER','customer_reply':'We will check your order.'})
        self.assertEqual(review.status_code,200)
        self.assertEqual(review.json['predicted_category'],None)
        self.assertEqual(review.json['final_category'],'ORDER')
        stored=self.client.get('/case/'+case['ticket_id']).json
        self.assertEqual(stored['status'],'reviewed')
        self.assertEqual(stored['category'],'ORDER')
        self.assertTrue(stored['reply_confirmed'])

    def test_exhausted_priority_uses_configured_last_model_not_a_fixed_local_model(self):
        # A cloud model can be last; exhaustion must not assume that Qwen is last.
        all_models=default_order()
        local=next(x for x in all_models if x['provider']=='local')
        cloud=next(x for x in all_models if x['provider']=='openai')
        self.assertEqual(self.save([local,cloud],
            connected=[local['model_id'],cloud['model_id']]).status_code,200)
        with patch.dict(os.environ,{'OPENAI_API_KEY':'','GEMINI_API_KEY':''}), \
             patch('backend.app.classify_with_local',side_effect=LLMError('offline')):
            resp=self.client.post('/classify',json={'text':'Order needs assistance'})
        self.assertEqual(resp.status_code,200)
        self.assertEqual(resp.json['review_reason'],'all_models_unavailable')
        self.assertIsNone(resp.json['category'])

    def test_manual_provider_override_never_uses_fallback(self):
        self.save()
        with patch.dict(os.environ,{'OPENAI_API_KEY':''}), \
             patch('backend.app.classify_with_local') as local:
            res=self.client.post('/classify',json={'text':'Invoice','provider':'openai'})
        self.assertEqual(res.status_code,503)
        local.assert_not_called()

    def test_backend_nine_ticket_categories_unchanged(self):
        from backend.core.categories import DATASET_CATEGORIES
        self.assertEqual(len(DATASET_CATEGORIES),9)
        self.assertEqual(len(validate_order(self.local_order)),4)

if __name__=='__main__':unittest.main()
