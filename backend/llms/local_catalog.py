"""Allowlisted installed local models and shared selection, outside training data."""
import json, os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
STATE=ROOT/'results'/'local_model_selection.json'
def model_configs(provider):
 root=Path(__file__).parent
 registry=json.loads((root/'models.json').read_text())
 entry=next(x for x in registry['llms'] if x['id']==provider)
 return [json.loads((root/name).read_text()) for name in entry['model_configs']]

# Compatibility interface; definitions live in each model's own folder.
CATALOG=model_configs('local')

def installed(item):
 p=Path.home()/'.cache/huggingface/hub'/('models--'+item['model'].replace('/','--'))/'snapshots'/item['revision']
 return any(x.is_file() and x.stat().st_size>1000000 for x in p.glob('*.safetensors'))
def selected():
 try:key=json.loads(STATE.read_text()).get('id','qwen3')
 except (OSError,ValueError,AttributeError):key='qwen3'
 return next((dict(x) for x in CATALOG if x['id']==key),dict(CATALOG[0]))
def resolve_model(key, *, require_installed=True):
    """Resolve a local model by stable allowlisted ID; reject uninstalled models."""
    item = next((entry for entry in CATALOG if entry["id"] == key), None) if isinstance(key, str) else None
    if item is None:
        raise ValueError("Unknown local model")
    if require_installed and not installed(item):
        raise ValueError("Local model download is not complete")
    return dict(item)


def select(key):
 item=next((x for x in CATALOG if x['id']==key),None)
 if item is None:raise ValueError('Unknown local model')
 if not installed(item):raise ValueError('Model download is not complete')
 STATE.parent.mkdir(parents=True,exist_ok=True)
 from tempfile import NamedTemporaryFile
 with NamedTemporaryFile(mode='w',dir=STATE.parent,delete=False) as f:
  json.dump({'id':key},f);tmp=Path(f.name)
 tmp.replace(STATE)
 return selected()
def listing(active_only=False):
 from .local.config import configured_endpoint, configured_model
 from urllib.parse import urlsplit, urlunsplit
 endpoint = urlsplit(configured_endpoint())
 # Never expose URL credentials or query parameters in settings metadata.
 host = endpoint.hostname or ''
 if ':' in host: host = '[' + host + ']'
 if endpoint.port: host += ':' + str(endpoint.port)
 public_endpoint = urlunsplit((endpoint.scheme, host, endpoint.path, '', ''))
 if active_only:
  from .classification_selection import selected_options
  allowed = {item['local_model'] for item in selected_options() if item['provider']=='local'}
 else:
  allowed = {item['id'] for item in CATALOG}
 return {'selected':selected()['id'], 'effective_model':configured_model(),
         'endpoint':public_endpoint,
         'models':[{**x,'installed':installed(x)} for x in CATALOG if x['id'] in allowed]}


def selection_options():
    """Public, allowlisted model choices sourced from llms/models.json definitions."""
    registry=json.loads((Path(__file__).parent/'models.json').read_text())
    options=[]
    for provider in registry['llms']:
        key=provider['id']
        for model in model_configs(key):
            if key == 'local':
                options.append({'id':'local:'+model['id'], 'provider':'local',
                    'local_model':model['id'], 'model':model['model'],
                    'label':model.get('label',model['model'])+' · Local',
                    'installed':installed(model)})
            else:
                # Preserve historical default IDs; alternate cloud models get unique IDs.
                identifier = key if model['model'] == provider['default_model'] else key + ':' + model['model']
                options.append({'id':identifier, 'provider':key, 'local_model':None,
                    'model':model['model'],
                    'label':('OpenAI' if key=='openai' else 'Gemini' if key=='gemini' else provider['provider'])+' · '+model['model'],
                    'installed':True})
    return options
