"""Download and verify Ultron's local vision/tool model; keep current settings on failure."""
from pathlib import Path
import base64
import io
import json
import re
import time
import requests

from jarvis_brain import OllamaClient
from jarvis_config import Config
from ultron_agent import structured_call

ROOT = Path(__file__).resolve().parent
STATUS = ROOT / "data/local_model_setup.json"
MODEL = "qwen3.5:4b"


def status(stage, message):
    STATUS.parent.mkdir(exist_ok=True)
    staged = STATUS.with_suffix('.tmp')
    staged.write_text(json.dumps({"stage": stage, "model": MODEL, "message": message,
                                  "updated": time.time()}), encoding='utf-8')
    staged.replace(STATUS)
    print(message.encode('ascii', 'replace').decode(), flush=True)


def main():
    initial = Config()
    previous = (initial.get('brain', 'model'), initial.get('vision', 'model'), initial.get('brain', 'num_ctx'))
    client = OllamaClient(initial)
    try:
        status('downloading', 'Downloading Qwen3.5:4b with Ollama; previous local model remains selected.')
        if not client.ensure_running():
            raise RuntimeError('Ollama is unavailable. Start Ultron, then run setup_qwen.py again.')
        client.pull(MODEL, lambda message: status('downloading', re.sub(r'^[^\w]+', '', message)))
        status('verifying', 'Download complete. Checking vision and tool calling before selecting the model.')
        show = requests.post(client.host+'/api/show', json={'model': MODEL}, timeout=20)
        show.raise_for_status()
        if not {'tools', 'vision'}.issubset(set(show.json().get('capabilities', []))):
            raise RuntimeError('The downloaded model does not advertise both vision and tools.')
        from PIL import Image, ImageDraw, ImageFont
        image = Image.new('RGB', (400, 140), 'white')
        ImageDraw.Draw(image).text((25, 40), 'ORANGE42', fill='black', font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 48))
        memory = io.BytesIO(); image.save(memory, format='PNG')
        response = requests.post(client.host+'/api/chat', json={
            'model': MODEL, 'stream': False, 'think': False,
            'messages': [{'role': 'user', 'content': 'Read the code in this image. Reply with the code only.',
                          'images': [base64.b64encode(memory.getvalue()).decode()]}],
            'options': {'num_ctx': int(initial.get('brain', 'num_ctx') or 4096), 'num_predict': 96, 'temperature': 0}}, timeout=(10, 240))
        response.raise_for_status()
        answer = response.json().get('message', {}).get('content', '')
        if 'ORANGE42' not in re.sub(r'\W', '', answer).upper():
            raise RuntimeError('Vision verification did not read the synthetic test image correctly. Previous model retained.')
        tool = {'type': 'function', 'function': {'name': 'find_apps', 'description': 'Find installed apps by name.',
                'parameters': {'type': 'object', 'properties': {'query': {'type': 'string'}}, 'required': ['query'], 'additionalProperties': False}}}
        response = requests.post(client.host+'/api/chat', json={
            'model': MODEL, 'stream': False, 'think': False, 'tools': [tool],
            'messages': [{'role': 'user', 'content': 'Use find_apps with query Brave to check which app is installed. Call the tool now.'}],
            'options': {'num_ctx': int(initial.get('brain', 'num_ctx') or 4096), 'num_predict': 128, 'temperature': 0}}, timeout=(10, 180))
        response.raise_for_status()
        message = response.json().get('message', {})
        calls = message.get('tool_calls') or [structured_call(message.get('content', ''), {'find_apps'})]
        call = calls[0]
        if not call or call.get('function', {}).get('name') != 'find_apps':
            raise RuntimeError('Tool-call verification failed. Previous model retained; the downloaded model is still available.')
        args = call['function'].get('arguments', {})
        if isinstance(args, str): args = json.loads(args)
        if set(args) != {'query'} or str(args['query']).lower().strip() != 'brave':
            raise RuntimeError('Tool arguments failed validation. Previous model retained.')
        current = Config()
        if current.get('brain', 'model') == previous[0]:
            current.set('brain', 'model', MODEL)
        if current.get('vision', 'model') == previous[1]:
            current.set('vision', 'model', MODEL)
        if current.get('brain', 'num_ctx') == previous[2] == 0:
            current.set('brain', 'num_ctx', 4096)
        status('ready', 'Qwen3.5:4b passed local vision and tool tests. Restart Ultron to load the updated local selection. OpenAI selection, if enabled, is unchanged.')
    except Exception as exc:
        status('failed', f'Local model setup stopped: {exc}. Existing brain settings retained. Run setup_qwen.py to resume.')
        raise


if __name__ == '__main__':
    main()
