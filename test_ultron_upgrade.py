import json
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from jarvis_brain import ActionRunner, Brain
from jarvis_brain import OllamaClient
from jarvis_config import Config
from ultron_cloud import OpenAIClient
from ultron_retrieval import DocumentIndex, search_news
from ultron_tasks import PersonalData
from ultron_tools import Tools


class UpgradeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cfg = Config(str(self.root / 'config.json'))
        self.data = PersonalData(str(self.root / 'data.db'))

    def stream(self, events, status=200):
        response = MagicMock()
        response.__enter__.return_value = response
        response.ok, response.status_code = status < 400, status
        response.iter_lines.return_value = [b'data: ' + json.dumps(e).encode() for e in events]
        return response

    def test_cloud_stream_preserves_calls_reasoning_ids_and_tool_results(self):
        output = [{'type': 'reasoning', 'id': 'r1', 'encrypted_content': 'encrypted'},
                  {'type': 'function_call', 'id': 'fc1', 'call_id': 'call1', 'name': 'find_apps', 'arguments': '{"query":"Brave"}'}]
        response = self.stream([{'type': 'response.completed', 'response': {'output': output}}])
        client = OpenAIClient(self.cfg)
        calls = []
        with patch('ultron_cloud.api_key', return_value='sk-unit-test-placeholder'), patch('ultron_cloud.requests.post', return_value=response) as post:
            client.chat_stream([{'role': 'user', 'content': 'find Brave'}], lambda _: None, threading.Event(),
                               tools=Tools(Mock(), self.data, 'find Brave', Mock(), threading.Event()).schemas(), tool_calls=calls)
        self.assertEqual(calls[0]['id'], 'call1')
        self.assertFalse(post.call_args.kwargs['json']['store'])
        self.assertEqual(post.call_args.kwargs['json']['model'], 'gpt-6.2-sol')
        replay = client.inputs([{'role': 'assistant', 'response_output': calls[0]['response_output']},
                                {'role': 'tool', 'tool_call_id': 'call1', 'content': '{"ok":true}'}])
        self.assertEqual(replay[0], output[0])
        self.assertEqual(replay[-1]['call_id'], 'call1')
        self.assertEqual(replay[-1]['type'], 'function_call_output')

    def test_cloud_text_stream_vision_and_cancellation(self):
        client = OpenAIClient(self.cfg)
        response = self.stream([{'type': 'response.output_text.delta', 'delta': 'Screen says hello'},
                                {'type': 'response.completed', 'response': {'output': []}}])
        seen = []
        with patch('ultron_cloud.api_key', return_value='sk-unit-test-placeholder'), patch('ultron_cloud.requests.post', return_value=response) as post:
            client.chat_stream([{'role': 'user', 'content': 'Read screen', 'images': ['encoded']}], seen.append, threading.Event())
            self.assertEqual(post.call_args.kwargs['json']['input'][0]['content'][1]['image_url'], 'data:image/png;base64,encoded')
        self.assertEqual(seen, ['Screen says hello'])
        cancel = threading.Event(); cancel.set()
        with patch('ultron_cloud.requests.post') as post:
            self.assertEqual(client.chat_stream([], seen.append, cancel), '')
            post.assert_not_called()

    def test_failed_stream_never_exposes_partial_tool_call(self):
        response = self.stream([{'type': 'response.output_item.added', 'item': {'type': 'function_call'}}, {'type': 'response.failed'}])
        calls = []
        with patch('ultron_cloud.api_key', return_value='sk-unit-test-placeholder'), patch('ultron_cloud.requests.post', return_value=response):
            with self.assertRaises(RuntimeError):
                OpenAIClient(self.cfg).chat_stream([], Mock(), threading.Event(), tool_calls=calls)
        self.assertEqual(calls, [])

    def test_api_errors_do_not_echo_key(self):
        with patch('ultron_cloud.api_key', return_value='sk-unit-test-secret'), patch('ultron_cloud.requests.post', return_value=self.stream([], 401)):
            with self.assertRaisesRegex(RuntimeError, 'API key rejected') as error:
                OpenAIClient(self.cfg).chat_stream([], Mock(), threading.Event())
        self.assertNotIn('secret', str(error.exception))

    def test_dpapi_roundtrip_is_not_plaintext(self):
        from ultron_cloud import save_key, api_key
        path = self.root / 'test-key.dpapi'
        value = 'sk-unit-test-placeholder-123456789'
        with patch('ultron_cloud.KEY_FILE', path):
            save_key(value)
            self.assertNotIn(value.encode(), path.read_bytes())
            self.assertEqual(api_key(), value)

    def gemini_stream(self, events, status=200):
        response = MagicMock(ok=status < 400, status_code=status)
        response.__enter__.return_value = response
        response.iter_lines.return_value = [b'data: ' + json.dumps(e).encode() for e in events]
        response.json.return_value = {"error": {"message": "quota"}}
        return response

    def test_gemini_stream_tools_signatures_and_images(self):
        from ultron_cloud import GeminiClient
        call = {"functionCall": {"name": "web_search", "args": {"query": "python"}}, "thoughtSignature": "sig-1"}
        response = self.gemini_stream([{"candidates": [{"content": {"parts": [{"text": "plan", "thought": True}, {"text": "Looking. "}]}}]},
                                       {"candidates": [{"content": {"parts": [call]}, "finishReason": "STOP"}]}])
        tools = [{"type": "function", "function": {"name": "web_search", "description": "d", "parameters":
                  {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"], "additionalProperties": False}}}]
        calls, tokens = [], []
        with patch('ultron_cloud.gemini_key', return_value='unit-test-gemini-key-000000'), patch('ultron_cloud.requests.post', return_value=response) as post:
            text = GeminiClient(self.cfg).chat_stream([{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi", "images": ["cG5n"]}],
                                                      tokens.append, threading.Event(), tools=tools, tool_calls=calls)
        self.assertEqual(text, "Looking. ")                       # thought text is never shown
        sent = post.call_args.kwargs["json"]
        self.assertEqual(sent["systemInstruction"]["parts"][0]["text"], "be brief")
        self.assertEqual(sent["contents"][0]["parts"][1]["inlineData"]["data"], "cG5n")
        self.assertNotIn("additionalProperties", json.dumps(sent["tools"]))
        self.assertEqual(calls[0]["function"], {"name": "web_search", "arguments": {"query": "python"}})
        # the next request returns the model's parts untouched, then the tool result
        _, contents = GeminiClient.contents([{"role": "user", "content": "hi"},
                                             {"role": "assistant", "content": "Looking. ", "tool_calls": calls, "response_output": calls[0]["response_output"]},
                                             {"role": "tool", "tool_name": "web_search", "tool_call_id": "gemini-0", "content": "result"}])
        self.assertEqual(contents[1]["role"], "model")
        self.assertIn(call, contents[1]["parts"])
        self.assertEqual(contents[2]["parts"][0]["functionResponse"], {"name": "web_search", "response": {"result": "result"}})

    def test_gemini_quota_falls_back_to_local_model_once(self):
        from ultron_cloud import GeminiClient, CloudUnavailable
        with patch('ultron_cloud.gemini_key', return_value='unit-test-gemini-key-000000'), \
                patch('ultron_cloud.requests.post', return_value=self.gemini_stream([], 429)):
            with self.assertRaises(CloudUnavailable):
                GeminiClient(self.cfg).chat_stream([{"role": "user", "content": "hi"}], Mock(), threading.Event())
            # after a tool has run, the turn is not replayed elsewhere
            with self.assertRaisesRegex(RuntimeError, "quota") as caught:
                GeminiClient(self.cfg).chat_stream([{"role": "user", "content": "hi"}, {"role": "tool", "tool_name": "t", "content": "r"}], Mock(), threading.Event())
            self.assertNotIsInstance(caught.exception, CloudUnavailable)
        self.cfg.set('brain', 'provider', 'gemini')
        self.cfg.set('brain', 'agent_enabled', False)
        brain = Brain(self.cfg, Mock(), personal=self.data)
        brain.speaker = Mock()
        cloud = brain.llm
        self.assertIsInstance(cloud, GeminiClient)
        notices = []
        brain.on_fallback = notices.append
        def local_answer(messages, on_token, *a, **k):
            on_token("Local answer.")
            return "Local answer."
        with patch.object(cloud, 'chat_stream', side_effect=CloudUnavailable("Gemini quota or rate limit reached.")), \
                patch.object(OllamaClient, 'ensure_running', return_value=True), patch.object(OllamaClient, 'list_models', return_value=["local-model"]), \
                patch.object(OllamaClient, 'chat_stream', side_effect=local_answer):
            reply = brain.handle("tell me a fact", on_start=lambda: None, on_token=lambda _: None, on_done=lambda _: None)
        self.assertIn("Local answer.", reply)
        self.assertEqual(len(notices), 1)
        self.assertIs(brain.llm, cloud)                           # the cloud brain stays selected

    def test_local_commands_do_not_call_cloud(self):
        actions = ActionRunner(self.cfg, Mock())
        actions.apps = Mock()
        actions.apps.close.return_value = 'Closed Notepad; no visible windows remain.'
        self.cfg.set('brain', 'provider', 'openai')
        brain = Brain(self.cfg, actions, personal=self.data)
        with patch('ultron_cloud.requests.post') as post:
            self.assertIn('Closed Notepad', brain.quick_command('Ultron, close Notepad'))
            actions.apps.close.assert_called_once_with('Notepad')
            post.assert_not_called()

    def test_local_download_does_not_replace_selected_cloud(self):
        self.cfg.set('brain', 'provider', 'openai')
        brain = Brain(self.cfg, Mock(), personal=self.data, log=Mock())
        changed = brain.on_model_change = Mock()
        local = Mock()
        local.ensure_running.return_value = True
        local.warm.return_value = None
        with patch('jarvis_brain.OllamaClient', return_value=local):
            reply = brain._pull('qwen3.5:4b')
        self.assertIn('OpenAI remains selected', reply)
        changed.assert_not_called()
        self.assertIsInstance(brain.llm, OpenAIClient)

    def test_multimodal_download_progress_resets_per_blob(self):
        response = Mock(ok=True)
        response.iter_lines.return_value = [json.dumps(item) for item in (
            {'digest': 'projector', 'total': 100, 'completed': 0},
            {'digest': 'projector', 'total': 100, 'completed': 100},
            {'digest': 'weights', 'total': 100, 'completed': 0},
            {'digest': 'weights', 'total': 100, 'completed': 50})]
        progress = []
        with patch('jarvis_brain.requests.post', return_value=response):
            OllamaClient(self.cfg).pull('qwen3.5:4b', progress.append)
        self.assertIn(': 0%', progress[2])
        self.assertIn(': 50%', progress[3])

    def test_failed_cloud_validation_preserves_local_provider(self):
        from ultron import UltronCore
        core = UltronCore.__new__(UltronCore)
        core.cfg = self.cfg
        core.brain = Brain(self.cfg, Mock(), personal=self.data)
        core.push_settings, core.check_brain = Mock(), Mock()
        with patch('ultron_cloud.save_key'), patch('ultron_cloud.OpenAIClient.load_best', side_effect=RuntimeError('API key rejected')):
            result = core.configure_brain('openai', 'sk-unit-test-placeholder')
        self.assertFalse(result['ok'])
        self.assertEqual(self.cfg.get('brain', 'provider'), 'ollama')
        core.brain._busy.acquire()
        try:
            self.assertFalse(core.configure_brain('openai')['ok'])
        finally:
            core.brain._busy.release()

    def test_close_reports_remaining_windows_and_never_kills(self):
        apps = ActionRunner(self.cfg, Mock()).apps
        with patch.object(apps, 'resolve', return_value={'name': 'My Editor', 'target': 'C:/Editor.exe', 'kind': 'custom'}), patch('ultron_apps.subprocess.run', return_value=Mock(returncode=0, stdout='{"found":1,"requested":1,"remaining":1}')) as run:
            self.assertIn('window remains', apps.close('My Editor'))
            script = run.call_args.args[0][-1]
            self.assertNotIn('Stop-Process', script)
            self.assertIn('CloseMainWindow', script)
            self.assertFalse(run.call_args.kwargs.get('shell', False))

    def test_appid_keeps_discovered_executable_for_closing(self):
        apps = ActionRunner(self.cfg, Mock()).apps
        apps._add('Editor', 'Editor.AppID', 'app_id', 0)
        apps._add('Editor', 'C:/Start/Editor.lnk', 'shortcut', 1)
        apps._add('Editor', 'C:/Editor/Editor.exe', 'executable', 2)
        apps._add('Editor', 'C:/Windows/Editor.exe', 'executable', 4)
        self.assertEqual(apps._apps['editor']['target'], 'Editor.AppID')
        self.assertEqual(apps._apps['editor']['close_target'], 'C:/Editor/Editor.exe')

    def test_news_dates_publishers_and_no_fake_articles(self):
        response = self.stream([])
        response.iter_content.return_value = [b'<rss><channel><item><title>Headline</title><link>https://example.com/news</link><pubDate>Sat, 21 Nov 2026 08:00:00 GMT</pubDate><source>Publisher</source></item></channel></rss>']
        with patch('ultron_retrieval.requests.get', return_value=response):
            row = search_news('India')[0]
        self.assertEqual(row['published'], '2026-11-21T08:00:00+00:00')
        self.assertEqual(row['publisher'], 'Publisher')
        self.assertIn('headline only', row['kind'])

    def test_word_and_excel_report_passages_include_location(self):
        doc = self.root / 'report.docx'
        with zipfile.ZipFile(doc, 'w') as z:
            z.writestr('word/document.xml', '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Profit Copper Finch</w:t></w:r></w:p></w:body></w:document>')
        from openpyxl import Workbook
        book = Workbook(); book.active.title = 'Revenue'; book.active.append(['Year', 'Sales']); book.active.append([2026, 12345])
        book.save(self.root / 'report.xlsx'); book.close()
        index = DocumentIndex(self.data)
        self.assertEqual(index.index(doc)['indexed'], 1)
        self.assertEqual(index.index(self.root / 'report.xlsx')['indexed'], 1)
        self.assertIn('Finch', index.search('Finch')[0]['text'])
        row = index.search('12345')[0]
        self.assertIn('sheet Revenue', row['section'])
        self.assertIn('B2: 12345', row['text'])

    def test_qwen_setup_verifies_before_selecting_and_keeps_cloud_choice(self):
        import setup_qwen
        self.cfg.set('brain', 'provider', 'openai')
        responses = [Mock(), Mock(), Mock()]
        responses[0].json.return_value = {'capabilities': ['tools', 'vision']}
        responses[1].json.return_value = {'message': {'content': 'ORANGE42'}}
        responses[2].json.return_value = {'message': {'tool_calls': [{'function': {'name': 'find_apps', 'arguments': {'query': 'Brave'}}}]}}
        with patch('setup_qwen.STATUS', self.root / 'setup.json'), patch('setup_qwen.Config', return_value=self.cfg), patch('setup_qwen.OllamaClient') as client, patch('setup_qwen.requests.post', side_effect=responses):
            client.return_value.host = 'http://127.0.0.1:11434'
            setup_qwen.main()
        self.assertEqual(self.cfg.get('brain', 'model'), 'qwen3.5:4b')
        self.assertEqual(self.cfg.get('brain', 'provider'), 'openai')
        self.assertEqual(json.loads((self.root / 'setup.json').read_text())['stage'], 'ready')

    def test_failed_qwen_vision_check_preserves_existing_model(self):
        import setup_qwen
        original = self.cfg.get('brain', 'model')
        show, vision = Mock(), Mock()
        show.json.return_value = {'capabilities': ['tools', 'vision']}
        vision.json.return_value = {'message': {'content': 'unreadable'}}
        with patch('setup_qwen.STATUS', self.root / 'setup.json'), patch('setup_qwen.Config', return_value=self.cfg), patch('setup_qwen.OllamaClient') as client, patch('setup_qwen.requests.post', side_effect=[show, vision]):
            client.return_value.host = 'http://127.0.0.1:11434'
            with self.assertRaisesRegex(RuntimeError, 'Vision verification'):
                setup_qwen.main()
        self.assertEqual(self.cfg.get('brain', 'model'), original)


if __name__ == '__main__':
    unittest.main()
