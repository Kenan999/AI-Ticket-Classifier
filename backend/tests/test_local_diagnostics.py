import json, os, tempfile, threading, unittest
from unittest.mock import patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer
from backend.llms.local.runtime import Handler, CATALOG, CURRENT
from backend.llms.local import diagnostics as local_diagnostics

class RuntimeDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.env=patch.dict(os.environ,{"EVALUATION_DB_PATH":self.tmp.name+"/history.sqlite3", "OBSERVATION_DB_PATH":self.tmp.name+"/observation.sqlite3"})
        self.env.start()
        self.server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.base="http://127.0.0.1:"+str(self.server.server_port)
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join()
        self.env.stop();self.tmp.cleanup()
    def request(self, payload):
        try:
            with urlopen(Request(self.base+"/v1/chat/completions",data=json.dumps(payload).encode(),
                                 headers={"Content-Type":"application/json"})) as r:
                return r.status,json.load(r)
        except HTTPError as e:return e.code,json.load(e)
    def test_internal_error_is_stored_retrievable_and_redacted(self):
        CURRENT["stage"]="load_model"
        with patch("backend.llms.local.runtime.complete",side_effect=MemoryError("secret customer prompt")):
            status,body=self.request({"model":CATALOG[0]["model"],"messages":[]})
        self.assertEqual(status,500)
        ident=body["request_id"]
        with urlopen(self.base+"/v1/errors/"+ident) as r:event=json.load(r)
        self.assertEqual(event["error_type"],"MemoryError")
        self.assertEqual(event["stage"],"load_model")
        self.assertNotIn("secret customer prompt",json.dumps(event))
        self.assertEqual(local_diagnostics.get(ident),event)
    def test_invalid_payload_has_diagnostic(self):
        status,body=self.request([])
        self.assertEqual(status,400)
        self.assertEqual(body["diagnostic"]["stage"],"parse_request")
    def test_runtime_error_reaches_evaluation_history_and_screen(self):
        from backend.evaluation.evaluate import run_evaluation
        from backend.evaluation import history
        from streamlit.testing.v1 import AppTest
        for batch in (False, True):
            CURRENT["stage"]="load_model"
            with patch("backend.llms.local.runtime.complete",side_effect=MemoryError("private payload")):
                results=run_evaluation(
                    [{"ticket_id":"isolated-error","text":"Invoice please","expected":"INVOICE"}],
                    provider="local-qwen3-v1",batch=batch,mode="isolated-verification",
                    environment={"LOCAL_LLM_ENDPOINT":self.base+"/v1/chat/completions",
                                 "EVALUATION_REQUEST_INTERVAL_SECONDS":"0"})
            self.assertTrue(results[0]["error"])
            data=history.detail(history.runs()[0]["id"])
            self.assertEqual(data["run"]["status"],"completed_with_errors")
            response=json.loads(data["requests"][0]["response_json"])
            self.assertEqual(response["diagnostic"]["error_type"],"MemoryError")
            self.assertNotIn("private payload",json.dumps(data))
            app=AppTest.from_string("from backend.evaluation.history_view import render\nrender()").run()
            self.assertFalse(app.exception)
            self.assertTrue(any("MemoryError" in x.value and "load_model" in x.value for x in app.error))

    def test_success_is_unchanged(self):
        expected={"choices":[{"message":{"content":"hello"}}]}
        with patch("backend.llms.local.runtime.complete",return_value=expected):
            status,body=self.request({})
        self.assertEqual((status,body),(200,expected))

if __name__=="__main__":unittest.main()
