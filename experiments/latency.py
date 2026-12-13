"""Local end-to-end loopback benchmark. Always uses a disposable database."""
import http.client
import json
import os
import tempfile
import threading
import time
from contextlib import closing
from http.cookies import SimpleCookie
from wsgiref.simple_server import make_server, WSGIRequestHandler
from pathlib import Path
from unittest.mock import patch

from backend import storage
from backend.catalog import GAMES, RANKER
from backend.bandit.runtime import GameBandit
from server import Application
from .compare import summarize_latency


class Silent(WSGIRequestHandler):
    def log_message(self, fmt, *args):
        pass


def call(address, cookie, route, body=None):
    raw = json.dumps(body) if body is not None else None
    with closing(http.client.HTTPConnection(*address,timeout=5)) as client:
        client.request("GET" if raw is None else "POST", "/api/"+route, raw,
                       {"Cookie":cookie, "Content-Type":"application/json"})
        response = client.getresponse()
        data = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(data)
        new = SimpleCookie(response.getheader("Set-Cookie",""))
        if "pd_duo_session" in new:
            cookie = "pd_duo_session="+new["pd_duo_session"].value
        return cookie,data


def measure():
    timings, build = [],[]
    for _ in range(12):
        start = time.perf_counter_ns()
        GameBandit()
        build.append((time.perf_counter_ns()-start)/1e6)
    with tempfile.TemporaryDirectory() as root, patch.dict(os.environ,{"PLAYDECK_DB":str(Path(root)/"temp.db")}):
        storage.initialize()
        with make_server("127.0.0.1", 0, Application(), handler_class=Silent) as server:
            threading.Thread(target=server.serve_forever,daemon=True).start()
            addr = server.server_address
            try:
                for genres in [[],["Гонки"],["Головоломки"]]*2:
                    cookie,_ = call(addr,"","state")
                    call(addr,cookie,"preferences",{"genres":genres})
                    _,state = call(addr,cookie,"card",{})
                    shown = set()
                    for i in range(len(GAMES)-1):
                        current = state["current"]
                        assert current and current not in shown
                        shown.add(current)
                        start = time.perf_counter_ns()
                        call(addr,cookie,"react",{"game":current,"kind":"skip" if i%3 else "like"})
                        _,state = call(addr,cookie,"card",{})
                        timings.append((time.perf_counter_ns()-start)/1e6)
            finally:
                server.shutdown()
    return {"ranker":RANKER,"games":len(GAMES),"sessions":6,"reactions":len(timings),
            "index_build":summarize_latency(build),"react_plus_card":summarize_latency(timings)}


if __name__=="__main__":
    print(json.dumps(measure(),indent=2))
