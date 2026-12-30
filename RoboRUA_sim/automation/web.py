"""Authenticated front door. No open proxy to either private HTTP service."""
from http.client import HTTPException
import json
import re
from urllib.parse import parse_qs, urlencode, urlparse

from . import ROOT
from skyrua.board.manager import Handler, STATIC as BOARD_STATIC

STATIC = ROOT / "automation/static"
PAGES = {"/": (STATIC / "index.html", "text/html; charset=utf-8"),
         "/app.js": (STATIC / "app.js", "text/javascript"),
         "/app.css": (STATIC / "app.css", "text/css"),
         "/precision.js": (BOARD_STATIC / "precision.js", "text/javascript"),
         "/precision.css": (BOARD_STATIC / "precision.css", "text/css")}


class Conflict(ValueError):
    pass


class AutoHandler(Handler):
    def do_GET(self):
        url = urlparse(self.path)
        if not self._allowed(url):
            return
        if url.path == "/go":
            return self._send(302, b"", "text/plain", {"Location": "/"})
        if url.path in PAGES:
            page, mime = PAGES[url.path]
            return self._send(200, page.read_bytes(), mime,
                              {"Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY",
                               "X-Content-Type-Options": "nosniff"})
        if url.path == "/api/state":
            return self._json(self.manager.public_state())
        match = re.fullmatch(r"/api/([0-9a-f]{32})/(cells|views|locate|pin|memory/[0-9a-f]{32}\.jpg"
                             r"|(?:frame|reference|picture)/[\w-]+\.jpg)", url.path)
        if not match:
            return self._refuse(404, "没有此资源")
        try:
            rt = self.manager.resource(match[1])
            path = match[2]
            if path == "reference/0.jpg":
                return self._picture(rt.photo)
            if path == "cells":
                return self._json(rt.run.cells())
            if path in ("views", "locate", "pin") or path.startswith("memory/"):
                if path in ("locate", "pin"):
                    params = parse_qs(url.query)
                    fields = ("frame", "camera") if path == "pin" else ("frame", "camera", "x", "y")
                    if any(len(params.get(key, [])) != 1 for key in fields):
                        return self._refuse(400, "请选择画面中的一个像素")
                    query = {key: params[key][0] for key in fields}
                    if (query["camera"] not in rt.cameras or not re.fullmatch(r"[0-9a-f]{32}", query["frame"])
                            or any(not re.fullmatch(r"[0-9]{1,5}", query[key]) for key in fields[2:])):
                        return self._refuse(400, "相机、帧编号或像素无效")
                    path += "?" + urlencode(query)
                status, data, mime = rt.run.ask("GET", "/" + path, timeout=8)
                self.manager.resource(match[1])  # A slow capture can finish during a round switch.
                return self._send(status, data, mime)
            kind, name = path[:-4].split("/")
            if kind == "picture" and re.fullmatch(r"[0-9]{1,9}", name):
                return self._picture(rt.run.picture(int(name)))
            if kind == "frame" and name in rt.cameras:
                status, data, _ = rt.run.frame(name)
                if status == 200:
                    return self._picture(data)
                return self._refuse(503, "相机暂时不可用，请重新观察")
            return self._refuse(404, "没有此图片")
        except Conflict as exc:
            self._refuse(409, str(exc))
        except (OSError, HTTPException, ValueError):
            self._refuse(503, "本轮服务暂不可用")

    def do_POST(self):
        url = urlparse(self.path)
        size = self.headers.get("Content-Length", "0")
        if "Transfer-Encoding" in self.headers or not re.fullmatch(r"[0-9]{1,9}", size) or int(size) > 1 << 20:
            self.close_connection = True
            return self._refuse(413, "请求过大或缺少长度")
        raw = self.rfile.read(int(size))
        if not self._allowed(url):
            return
        origin = self.headers.get("Origin")
        if origin and origin != "http://" + self.headers.get("Host", ""):
            return self._refuse(403, "请从实验页面操作")
        match = re.fullmatch(r"/api/([0-9a-f]{32})/(start|code|end|give_up|report|halt|go_on|camera|heartbeat)", url.path)
        if not match:
            return self._refuse(404, "请使用本轮实验接口")
        try:
            body = json.loads(raw or b"{}")
            if not isinstance(body, dict):
                raise ValueError
            result = self.manager.action(match[1], match[2], body)
            self._json(result)
        except Conflict as exc:
            self._refuse(409, str(exc))
        except (ValueError, RecursionError):
            self._refuse(400, "请求内容无效")
        except (OSError, HTTPException):
            self._refuse(503, "执行结果未知，请核对记录和相机，避免重复动作")
