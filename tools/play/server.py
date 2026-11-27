#!/usr/bin/env python3
"""Play the engine in the browser, with chess.com-style premoves. Standard library only.

  python3 tools/play/server.py [--port 8765] [--engine build/release/engine]

Opens http://localhost:8765. Any number of premoves can be queued while the engine thinks;
each one is played the moment the engine has moved, without using any of your clock.
Right-click cancels them. Every game is saved to games/ after each move, and "Analyse"
runs the coach on it (tools/coach/coach.py analyze).
"""
import argparse
import errno
import json
import re
import subprocess
import sys
import threading
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "tools" / "coach"))
from coach import Engine, win_prob  # noqa: E402

GAMES = ROOT / "games"
STATIC = {"/": ("index.html", "text/html"), "/chess.min.js": ("chess.min.js", "text/javascript")}

LESSONS = [
    {"id": "opening-principles", "category": "Opening", "title": "Opening principles", "level": "Beginner",
     "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
     "side": "w", "prompt": "Develop quickly, control the center, and castle.",
     "answer": "e2e4", "explanation": "1.e4 takes the center and opens lines for the queen and bishop."},
    {"id": "italian-trap", "category": "Opening trap", "title": "The Italian Game trap", "level": "Intermediate",
     "fen": "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 2 3",
     "side": "w", "prompt": "Attack f7 while developing. Look for a fast mate threat.",
     "answer": "f1c1", "explanation": "In this position, finish development first; Nc6 threatens d4 and attacks must respect that counterplay."},
    {"id": "scholars-defense", "category": "Trap defense", "title": "Defend against Scholar's Mate", "level": "Beginner",
     "fen": "rnbqkbnr/pppp1ppp/8/4p3/2B1P3/8/PPPP1PPP/RNBQK1NR w KQkq - 2 3",
     "side": "w", "prompt": "If you are Black, stop Qh5 and Bxf7 before attacking. G6 is a reliable square for the king's bishop defense.",
     "answer": "g8f6", "explanation": "After 1.e4 e5 2.Bc4, 2...Nf6 develops a piece and defends h5/f7's weakness from an active position."},
    {"id": "fork", "category": "Tactics", "title": "Knight forks", "level": "Intermediate",
     "fen": "r1bqkb1r/ppp2ppp/2n2n2/3pp3/8/2NP1N2/PPP1PPPP/R1BQKB1R w KQkq - 0 5",
     "side": "w", "prompt": "Find one move that attacks two valuable targets at once.",
     "answer": "f3d4", "explanation": "Centralize your knight only when it creates threats. A knight fork is best when it attacks material with no safe reply."},
    {"id": "pins", "category": "Tactics", "title": "Absolute and relative pins", "level": "Intermediate",
     "fen": "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 4 6",
     "side": "w", "prompt": "Look for a line that prevents a piece from moving without exposing the king.",
     "answer": "c1g5", "explanation": "Bg5 pins a knight to the queen or king depending on the position. Before pinning, confirm the pinned piece cannot escape."},
]


def eval_choices():
    """Evaluations the engine can play with: PeSTO plus every trained weight file."""
    out = ["PeSTO"]
    out += [f"Learned {p.stem}" for p in sorted((ROOT / "evals" / "learned").glob("gen*.txt"))]
    out += [f"NNUE {p.stem}" for p in sorted((ROOT / "evals" / "nnue").glob("net*.nnue"))]
    return out


# Options the page sets through its own controls (or the server needs), not the generic list.
OWN_CONTROLS = {"Style", "Variety", "Contempt", "Eval", "EvalFile", "NNUEFile", "ThinkAloud"}
# Defaults for play that differ from the engine's own.
PLAY_DEFAULTS = {"Hash": "64"}


def engine_options(path):
    """The engine's UCI options, from its 'uci' reply, for the page's settings panel."""
    out = subprocess.run([path], input="uci\nquit\n", capture_output=True, text=True).stdout
    options = []
    for line in out.splitlines():
        m = re.match(r"option name (.+?) type (\w+)(.*)", line)
        if not m or m.group(1) in OWN_CONTROLS or m.group(2) == "button":
            continue
        name, kind, rest = m.groups()
        opt = {"name": name, "type": kind}
        d = re.search(r" default (.*?)(?= min | max | var |$)", rest)
        opt["default"] = PLAY_DEFAULTS.get(name, d.group(1).strip() if d else "")
        for key in ("min", "max"):
            v = re.search(rf" {key} (-?\d+)", rest)
            if v:
                opt[key] = int(v.group(1))
        if kind == "combo":
            opt["vars"] = re.findall(r" var (\S+)", rest)
        options.append(opt)
    return options


def eval_options(choice):
    kind, _, name = choice.partition(" ")
    if kind == "Learned":
        return [("Eval", "Learned"), ("EvalFile", ROOT / "evals" / "learned" / f"{name}.txt")]
    if kind == "NNUE":
        return [("Eval", "NNUE"), ("NNUEFile", ROOT / "evals" / "nnue" / f"{name}.nnue")]
    return [("Eval", "PeSTO")]


class Game:
    """One engine process, restarted for every new game so options start clean."""

    def __init__(self, path):
        self.path = path
        self.options = engine_options(path)
        self.engine = None
        self.lock = threading.Lock()

    def new(self, settings):
        with self.lock:
            if self.engine:
                self.engine.send("quit")
            known = {o["name"] for o in self.options}
            options = [(k, v) for k, v in PLAY_DEFAULTS.items()]
            options += [(k, v) for k, v in settings.get("options", {}).items() if k in known]
            options += [("ThinkAloud", "true"),
                       ("Style", settings.get("style", "Objective")),
                       ("Variety", int(settings.get("variety", 0))),
                       ("Contempt", int(settings.get("contempt", 0)))]
            options += eval_options(settings.get("eval", "PeSTO"))
            self.engine = Engine(self.path, options)
            self.engine.send("ucinewgame")

    def go(self, req):
        """The engine's move for the game so far, with its score and its reason."""
        with self.lock:
            e = self.engine
            e.set_position("startpos", req["moves"])
            e.send("go wtime {wtime} btime {btime} winc {winc} binc {binc}".format(
                **{k: max(0, int(req[k])) for k in ("wtime", "btime", "winc", "binc")}))
            out = e.read_until("bestmove")
        score, reason = None, ""
        for line in out:
            m = re.search(r" score (cp|mate) (-?\d+)", line)
            if m and line.startswith("info"):
                score = {"kind": m.group(1), "value": int(m.group(2))}
            if "[think] decision: " in line:
                reason = line.split("[think] decision: ", 1)[1]
        return {"move": out[-1].split()[1], "score": score, "reason": reason}

    def coach_hint(self, req):
        start = req.get("start", "startpos")
        moves = req.get("moves", [])
        with self.lock:
            e = self.engine
            temporary = e is None
            if temporary:
                e = Engine(self.path)
            try:
                lines = e.analyse(start, moves, int(req.get("time", 350)), multipv=2)
                if not lines:
                    return {"best": "", "line": [], "score": None}
                score, line = lines[0]
                san = e.san(start, moves, line[:6])
                return {"best": san[0] if san else "", "line": san, "score": score,
                        "alternatives": len(lines)}
            finally:
                if temporary:
                    e.quit()

    def coach_feedback(self, req):
        before_moves = req.get("before", [])
        after_moves = req.get("moves", [])
        played = req.get("played", "")
        with self.lock:
            before = self.engine.analyse("startpos", before_moves, int(req.get("time", 350)), multipv=2)
            after = self.engine.analyse("startpos", after_moves, int(req.get("time", 350)), multipv=1)
            if not before:
                return {"verdict": "", "best": "", "comment": ""}
            best_score, best_line = before[0]
            after_score = -after[0][0] if after else best_score
            loss = max(0.0, win_prob(best_score) - win_prob(after_score))
            best_san = self.engine.san("startpos", before_moves, best_line[:1])
            motifs = self.engine.motifs("startpos", before_moves, played) if played else []
            if loss >= 0.20:
                verdict = "Blunder"
            elif loss >= 0.10:
                verdict = "Mistake"
            elif loss >= 0.05:
                verdict = "Inaccuracy"
            elif before_line_is_best(best_line, played):
                verdict = "Best move"
            else:
                verdict = "Good move"
            comment = (f"The engine preferred {best_san[0]}." if best_san else "")
            if motifs:
                comment += (" " if comment else "") + motifs[0]
            return {"verdict": verdict, "loss": round(loss, 3), "best": best_san[0] if best_san else "",
                    "comment": comment}


def before_line_is_best(best_line, played):
    return bool(best_line and played and played == best_line[0])


def safe_name(name):
    # No dots in the stem: the coach derives its report names with Path.with_suffix.
    return re.sub(r"[^A-Za-z0-9_-]", "_", name.removesuffix(".pgn")) + ".pgn"


def make_handler(game):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in STATIC:
                file, ctype = STATIC[self.path]
                self.reply(200, (HERE / file).read_bytes(), ctype)
            elif self.path.startswith("/games/"):
                name = self.path[len("/games/"):].split("?")[0]
                path = GAMES / Path(name).name
                if path.exists() and path.suffix in (".html", ".pgn"):
                    ctype = "text/html" if path.suffix == ".html" else "application/x-chess-pgn"
                    self.reply(200, path.read_bytes(), ctype)
                else:
                    self.reply(404, {"error": "report not found"})
            elif self.path == "/api/info":
                self.reply(200, {"evals": eval_choices(), "options": game.options, "lessons": LESSONS})
            else:
                self.reply(404, {"error": "not found"})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            try:
                if self.path == "/api/new":
                    game.new(req)
                    self.reply(200, {"ok": True})
                elif self.path == "/api/go":
                    self.reply(200, game.go(req))
                elif self.path == "/api/coach/hint":
                    self.reply(200, game.coach_hint(req))
                elif self.path == "/api/coach/feedback":
                    self.reply(200, game.coach_feedback(req))
                elif self.path == "/api/save":
                    GAMES.mkdir(exist_ok=True)
                    path = GAMES / safe_name(req["file"])
                    path.write_text(req["pgn"] + "\n")
                    self.reply(200, {"path": str(path.relative_to(ROOT))})
                elif self.path == "/api/analyze":
                    path = GAMES / safe_name(req["file"])
                    out = path.with_name(path.stem + "-analysis")
                    subprocess.run([sys.executable, str(ROOT / "tools" / "coach" / "coach.py"), "analyze",
                                    str(path), "--out", str(out)], check=True, capture_output=True)
                    report = out.with_suffix(".html")
                    self.reply(200, {"report": str(report.relative_to(ROOT)),
                                     "url": "/games/" + report.name,
                                     "pgn": str(out.with_suffix(".pgn").relative_to(ROOT))})
                else:
                    self.reply(404, {"error": "not found"})
            except Exception as ex:  # report to the page instead of dropping the connection
                self.reply(500, {"error": str(ex)})

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--engine", default=str(ROOT / "build" / "release" / "engine"))
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    url = f"http://localhost:{args.port}"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(Game(args.engine)))
    except OSError as ex:
        if ex.errno != errno.EADDRINUSE:
            raise
        try:  # our own server already running there: just show it
            urllib.request.urlopen(url + "/api/info", timeout=2)
        except OSError:
            sys.exit(f"Port {args.port} is used by another program; try --port {args.port + 1}")
        print(f"Already running at {url}")
        if not args.no_browser:
            webbrowser.open(url)
        return
    print(f"Playing at {url} (Ctrl-C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
