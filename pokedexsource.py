"""Fenêtre locale du Pokédex."""
import base64
import json
import threading
import traceback
from time import monotonic, sleep

import webview

from recognition import ROOT, TESTS, cached_metrics, recognize, samples


class Scanner:
    def __init__(self):
        self._busy = threading.Lock()

    def scan(self, index):
        if type(index) is not int or not 0 <= index < len(TESTS):
            raise ValueError("Image inconnue")
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("Une analyse est déjà en cours")
        try:
            # Laisser le temps de lire chaque étape, même avec un modèle en cache.
            previous = None
            deadline = 0

            def progress(step, message):
                nonlocal previous, deadline
                if step != previous:
                    sleep(max(0, deadline - monotonic()))
                    previous = step
                    deadline = monotonic() + 0.8
                self._window.evaluate_js(f"update({step}, {json.dumps(message)})")

            result = recognize(index, progress)
            sleep(max(0, deadline - monotonic()))
            return result
        except Exception:
            traceback.print_exc()
            raise
        finally:
            self._busy.release()


def create_window():
    scanner = Scanner()
    classes, train, val = samples()
    config = dict(count=len(train) + len(val), classes=classes,
                  cached=cached_metrics(classes, train, val) is not None,
                  species=[p.parent.name for p in TESTS],
                  images=[base64.b64encode(p.read_bytes()).decode() for p in TESTS])
    html = (ROOT / "interface.html").read_text(encoding="utf-8")
    html = html.replace('"__POKEDEX_CONFIG__"', json.dumps(config).replace("<", r"\u003c"))
    scanner._window = webview.create_window("Pokédex 3.0", html=html, js_api=scanner,
                                           width=1110, height=800, min_size=(760, 620),
                                           background_color="#10141c")
    return scanner._window


if __name__ == "__main__":
    create_window()
    webview.start()
