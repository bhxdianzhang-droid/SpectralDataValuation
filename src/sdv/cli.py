from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

from . import __version__
from .config import ProbeConfig, SelectionConfig
from .synthesizer import DeepSeekClient


def _run_http_server(host: str, port: int, model_name: str, rank: int, max_seq_len: int) -> None:
    state: Dict[str, Any] = {"model_name": model_name, "rank": rank, "max_seq_len": max_seq_len}

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/", "/health"):
                self._send_json(200, {"status": "ok", "service": "sdv", "version": __version__, "model": state["model_name"]})
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path != "/score":
                self._send_json(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            try:
                req = json.loads(body.decode("utf-8"))
                texts = req.get("texts", [])
                budget_ratio = float(req.get("budget_ratio", 0.05))
                if not isinstance(texts, list) or len(texts) < 2:
                    self._send_json(400, {"error": "texts must be a list of at least 2 strings"})
                    return
                if "model_obj" not in state:
                    from .models import load_model_and_tokenizer
                    state["model_obj"], state["tokenizer"] = load_model_and_tokenizer(state["model_name"])
                from .models import tokenize_texts
                from .probe import SpectralProbe
                from .selector import SDVSelector

                ids, mask = tokenize_texts(state["tokenizer"], texts, max_seq_len=state["max_seq_len"])
                n_pilot = min(64, max(2, len(texts) // 4))
                cfg = ProbeConfig(rank_per_layer=state["rank"], max_seq_len=state["max_seq_len"])
                with SpectralProbe(state["model_obj"], cfg) as probe:
                    sketch = probe.fit_basis(ids[:n_pilot], mask[:n_pilot])
                    proj, losses, toks = probe.project_dataset(ids, mask)
                selector = SDVSelector(SelectionConfig(budget_ratio=budget_ratio))
                k_sel = max(1, min(len(texts), int(round(len(texts) * budget_ratio))))
                res = selector.select(proj, losses, toks, sketch, k_select=k_sel)
                self._send_json(
                    200,
                    {
                        "selected_indices": res.selected_indices,
                        "initial_scores": [float(x) for x in res.initial_scores],
                    },
                )
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), _Handler)
    print(f"SDV scoring service listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="sdv",
        description="SDV: Spectral Data Valuation — State-Dependent Data Selection & Synthesis",
    )
    parser.add_argument("--version", action="version", version=f"sdv {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_check = sub.add_parser("check", help="Verify PyTorch GPU, Transformers, and DeepSeek API")
    p_check.add_argument("--skip-api", action="store_true")

    p_score = sub.add_parser("score", help="Score a JSONL candidate pool with SDV")
    p_score.add_argument("--model", required=True, help="HuggingFace model name or local path")
    p_score.add_argument("--pool", required=True, help="Path to JSONL with 'text' field")
    p_score.add_argument("--output", required=True, help="Path to output JSON scores")
    p_score.add_argument("--budget-ratio", type=float, default=0.05)
    p_score.add_argument("--rank", type=int, default=64)
    p_score.add_argument("--max-seq-len", type=int, default=512)

    p_serve = sub.add_parser("serve", help="Run HTTP scoring service for Linux deployment")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--model", default="allenai/OLMo-2-0425-1B")
    p_serve.add_argument("--rank", type=int, default=64)
    p_serve.add_argument("--max-seq-len", type=int, default=512)

    args = parser.parse_args(argv)
    if args.command == "check":
        import torch
        import transformers

        info = {
            "sdv_version": __version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
        if not args.skip_api and os.getenv("DEEPSEEK_API_KEY"):
            client = DeepSeekClient()
            reply = client.chat([{"role": "user", "content": "Reply with OK only."}], temperature=0.0, max_tokens=8)
            info["deepseek_model"] = client.model
            info["deepseek_reply"] = reply
        print(json.dumps(info, indent=2))
        return 0

    if args.command == "score":
        from .models import load_model_and_tokenizer, tokenize_texts
        from .probe import SpectralProbe
        from .selector import SDVSelector

        rows = [json.loads(line) for line in Path(args.pool).read_text(encoding="utf-8").splitlines() if line.strip()]
        texts = [r["text"] for r in rows]
        model, tok = load_model_and_tokenizer(args.model)
        ids, mask = tokenize_texts(tok, texts, max_seq_len=args.max_seq_len)
        n_pilot = min(64, max(8, len(texts) // 10))
        cfg = ProbeConfig(rank_per_layer=args.rank, max_seq_len=args.max_seq_len)
        with SpectralProbe(model, cfg) as probe:
            sketch = probe.fit_basis(ids[:n_pilot], mask[:n_pilot])
            proj, losses, toks = probe.project_dataset(ids, mask)
        selector = SDVSelector(SelectionConfig(budget_ratio=args.budget_ratio))
        k_sel = max(1, int(round(len(texts) * args.budget_ratio)))
        res = selector.select(proj, losses, toks, sketch, k_select=k_sel)
        Path(args.output).write_text(
            json.dumps(
                {
                    "selected_indices": res.selected_indices,
                    "initial_scores": [float(x) for x in res.initial_scores],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Selected {len(res.selected_indices)}/{len(texts)} examples -> {args.output}")
        return 0

    if args.command == "serve":
        _run_http_server(args.host, args.port, args.model, args.rank, args.max_seq_len)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
