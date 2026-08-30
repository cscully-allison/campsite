"""Flask server for Campsite analysis backend."""

import asyncio
import json

from flask import Flask, request, jsonify
from flask_cors import CORS

from .campsite_lib.utils import log
from .campsite_lib.analysis_graph import direct_analysis
from .campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict
from .campsite_lib.si_checkers import SICheckRunner
from .campsite_lib.nl_extractors import NLExtractor


def create_app() -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)
    CORS(app)

    query_count = [0]

    def run_async(coro):
        """Run an async coroutine in a synchronous context."""
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        return loop.run_until_complete(coro)

    @app.route("/ping", methods=["GET"])
    def ping():
        """Health check endpoint."""
        query_count[0] += 1
        return str(query_count[0])

    @app.route("/parse", methods=["POST"])
    def parse():
        """Parse a formal hypothesis and run semantic invariant checks."""
        data = request.get_json()
        hyp_text = data.get("hyp", "")
        nl_hyp = data.get("nl_hyp", "")

        parse_result = parse_hypothesis(hyp_text)
        ir_dict = hypothesis_to_dict(parse_result.hypothesis)
        parse_errors = [hypothesis_to_dict(e) for e in parse_result.errors]

        runner = SICheckRunner()
        if nl_hyp:
            nl_extractor = NLExtractor()
            nl_values = nl_extractor.extract_all(nl_hyp)
            violations = runner.run_all(nl_values=nl_values, ir=ir_dict)
        else:
            violations = runner.run_ir_only(ir=ir_dict)

        return jsonify({
            "parsed": ir_dict,
            "parseErrors": parse_errors,
            "violations": [v.to_dict() for v in violations],
        })

    @app.route("/direct_analyze", methods=["POST"])
    def direct_analyze():
        """Direct analysis: hypothesis → artifact with no clarification loop."""
        data = request.get_json()
        question = data.get("question", "")
        data_summary = data.get("dataSummary", {})
        hypothesis_only = data.get("hypothesisOnly", False)
        contextual_information = data.get("contextual_information", None)

        try:
            result = run_async(direct_analysis(
                question, data_summary,
                hypothesis_only=hypothesis_only,
                contextual_information=contextual_information,
            ))
            vega_spec = (
                json.loads(result["vega_lite_spec"])
                if result.get("vega_lite_spec")
                else None
            )
            return jsonify({
                "hypothesis": result["hypothesis"],
                "vega_lite_spec": vega_spec,
                "code": result.get("code"),
                "explanation": result.get("explanation"),
            })
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/generate_artifact", methods=["POST"])
    def generate_artifact_endpoint():
        """Generate a visualization artifact from a hypothesis."""
        from .campsite_lib.artifact_gen import generate_artifact

        data = request.get_json()
        hypothesis = data.get("hypothesis", "")
        data_summary = data.get("dataSummary", {})
        contextual_information = data.get("contextual_information", None)

        try:
            result = run_async(generate_artifact(
                hypothesis=hypothesis,
                data_summary=data_summary,
                contextual_information=contextual_information,
            ))
            return jsonify({
                "vega_lite_spec": result.parsed_vega_lite_spec,
                "code": result.python_code,
                "explanation": result.explanation,
            })
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    return app


app = create_app()


def run_server(host: str = "127.0.0.1", port: int = 3000):
    """Run the Flask server."""
    print(f"READY:{port}")
    app.run(host=host, port=port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    run_server(port=port)
