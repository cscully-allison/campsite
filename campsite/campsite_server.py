"""Flask server for Campsite analysis backend."""

import asyncio
import json

from flask import Flask, request, jsonify
from flask_cors import CORS

from .campsite_lib.utils import log
from .campsite_lib.analysis_graph import direct_analysis
from .campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict
from .campsite_lib.extract.check import check_artifacts, nl_fields_from_text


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

        # NL→IR comparison when an NL hypothesis is given; otherwise the IR extraction alone,
        # reporting fields the formal IR cannot decide (low confidence)
        nl_fields = nl_fields_from_text(nl_hyp) if nl_hyp else None
        checked = check_artifacts(nl_fields=nl_fields, ir_text=hyp_text)
        violations = [f for f in checked["failures"] if f["invariantID"] != "ir.parse"]
        if not nl_hyp and checked["ir"]:
            violations += [{"invariantID": fid, "violationType": "unresolved_in_ir",
                            "message": f"{fid}: {p.get('notes', 'low-confidence extraction')}",
                            "criticality": "warn", "expected": None,
                            "observed": checked["ir"]["fields"].get(fid)}
                           for fid, p in checked["ir"]["provenance"].items() if p.get("confidence") == "low"]

        return jsonify({
            "parsed": ir_dict,
            "parseErrors": parse_errors,
            "violations": violations,
            "fields": (checked["ir"] or {}).get("fields"),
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
