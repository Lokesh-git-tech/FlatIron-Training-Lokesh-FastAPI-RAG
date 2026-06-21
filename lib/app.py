from __future__ import annotations

from flask import Flask, jsonify, request

from lib.ai_client import generate_response
from lib.company_documents import COMPANY_DOCUMENTS
from lib.rag_service import build_prompt, retrieve_context, source_metadata


def create_app():
    app = Flask(__name__)

    @app.get("/api/health")
    def health_check():
        return jsonify({"status": "ok"})

    @app.post("/api/ask")
    def ask_question():
        data = request.get_json(silent=True)

        query = data.get("query") if data else None

        if not isinstance(query, str):
            return jsonify({"error": "Query must be a non-empty string"}), 400

        if query.strip() == "":
            return jsonify({"error": "Query cannot be blank"}), 400

        matches = retrieve_context(
            query,
            COMPANY_DOCUMENTS
        )

        if not matches:
            return jsonify(
                {
                    "query": query,
                    "answer": (
                        "The available company documents do not contain enough "
                        "information to answer that question."
                    ),
                    "sources": [],
                }
            ), 200

        prompt = build_prompt(query, matches)

        try:
            answer = generate_response(prompt)

        except RuntimeError:
            return jsonify(
                {
                    "error": "Model service unavailable"
                }
            ), 503

        sources = []

        for match in matches:
            sources.append(source_metadata(match))

        return jsonify(
            {
                "query": query,
                "answer": answer,
                "sources": sources,
            }
        ), 200

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=True)