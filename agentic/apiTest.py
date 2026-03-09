# api.py
from flask import Flask, request, jsonify
from flask_cors import CORS
from selenium_controller import SeleniumController

app = Flask(__name__)
CORS(app)

controller = SeleniumController()

@app.route("/navigate", methods=["POST"])
def navigate():
    url = request.json.get("url")
    result = controller.go_to_url(url)
    return jsonify({"result": result})

@app.route("/click", methods=["POST"])
def click():
    data = request.json
    result = controller.click_element(data["by"], data["identifier"])
    return jsonify({"result": result})

@app.route("/type", methods=["POST"])
def type_into():
    data = request.json
    result = controller.type_into_element(data["by"], data["identifier"], data["text"])
    return jsonify({"result": result})

@app.route("/inspect", methods=["GET"])
def inspect():
    page_data = controller.inspect_page()
    return jsonify(page_data)

if __name__ == "__main__":
    app.run(port=5001)
