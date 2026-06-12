from flask import Flask, render_template, request, jsonify
import pickle

app = Flask(__name__)

# Load Model
model = pickle.load(open("parkinsons_model.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json

        patient_name = data["patient_name"]
        features = data["features"]

        prediction = model.predict([features])

        if prediction[0] == 1:
            result = "⚠️ Parkinson's Disease Detected"
        else:
            result = "✅ No Parkinson's Disease Detected"

        return jsonify({
            "patient_name": patient_name,
            "result": result
        })

    except Exception as e:
        return jsonify({
            "result": str(e)
        })

if __name__ == '__main__':
    app.run(debug=True)