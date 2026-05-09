from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# ================= LOAD MODELS =================
heart_model = pickle.load(open("models/heart.pkl", "rb"))
diabetes_model = pickle.load(open("models/diabetes.pkl", "rb"))
liver_model = pickle.load(open("models/liver.pkl", "rb"))

# ================= LOAD SCALERS =================
try:
    heart_scaler = pickle.load(open("models/scaler_heart.pkl", "rb"))
except:
    heart_scaler = None

try:
    diabetes_scaler = pickle.load(open("models/scaler_diabetes.pkl", "rb"))
except:
    diabetes_scaler = None

try:
    liver_scaler = pickle.load(open("models/scaler_liver.pkl", "rb"))
except:
    liver_scaler = None


# ================= HOME =================
@app.route('/')
def home():
    return render_template('index.html')


# ================= HEART =================
@app.route('/heart')
def heart():
    return render_template('heart.html')


@app.route('/predict_heart', methods=['POST'])
def predict_heart():
    try:
        data = [[
            float(request.form.get('a', 0)),
            float(request.form.get('b', 0)),
            float(request.form.get('c', 0)),
            float(request.form.get('d', 0)),
            float(request.form.get('e', 0)),
            float(request.form.get('f', 0)),
            float(request.form.get('g', 0)),
            float(request.form.get('h', 0)),
            float(request.form.get('i', 0)),
            float(request.form.get('j', 0)),
            float(request.form.get('k', 0)),
            float(request.form.get('l', 0)),
            float(request.form.get('m', 0))
        ]]

        if heart_scaler:
            data = heart_scaler.transform(data)

        pred = heart_model.predict(data)[0]

        if pred == 1:
            result = "Heart Disease Detected ❌"
            precautions = ["Avoid oily food", "Exercise regularly", "Reduce stress", "Quit smoking", "Monitor BP"]
            routines = ["Morning walk", "Eat fruits", "Drink water", "Sleep 7-8 hrs", "Check BP regularly"]
            prescription = ["Consult cardiologist", "Take medicines", "Regular ECG test", "Avoid alcohol"]
        else:
            result = "No Heart Disease ✅"
            precautions = ["Maintain healthy diet", "Avoid stress", "Regular checkup"]
            routines = ["Daily exercise", "Good sleep", "Balanced lifestyle"]
            prescription = ["No medication required"]

    except Exception as e:
        print("HEART ERROR:", e)
        result = "Invalid Input ❌"
        precautions = routines = prescription = []

    return render_template("result.html",
                           prediction=result,
                           precautions=precautions,
                           routines=routines,
                           prescription=prescription)


# ================= DIABETES =================
@app.route('/diabetes')
def diabetes():
    return render_template('diabetes.html')


@app.route('/predict_diabetes', methods=['POST'])
def predict_diabetes():
    try:
        data = [[
            float(request.form.get('a', 0)),
            float(request.form.get('b', 0)),
            float(request.form.get('c', 0)),
            float(request.form.get('d', 0)),
            float(request.form.get('e', 0)),
            float(request.form.get('f', 0)),
            float(request.form.get('g', 0)),
            float(request.form.get('h', 0))
        ]]

        if diabetes_scaler:
            data = diabetes_scaler.transform(data)

        pred = diabetes_model.predict(data)[0]

        if pred == 1:
            result = "Diabetes Detected ❌"
            precautions = ["Avoid sugar", "Exercise daily", "Maintain weight", "Balanced diet", "Monitor glucose"]
            routines = ["Morning walk", "Drink water", "Eat fiber food", "Take medicines", "Check sugar daily"]
            prescription = ["Consult doctor", "Insulin if needed", "Regular blood test"]
        else:
            result = "No Diabetes ✅"
            precautions = ["Maintain healthy diet", "Avoid excess sugar"]
            routines = ["Stay active", "Drink water", "Regular checkup"]
            prescription = ["No medication required"]

    except Exception as e:
        print("DIABETES ERROR:", e)
        result = "Invalid Input ❌"
        precautions = routines = prescription = []

    return render_template("result.html",
                           prediction=result,
                           precautions=precautions,
                           routines=routines,
                           prescription=prescription)


# ================= LIVER =================
@app.route('/liver')
def liver():
    return render_template('liver.html')


@app.route('/predict_liver', methods=['POST'])
def predict_liver():
    try:
        data = [[
            float(request.form.get('a', 0)),
            float(request.form.get('b', 0)),
            float(request.form.get('c', 0)),
            float(request.form.get('d', 0)),
            float(request.form.get('e', 0)),
            float(request.form.get('f', 0)),
            float(request.form.get('g', 0)),
            float(request.form.get('h', 0)),
            float(request.form.get('i', 0)),
            float(request.form.get('j', 0))
        ]]

        if liver_scaler:
            data = liver_scaler.transform(data)

        pred = liver_model.predict(data)[0]

        if pred == 1:
            result = "Liver Disease Detected ❌"
            precautions = ["Avoid alcohol", "Eat healthy", "Stay hydrated", "Avoid oily food", "Exercise regularly"]
            routines = ["Drink warm water", "Eat fruits", "Sleep properly", "Light exercise", "Regular checkups"]
            prescription = ["Consult hepatologist", "Liver test", "Avoid toxins"]
        else:
            result = "No Liver Disease ✅"
            precautions = ["Avoid alcohol", "Balanced diet", "Stay hydrated"]
            routines = ["Healthy eating", "Exercise", "Proper sleep"]
            prescription = ["No medication required"]

    except Exception as e:
        print("LIVER ERROR:", e)
        result = "Invalid Input ❌"
        precautions = routines = prescription = []

    return render_template("result.html",
                           prediction=result,
                           precautions=precautions,
                           routines=routines,
                           prescription=prescription)


# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True)