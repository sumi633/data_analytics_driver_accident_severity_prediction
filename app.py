
from flask import Flask,request, url_for, redirect, render_template
import pickle
import numpy as np

app = Flask(__name__)

test=pickle.load(open('test1.pkl','rb'))


@app.route('/')
def home():
    return render_template('index.html')

@app.route('/home1')
def home1():
    return render_template('index.html')
@app.route('/pred')
def pred():
    return render_template('t.html')

@app.route('/cm')
def cm():
    return render_template('cm.html')

@app.route('/chart')
def chart():
    return render_template('chart.html')

@app.route('/aboutus')
def aboutus():
    return render_template('aboutus.html')

@app.route('/predict',methods=['POST','GET'])
def predict():
    int_features=[int(x) for x in request.form.values()]
    final=[np.array(int_features)]
    print(int_features)
    print(final)
    prediction=test.predict(final)
    print(prediction)
    if prediction == 0:
        return render_template('t.html',pred="0")
    else:
        return render_template('t.html',pred="1")

@app.route('/Map')
def map1():
    return render_template("map.html")    

@app.route('/Graphs')
def graph():
    return render_template("graph.html")

@app.route('/Map1')
def map2():
    return render_template("ur.html")

@app.route('/Map2')
def map3():
    return render_template("bs.html")

@app.route('/Map3')
def map4():
    return render_template("hm.html")

@app.route('/Pie')
def pie():
    return render_template("pie.html")


if __name__=="__main__":
    app.run(debug=True) 
