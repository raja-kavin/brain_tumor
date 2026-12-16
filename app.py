from flask import Flask,render_template,request
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import os

app = Flask(__name__)
model = load_model('brain_tumor_cnn.keras')

class_names = ['glioma','meningioma','no_tumor','pituitary']

upload_folder = 'static/uploads'
os.makedirs(upload_folder,exist_ok=True)

app.config['upload_folder']=upload_folder

@app.route('/',methods=['GET','POST'])
def home():
    prediction=None
    image_path=None
    if request.method == 'POST':
        file = request.files['image']

        if file:
            filename = 'brain.jpg'
            filepath = os.path.join(app.config['upload_folder'],filename)
            file.save(filepath)
            img = Image.open(filepath)
            img = img.convert("RGB")
            img = img.resize((128, 128))
            img = np.array(img,dtype=np.float32)
            img = img.reshape(1, 128, 128, 3)
            
            
            result = model.predict(img, verbose=0) # 0:0.30 1:0.40 2:0.90 3:0.20

            print("Class names:", class_names)
            print("Prediction probabilities:", result[0])

            predicted_index = np.argmax(result[0])  # 2
            prediction = class_names[predicted_index]

            print("Predicted index:", predicted_index)
            print("Predicted type:", prediction)

            image_path = filepath   
    return render_template("index.html",prediction=prediction,image_path=image_path)
if __name__ == "__main__":
    app.run(debug=True)
