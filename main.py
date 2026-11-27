from PIL import Image
from fastapi import HTTPException,FastAPI,UploadFile,File
import io
import numpy as np
import keras 
import tensorflow as tf
model=keras.saving.load_model("fine_tuned_brain_tumor.keras")
app=FastAPI()
@app.post("/predict")
def image(file:UploadFile=File()):
    raw=file.file.read()
    if len(raw)>5*1024*1024:
        raise HTTPException(status_code=413,detail="umatched size")
    img=Image.open(io.BytesIO(raw))
    img=img.convert("RGB")
    img=img.resize((256,256))
    class_names=["glioma","meningioma","notumor","pituitary"]
    arr=np.array(img,dtype="float32")
    a=np.array(img,dtype="float32")
    if np.abs(a[...,0]-a[...,1]).mean()>10 or np.abs(a[...,1]-a[...,2]).mean()>10:
        raise HTTPException(status_code=422,detail="not a valid mri scan")
    arr=tf.image.per_image_standardization(arr).numpy()
    arr=np.expand_dims(arr,0)
    preds=model.predict(arr)
    i=int(np.argmax(preds))
    return {"class":class_names[i],"confidence":float(preds[0][i])}