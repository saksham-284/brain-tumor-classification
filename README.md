# brain-tumor-classification (Fast API + Docker)
CNN that classifies brain MRI scans into 4 class ,glioma , meningioma,
no tumor,pituitary 
served through "/predict" endpoint and packaged with Docker.

-->**NOT FOR MEDICAL DIAGNOSIS !!! THIS IS A LEARNING PROJECT

v1 trained a custom CNN from scratch on the original dataset (2870 train/394 test images) applied  data augumentation
v2 (deployed) fine tuned v1 model on a larger MRI dataset 
preprocessing resize to 256x256 per image - standardization 


NOTEBOOKS v1-base-model.ipnyb , v2-fine_tuned.ipnyb
Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| glioma | 0.92 | **0.22** | 0.35 | 100 |
| meningioma | 0.72 | 0.97 | 0.83 | 115 |
| no_tumor | 0.71 | 0.97 | 0.82 | 105 |
| pituitary | 0.99 | 0.96 | 0.97 | 74 |


Confusion matrix (rows = true class):
```
[[ 22  39  38   1]
 [  0 112   3   0]
 [  2   1 102   0]
 [  0   3   0  71]]

Accuracy 0.78 (v1 base model 0.72)


recall of glioma 0.22 --problem 
only 22 images were classified as glioma 39 as meningioma and 38 as no tumor and 1 as pituitary .
Fine tuning improved other classess recall but not glioma

suspected problem : the model may have find a brightness shortcut where brighter images are less likely to glioma ,,
training images were more brighter than testing


## Run it
```
docker build -t tumor-api .
docker run -p 8000:8000 tumor-api
```
Open `http://localhost:8000/docs`, then upload an image to `POST /predict`.

Response: `{"class": "meningioma", "confidence": 0.86}`

## Limitations
- Glioma recall is 0.22, so gliomas are often missed (many are called "no tumor").
- Softmax confidence is unreliable. Wrong predictions can show 90%+ confidence.
- No out-of-distribution detection. A non-MRI image still gets a confident prediction. A simple grayscale check rejects obvious colour photos.
- Evaluated on one dataset only. Results on other scanners or hospitals are unknown.
- Not for diagnosis.

