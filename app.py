import joblib

comment_pipeline = joblib.load("comment_pipeline.pkl")
svm = joblib.load("svm-model.pkl")
label_names  = joblib.load("numerical_columns.pkl")

def predict_label(text: str):
    x_new = comment_pipeline.transform([text])
    pred_binary = svm.predict(x_new)[0]
    predicted_labels = [label_names[i] for i, val in enumerate(pred_binary) if val == 1]

    return predicted_labels

def run() -> None:
    while True:
        print("Enter q to quit...")
        text = input("Enter a sentence: ")
        print(predict_label(text))
        if text == "q" or text == "Q":
            break


if __name__ == '__main__':
    run()