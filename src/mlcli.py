from argparse import ArgumentParser
import mlflow
mlflow.set_tracking_uri("http://localhost:5000")

def main():
    parser = ArgumentParser(
            description="CLI para modelo de detección de trabajos fraudulentos"
            )
    parser.add_argument("--text", type=str, required=True, help="Texto con la descripción del trabajo")
    args = parser.parse_args()
    model = mlflow.pyfunc.load_model("models:/jobclf/1")
    prediction = model.predict([args.text])[0]
    prediction = "fraudulento" if prediction else "no fraudulento"
    print(f"El trabajo es: {prediction}")

if __name__ == "__main__":
    main()
