from pathlib import Path
import pickle

def main():
    path = Path(__file__).resolve().parent / 'product_model.pkl'
    if not path.exists():
        raise SystemExit('Prvo pokrenite python train_model.py')
    with path.open('rb') as f:
        model = pickle.load(f)
    while True:
        try: title = input('Naziv proizvoda (exit za izlaz): ').strip()
        except (EOFError, KeyboardInterrupt): break
        if title.lower() == 'exit': break
        if title: print('Kategorija:', model.predict([title])[0])
        else: print('Unesite naziv proizvoda.')
if __name__ == '__main__': main()
