# Predikcija kategorije proizvoda

ML projekat IMLP6 TASK 03. Na osnovu naslova predviđa jednu od deset kategorija. Ulaz pri predikciji je samo naslov, pa metapodaci prodavca nisu korišćeni.

## Pokretanje
Python 3.13 (verzija korišćena za trening; preporučena zbog kompatibilnosti pickle fajla).
```bash
python -m pip install -r requirements.txt
python train_model.py
python predict_category.py
jupyter notebook analiza.ipynb
```
Unesite naziv proizvoda i pritisnite Enter; `exit` završava rad. Treniranje nije potrebno ako je priloženi model kompatibilan sa instaliranim verzijama. Učitavati samo pouzdane pickle fajlove.

## Metodologija
Originalni CSV je sačuvan neizmenjen. Standardizovani su nazivi kolona i tri varijante kategorija (fridge, CPU, Mobile Phone). Uklonjeni su redovi bez naslova ili cilja, kontradiktorni naslovi i ponovljeni normalizovani naslovi kako identičan naslov ne bi završio u oba skupa. Ovo je odluka autora, ne eksplicitan zahtev zadatka. Nedostajuće vrednosti drugih kolona nisu imputirane jer se ne koriste. Podela je stratifikovana 60/20/20 uz random_state=42. TF-IDF se uči samo na trening podacima. Izbor na validaciji prema macro F1; pobednik je ponovo treniran na trening+validacija skupu i evaluiran na testu. Sačuvan je upravo evaluirani pipeline.

## Rezultati

| Model | Accuracy (validacija) | Macro F1 (validacija) |
|---|---:|---:|
| NB words | 95.04% | 95.06% |
| SVM words | 95.94% | 96.05% |
| SVM characters | 98.73% | 98.72% |
| SVM combined | 98.48% | 98.47% |
| SVM numeric | 36.95% | 26.09% |
| SVM characters + numeric | 98.67% | 98.66% |

Osam numeričkih karakteristika: broj reči, karaktera, prisustvo cifara i specijalnih znakova, dužina najduže reči, prisustvo skraćenica velikim slovima, broj cifara i velikih slova. Skaliranje se uči na treningu. Težina 0.2 za numeričke karakteristike u kombinaciji sa TF-IDF je eksperimentalna odluka. Samostalne numeričke karakteristike daju slab rezultat; kombinacija ne poboljšava macro F1. Zato ostaje SVM sa karakterima.

Test accuracy 98.99%, macro F1 99.00%. Svih šest zadatih primera je ispravno klasifikovano; dva postoje u skupu. Slične varijante istog proizvoda mogu biti u različitim skupovima, pa rezultat nije procena generalizacije na nove familije proizvoda. Model uvek bira jednu od deset poznatih kategorija, čak i za nepoznat tip proizvoda.

## Fajlovi
- products.csv — originalni skup
- analiza.ipynb — analiza i eksperimenti
- train_model.py — priprema, trening, validacija i evaluacija
- title_features.py — osam dodatnih numeričkih karakteristika
- model_comparison.png — grafik poređenja šest konfiguracija
- predict_category.py — interaktivna predikcija
- product_model.pkl — trenirani pipeline
- metrics.json, classification_report.csv, confusion_matrix.png — rezultati
- requirements.txt — zavisnosti

## GitHub
Kreirati javni repozitorijum, proveriti dozvolu za javno deljenje skupa podataka i dodati fajlove. Primer nakon kreiranja praznog repozitorijuma:
```bash
git init
git add .
git commit -m "Add product classification project"
git branch -M main
git remote add origin https://github.com/USERNAME/REPOSITORY.git
git push -u origin main
```
Preporuka: umesto jednog commita dodavati logičke celine (README, podaci, kod i sveska, model i izveštaji). To su checkpointi objavljivanja, ne rekonstrukcija ranije istorije eksperimenata.
