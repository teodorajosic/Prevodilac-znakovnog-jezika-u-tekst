# Prevodilac znakovnog jezika u tekst

Prepoznavanje slova srpske dvoručne azbuke (daktilologije) sa kamere i slaganje slova u reči.
Za izdvajanje ključnih tačaka tela i šaka koristi se MediaPipe Holistic. Slova prepoznaje LSTM
neuronska mreža koja gleda niz frejmova, pa prepoznaje i slova koja se izvode pokretom.

Opis ideje i pristupa: [`docs/Prevodilac znakovnog jezika u tekst.docx`](docs/)

## Kako radi

```
kamera ─► MediaPipe Holistic ─► 258 brojeva po frejmu ─► poslednjih 40 frejmova
       ─► normalizacija (u odnosu na ramena) ─► LSTM model ─► slovo ─► tekst
```

* **Jedan frejm = 258 brojeva**: poza tela (33 tačke × x, y, z, visibility = 132),
  leva šaka (21 × x, y, z = 63) i desna šaka (63), tim redosledom.
* **Jedan uzorak = 40 frejmova** (oko 1,3 s videa).
* Slika iz kamere se **ne** okreće u ogledalo pre MediaPipe-a, jer ni snimci u bazi nisu
  bili okrenuti. Okreće se samo slika koju vidiš na ekranu.

## Baza podataka

Baza ima 30 slova (A … ZH) i 7752 snimka, svaki sačuvan kao `.npy` sa 40 × 258 brojeva.
Nalazi se van git-a (oko 640 MB). Treba je raspakovati ovako:

```
data/serbian-sign-language/A/*.npy
data/serbian-sign-language/B/*.npy
...
data/serbian-sign-language/ZH/*.npy
```

Nazivi foldera za slova sa kvačicama: `CC`=Č, `CH`=Ć, `DJ`=Đ, `DZ`=DŽ, `SH`=Š, `ZH`=Ž.

## Instalacija

Potreban je Python 3.11.

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Pokretanje

```bash
python src/dataset.py           # provera baze: broj snimaka po slovu
python src/visualize.py --letter SH   # animacija jednog snimka iz baze
python src/train.py             # treniranje -> models/model.keras + models/labels.json
python src/train.py --kfold 5   # unakrsna validacija (samo merenje tačnosti)
python src/evaluate.py --plot   # tačnost po slovima i matrica konfuzije
python src/live.py              # prepoznavanje uživo sa kamere
```

Tasteri u `live.py` (klikni prvo na prozor kamere): `q` ili `Esc` izlaz (radi i X), `c` briše tekst, `Backspace` briše poslednje slovo, `Space` dodaje razmak.
Kad skloniš ruke iz kadra na oko 1 s, automatski se dodaje razmak.

## Struktura

| Fajl | Šta radi |
|---|---|
| `src/config.py` | putanje, dimenzije podataka, nazivi slova |
| `src/keypoints.py` | MediaPipe rezultat → 258 brojeva; normalizacija (isto za treniranje i kameru) |
| `src/dataset.py` | učitavanje baze |
| `src/model.py` | arhitektura mreže (2 × LSTM) |
| `src/train.py` | treniranje i čuvanje modela |
| `src/evaluate.py` | tačnost po slovima, najčešće zamene |
| `src/live.py` | prepoznavanje uživo i slaganje slova u tekst |
| `src/visualize.py` | prikaz snimka iz baze |
| `models/` | istrenirani model i spisak slova |

## Sledeći koraci

* Isprobati model uživo na više osoba i po potrebi snimiti dodatne primere istim formatom.
* Ispravljanje prepoznatih reči pomoću rečnika srpskog jezika (najbliža reč po Levenštajnovom rastojanju).
* Prepoznavanje celih reči (posebni znakovi za reči) traži novu bazu snimaka celih reči.
  Postojeći kod radi i za to (isti format, samo više foldera/klasa).
