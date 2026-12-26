# Hold

Hold fotó/videó feldolgozás (Dobson távcső + mobiltelefon)

## holdstack – Hold-stackelő telefonos okulárfelvételekhez

Mobiltelefonnal, afokálisan (okulárra tartva), **nem követő** Dobsonnal készült Hold-videóból
vagy fotósorozatból egyetlen élesebb, zajmentesebb képet készít az AutoStakkert!3 / PlanetarySystemStacker
mintájára (lucky imaging, alignment pointok).

Kifejezetten a telefonos felvétel hibáira készült:

- Drift: a Hold vándorol a képen, részben ki is lóghat belőle.
- Ferde, nem tengelyes telefon: látómező-függő torzítás és vinyettálás. Ezek önkalibrációval, magából a felvételből becsülhetők.
- Látszó okulár-blende: kimaszkolja.
- Rezgés és seeing miatti helyi hullámzás.
- Nagy ugrások a fotók között.

## Telepítés

```powershell
pip install -r requirements.txt
```

## Nap-mód (fehér fényű napszűrővel készült felvételek)

```powershell
python -m holdstack <videó vagy képmappa> -o eredmeny\nap --target sun
```

A felületen: **Célpont: Nap**.

> ⚠️ Napot fényképezni csak a teleszkóp **elé** szerelt, minősített (ISO 12312-2) napszűrővel szabad. Okulárszűrő, „sun filter” a fókuszban életveszélyes.

A Nap képe a Holdtól lényegesen eltér, ezért a Nap-mód ezeket másképp csinálja:

| Probléma | Megoldás |
|---|---|
| A korong szinte egyenletes, kevés a felszíni részlet | Az élességi rangsor a **perem élességéből** és a felszíni részletből (mértani közép) készül. A felszíni Laplace-mérték egyedül főleg zajt mérne. |
| Kevés jellemzőpont az illesztéshez | Kevés jellemzőpontnál a **korong középpontja és sugara** adja a kezdő becslést. Az ECC **affin** modellel fut, a maszk a **perem sávját** is tartalmazza. |
| **Pici fekete foltok: napfolt vagy porszem?** | **Pormaszk.** A Nap vándorol a szenzoron, a porszem a szenzorhoz rögzített. A program a képkocka és a referencia arányát a *szenzor* koordinátáiban mediánolja: a porszem kiemelkedik, a napfolt (mert mozog) kiesik. Csak a biztos, legalább 3%-os és 6 px-es foltokat korrigálja, máshol a kép érintetlen. |
| Szélsötétedés (limb darkening) | `_nap_kiemelt.png`: a sugárirányú profil kiegyenlítése és enyhe helyi kontrasztkiemelés. A perem menti fáklyamezők is láthatók lesznek. A mérésre a `_stack.tif` való. |
| Ásványi hold | Napnál nem értelmezett, kimarad. |

Pormaszk Holdnál is kérhető: `--dust`. Kikapcsolás: `--no-dust`.

### Tapasztalatok valódi napvideón (2026-11-21, 2 db 4K telefonvideó, 603 és 766 kocka)

A valódi felvételek olyan hibákat hoztak ki, amelyek a szintetikus tesztben nem jöttek elő:

| Probléma a valódi felvételen | Következmény | Javítás |
|---|---|---|
| Túlexponált korong (~13%-a beégett) és erős **fényudvar** körülötte | A Hold-küszöbbel a maszk az udvart és egy tükröződést is a koronghoz vette. Az AP-k az udvarba kerültek, a pormaszk 80 hamis „porszemet” talált a perem mentén. | Nap-küszöb a tartomány 40%-án (a peremugrás közepén) és **robusztus körillesztés** a maszkra: a perem pontos, az udvar és a tükröződés kimarad. A pormaszk után 2 valódi hiba maradt (≤4%). |
| A korong **kör**, a felszín beégett: az elforgatást semmi sem rögzíti | Az affin ECC 0…16° hamis forgatást adott kockánként, **a foltok megkettőződtek**. | Nap-módban a globális illesztés **forgatás nélküli**: méretarány és középpont a körből, finomítás csak eltolással. 20–30 s alatt a valódi mezőrotáció < 0,2°, ezt a helyi AP-k veszik át. |
| A perem mentén az AP csak merőlegesen mér (apertúra-probléma), a beégett felszínen nincs fogás | Az AP-k csak 3–6%-a volt megbízható, a súlyozás bizonytalanná vált. | AP-k csak a korong belsejében. A mérés után a kockák negyedében sem megbízható AP-k **kimaradnak**, helyettük a globális élességi rangsor dönt. A foltoknál maradt AP-k 66–93%-ban megbízhatók. |
| A próbakalibráció pontszáma a beégett, zajmentes csempén „elszállt” (+361%) | Félrevezető választás | A pontozásból a beégett pixelek kimaradnak, a zajnak alsó korlátja van. |

Eredmény: mindkét videón a nagy folt (umbra + penumbra) és a pici foltok **egyszer, élesen** jelennek meg.

A forgatás nélküli illesztés ára a szintetikus teszten kicsi: ott a Nap 0,4°-ot fordul, a részlethűség 0,878 → 0,870, a hamis foltok száma továbbra is 0. Valódi, rövid videón a stabilitás a fontosabb.

#### 3. videó (146 s, 1440×1440, nem beégett) – foltalapú illesztés és peremillesztés

A hosszú, jó minőségű videó újabb hibát hozott ki. **A foltok a korong középpontjához képest elmozdulnak** (~20 px a két vége között), a sugár ~2%-ot változik. Ez valószínűleg a látómező torzítása: a vándorló korong pereme és belseje nem egyformán torzul.

| Változat | Foltok eltérése a referenciához (9 mintakocka) | Eredmény |
|---|---|---|
| Peremre igazítás (forgatás nélkül) | 5–23 px | elkent foltok |
| **Napfoltokra igazítás** | **0–4 px** (többnyire < 1 px) | éles foltok, de **kettős perem** |
| **+ peremillesztés** | 0–4 px | éles foltok **és** éles perem (perem-élesség 0,50 → 0,74) |

- **Napfoltokra igazítás** (`find_spots`, `_align_sun_spots`):
  - A program kockánként sötét foltokat keres (lokális háttérhez képest ≥ 12%, sötétséggel súlyozott, szubpixel pontos középpont), és a referenciakocka foltjaival párosítja.
  - Ehhez a korongból kapott kezdő becslés kell; a tűrés a sugár 15%-a, és a területarányt is ellenőrzi.
  - ≥ 2 folt: hasonlósági transzformáció RANSAC-cal (≤ 3° forgatás, méretarány ±3% a korongéhoz).
  - 1 folt: csak eltolás. 0 folt: a peremre igazít, mint korábban.
  - Az 1. (beégett) videón is javít: 4–10 px helyett ~1 px.
  - **A teljes képen mérve:**
    - 3. videó: éles foltok és perem.
    - 2. videó: a foltok széle +4%, egy pici folt mélysége 0,25 → 0,44.
    - 1. (20 s-os) videó: a régi és az új módszer a mérési szóráson (±5–10%) belül azonos. Rövid videónál a torzítási elcsúszás kicsi, a foltoknál ülő AP-k a maradékot is kijavítják.
    - Szintetikus nap: részlethűség 0,870 → 0,898, hamis folt 0.
    - Hold: bitre azonos.
- **Próbakalibráció Napnál:** a csempe a referencia napfoltjai köré kerül (640 px). A legnagyobb gradiens a Napon gyakran a perem vagy a szélsötétedés átmenete lenne.
- **Peremillesztés:** kockánként ismert a perem (körillesztés). Egy sima, sugárirányú korrekció a kocka peremét a referencia peremére húzza; súlya ρ⁶ (a peremen 1, a fél sugárnál ~1,5%), így a foltokat nem mozdítja.

### Napfoltok umbra–penumbra szerkezete és fáklyamezők (`_nap_reszlet.png`)

Napnál a program egy harmadik kimenetet is készít (`holdstack/sunpost.py`). A színarányt nem változtatja, csak a fényességet.

1. **PSF a peremből.** A napkorong pereme valójában éles lépcső. A stacken látszó elmosódottsága a teljes (légköri + optikai + stack) elmosódás. A peremprofilokra illesztett elmosott lépcső (erf) adja a Gauss-PSF szigmáját (lásd v0.6). A 3. videón ez 2,85 px.
2. **Richardson–Lucy dekonvolúció csak a foltoknál.** 30 iteráció, csillapítással (arány 1/1,6…1,6), a PSF 70%-ával (kevesebb túllövés; a szintetikus igazsághoz igazítva). Csak a foltok és közvetlen környezetük kapja meg, puha átmenettel; a perem előtt kikapcsol. A foltokat ugyanaz a szabály jelöli ki, mint az illesztésnél: kompakt, a helyi háttérnél legalább 10%-kal sötétebb területek.
3. **Fáklyamezők.** A szélsötétedés kiegyenlítése után a 2–25 px léptékű **pozitív** eltérés erősödik (`--facula`, alap 2,5). A súly a perem felé nő, mert ott látszanak a fáklyamezők. A legszélső 1,5%-os sávban és a foltokon nincs kiemelés, a szűrés a korongon belül normált, így a peremen nem keletkezik hamis világos gyűrű.

Mérés a szintetikus napon (ismert igazsággal):

| Változat | Részlethűség | Foltmélység-arány (medián / min) | Penumbra-szint hibája | Túllövés a folt körül (igazság +3,0%) |
|---|---|---|---|---|
| Utófeldolgozás nélkül | 0,898 | 0,966 / 0,767 | 0,011 | – |
| Dekonvolúció az egész korongon | 0,789 | – | – | – |
| **Dekonvolúció csak a foltoknál** (PSF × 0,7) | 0,878 | **1,013 / 0,942** | **0,004** | +4,2% |
| ugyanez PSF × 0,9-cel | 0,878 | 1,062 / 1,008 | 0,002 | +5,6% (túl mély foltok) |

- A teljes korong dekonvolúciója a sima felszínen főleg zajt erősít (részlethűség 0,90 → 0,79), ezért csak a foltoknál fut.
- A foltoknál a legkisebb foltok is visszakapják a mélységük nagy részét (min. 0,77 → 0,93), az umbra–penumbra határ élesebb, a penumbra szintje közelebb van a valódihoz.
- Külön foltkontraszt-erősítés (`spot_gain`) 1,5-tel 26%-kal túlsötétítette a foltokat, ezért alapból ki van kapcsolva.
- Valódi 3. videón a fáklyamező-erősítés 2,5-tel jól előhozza a perem menti fáklyamezőket; 5,0-nál már túl erős, mesterkélt.

Kikapcsolás: `--no-sun-detail`. A felületen: **Nap: fáklyamező-kiemelés** mező, és **Nap részlet** fül.

**Felvételi tanács:** a korong ne égjen be. Kicsit kisebb expozícióval vagy ISO-val a foltok környéke és a fáklyamezők is előjönnek, a beégett részből a program semmit nem tud visszaadni.

### Mérés szintetikus napfelvételen (ismert „igazsággal”)

`tools/make_sun_test.py` készít tesztfelvételt. Tartalma:
- szélsötétedés, granuláció
- 9 napfolt (umbra 2,5–14 px), fáklyamezők
- **6 szenzorhoz kötött porszem**
- drift, mezőrotáció, szenzorhoz kötött torzítás és vinyettálás
- seeing, változó elmosódás, zaj, narancs szűrőszín, JPEG

`tools/eval_sun.py` ezt méri: részlethűség, foltmélység, hamis foltok.

Nehéz eset (gyenge granuláció 0,6%, kis drift ~85 px, 40 kocka):

| | Hold-mód | **Nap-mód** |
|---|---|---|
| Hamis foltok (porszem nyoma) | 10 db (6–24% mély) | **0** |
| Részlethűség (DoG-korreláció az igazsággal) | 0,59 | **0,88** |
| Napfoltok mélysége, medián | 96,8% | 96,1% |
| Megtalált porszemek | – | **6/6** (hely ±1 px, mélység 25–39%; valódi: 27–43%) |

A legkisebb (2,5 px-es umbrájú) foltok mélységének ~20%-a mindkét módban elvész. Ez a felvételek elmosódásából ered, nem a stackből.

Könnyebb esetben (erős granuláció, ~340 px drift) a Hold-mód is jó (részlethűség 0,95, hamis folt 0), mert a nagy drift magától kiátlagolja a port.

## Grafikus felület

Dupla kattintás a `holdstack_gui.pyw` fájlon, vagy:

```powershell
python -m holdstack.gui
```

A felület részei:
- Bemenet: videófájl vagy képmappa, és a kimeneti mappa tallózással.
- Az összes fontos beállítás. A felület a legutóbbi értékeket megjegyzi (`~/.holdstack_gui.json`).
- **Indítás / Leállítás**, élő napló, szakaszonkénti haladásjelző és eltelt idő.
- **Eredmény betöltése**: egy korábbi futás eredményét jeleníti meg a kimeneti mappából, újrafuttatás nélkül.
- **Hangolás ehhez a felvételhez**: gyors előzetes elemzés, utána a javasolt értékek a mezőkbe kerülnek, az indoklással együtt. Részletek lent.
- **Alapértékek**: visszaállítja a gyári beállításokat.
- A felület a legutóbb használt értékekkel indul (`~/.holdstack_gui.json`).
- Az ablakméret a képernyőhöz igazodik.
- A végén összefoglaló és fülek az eredményképekkel: élesített stack, alignment pontok, torzítási mező, vinyettálás.

A feldolgozás külön folyamatban fut, ugyanazzal a parancssori programmal.

## Használat parancssorból

```powershell
python -m holdstack Video\h001.mp4 -o eredmeny\h001
```

```powershell
python -m holdstack Teszt_kepek -o eredmeny\Teszt_kepek
```

A bemenet lehet videófájl (mp4/mov/avi…) vagy képeket tartalmazó mappa (jpg/png/tif).
A képeket az EXIF-időbélyeg szerint rendezi, és alkalmazza az EXIF-forgatást.

### Hangolás az adott felvételhez (`--auto`)

```powershell
python -m holdstack Video\h001.mp4 -o eredmeny\h001 --auto
```

```powershell
python -m holdstack.autotune Video\h001.mp4 --json javaslat.json
```

Az első parancs hangolás után a javasolt értékekkel fut. A második csak a javaslatot írja ki, és elmenti JSON-ba.

A hangolás gyors előzetes elemzés: videónál ~80 mintakocka, fotóknál mind. Videónál kb. 1 perc. A mért jellemzőkből ezeket a paramétereket állítja be:

| Mért jellemző | Paraméter |
|---|---|
| Hold-átmérő (px) | AP-box ≈ átmérő/52 (16–64 px) |
| helyi eltolások a globális illesztés után (11 kockán, ±40 px kereséssel) | keresési sugár ≈ 1,5 × a legnagyobb eltolás + 4 px |
| élesség-eloszlás, képkockaszám | legjobb %, legalább ennyi kocka, jelöltek % |
| a Hold vándorlása a képen | flat- és torzítás-kalibráció be/ki (1,5%-nál kisebb szórásnál ki) |
| színcsatorna-eltolás (CA) | színszegély-csillapítás 0,3 / 0,5 / 0,7 |
| beégett pixelek a bemeneten | csúcsfény-levágás 0,85 / 0,80 |
| zajszint × a stackelt kockák száma | élesítés: visszafogott / közepes / erős |

A kifejezetten megadott opció a hangolt értéket is felülírja, például `--auto --percent 25`.

**Mért hatás (17 fotó, alap vs. `--auto`):**

| | Alap (box 32, keresés 16, 20%) | Hangolt (box 56, keresés 22, 30%) |
|---|---|---|
| Megbízható AP-mérés | 96,5% | 97,1% |
| Helyi eltolás p95 | 5,12 px | 4,80 px |
| Zaj | 0,0031 | 0,0029 (−6%) |
| Élességmérték | 3,03e-5 | 2,85e-5 (−6%) |

A hangolás itt stabilabb mérést és kevesebb zajt adott, de kissé kisebb élességet. Szemre a két kép szinte azonos. A nagyobb AP-box durvábban követi a helyi torzulást. Ez egy szabályalapú első becslés.

**Döntés (2026-11-19): a fejlesztés a próbafuttatásos kalibrációval folytatódik.** Lásd lent.

### Próbafuttatásos kalibráció (`--trial`, `--trial-only`)

```powershell
python -m holdstack Video\h001.mp4 -o eredmeny\h001 --trial
```

```powershell
python -m holdstack Teszt_kepek -o eredmeny\kal --trial-only
```

Az első parancs kalibrál, majd a legjobb beállítással elvégzi a teljes feldolgozást. A második csak kalibrál, és az eredményt a `<név>_kalibracio.json` fájlba menti.

A felületen:
- **„Kalibráció próbafuttatással”** gomb: csak kalibrál, a legjobb értéket beírja a mezőkbe, és táblázatban mutatja a próbákat.
- **„Próbafuttatásos kalibráció a futás elején”** jelölőnégyzet: a teljes futás előtt kalibrál.

Működése:
1. A közös, drága lépések egyszer futnak: elemzés, globális illesztés, flat, CA, torzítás.
2. A program kiválaszt egy erősen strukturált, 1024×1024 px-es csempét a Holdból. Ezt legfeljebb 80 képkockán (időben egyenletesen) globálisan illesztve kivágja, és a memóriában tartja.
3. Minden jelölt beállítás valódi mini-stacket kap: AP-mérés, AP-nkénti kiválasztás, warp-mező. A jelöltek:
   - AP-box: 48 / 64 / 96 px, nagy Holdnál 128 px is.
   - Kiválasztási arány videónál 10 / 20 / 35%, fotóknál 30 / 50 / 80%. A kiinduló érték mindig szerepel.
4. Pontszám = középfrekvenciás részlet ÷ √zaj:
   - részlet = var(G(σ1) − G(σ3)) / átlag²
   - zaj = robusztus szórás a legmagasabb frekvencián
5. **Kiterjesztés:** ha a győztes a jelöltlista szélén van (legkisebb vagy legnagyobb box, illetve arány), a program abba az irányba tovább próbál, legfeljebb két körben.
6. A legjobb pontszámú beállítással folytatódik a futás. A jelentés tartalmazza a teljes próbatáblát és a kiinduló beállításhoz mért javulást.

**Eredmény a 17 fotón** (16 + 1 próba, kb. 30 s):

| AP-box | 20% | 30% | 50% | 80% |
|---|---|---|---|---|
| 32 px (kiterjesztés) | 0,0137 | | | |
| **48 px** | **0,0138** | 0,0137 | 0,0131 | 0,0119 |
| 64 px (alap) | 0,0137 | 0,0136 | 0,0131 | 0,0118 |
| 96 px | 0,0135 | 0,0134 | 0,0129 | 0,0117 |
| 128 px | 0,0134 | 0,0133 | 0,0129 | 0,0117 |

- A box mérete keveset számít. A kiválasztási arány sokat: 80%-nál ~15%-kal gyengébb, mert a gyengébb képek elkenik a részletet.
- A teljes képen mérve a kalibrált stack részlete +0,9% az alapértékeshez képest, a zaj azonos. A fotóknál az alapértékek már majdnem optimálisak voltak.
- A szabályalapú `--auto` (112 px-es box, 30%) a leggyengébb volt (részlet −2,5%). A próbafuttatás tehát a megbízhatóbb módszer.

**Eredmény a videón** (620 kocka, 80 kalibrációs kocka, 9 + 2 próba, ~1,5 perc):

| AP-box | 10% | 20% | 35% |
|---|---|---|---|
| **24 px** (2. kiterjesztés) | | **0,0200** | |
| 32 px (1. kiterjesztés) | | 0,0199 | |
| 48 px | 0,0193 | 0,0196 | 0,0194 |
| 64 px (alap) | 0,0191 | 0,0193 | 0,0193 |
| 96 px | 0,0185 | 0,0189 | 0,0189 |

A teljes képen mérve, alap (64 px, 20%) és kalibrált (24 px, 20%) összevetésben:

| | Alap | Kalibrált |
|---|---|---|
| Részlet | 3,514e-4 | 3,576e-4 (+1,8%) |
| Zaj | 0,0013 | 0,0012 (−8%) |
| Élességmérték | 1,287e-4 | 1,332e-4 (+3,5%) |
| Beégés | 0% | 0% |
| AP-k száma | 877 | 4195 |
| Futásidő | 796 s | 1672 s |

- A videón a seeing apró léptékben torzít, ezt a kis AP-box jobban követi. A kiterjesztés itt kellett: a 24 px-es box a kiinduló listában nem is szerepelt.
- **Ára:** ötször annyi AP. Ezért készült a v0.5 (lent).

## v0.11 – valódi Hold-arányok: sugárirányú lencsetorzítás (v0.12 óta alapból be)

A telefon és az okulár párnásan torzít: a korong széle a közepéhez képest megnyúlik. A korábbi polinomos
önkalibráció ezt csak részben, torz alakban javította: a kézzel bemért kráterek 20,6 px-re maradtak a
valódi Hold-gömbtől, míg a javítatlan kockán 18,0 px-re voltak.

- **Mérés:** a torzítás a szenzorhoz kötött, ezért a vándorló Holdat kockánként másképp torzítja. A kockák
  közti homográfia maradéka adja meg k1-et és a középpontot. Kráterkatalógus nem kell hozzá, teliholdnál
  is működik.
- **Önellenőrzés:** csak akkor lép életbe, ha a maradékot legalább 5%-kal csökkenti, és két független
  kockafél ugyanazt a k1-et adja. Különben marad a polinom.
- **Alkalmazás:** a stackelés egyetlen interpolációjában; a korong mérete megmarad.
- **Élesítés:** a PSF-et a peremen mérjük, a javítás viszont a peremet összehúzza, a közepet nagyítja.
  A PSF ezért a lencsemodell helyi nagyításával átszámítva jut a korong belsejére.

| h001 | polinom (`--no-geometria`) | sugárirányú (alap) |
|---|---|---|
| kockák közti maradék | 0,51 px | **0,43 px** |
| kráterek eltérése a gömbmodelltől (11 kézzel mért pont, RMS) | 20,6 px | **8,3 px** |
| a kész képen maradt k1 (a kráterekből mérve) | 0,069 | **0,003** |
| a stack finom részletei | 1,00 | 1,00 |
| az élesített kép finom részletei | 1,00 | 1,05 |

A beegett videón (telihold) a kockák közti maradék 0,75 → 0,54 px (a polinom itt nem lépett életbe), a stack
finom részletei 1,00, az élesített képéi 0,96 az eredetihez képest. Az alakot itt kráterekkel nem lehetett
ellenőrizni, mert teliholdnál nincs kráterárnyék; a torzítás középpontja bizonytalanabb, mint k1.

A 17 képes júniusi fotósorozaton k1 = +0,059 (a két félből 0,059 / 0,059). A képek közti maradék 0,54 px
(polinommal 0,59), a kész képen maradt k1 0,048 → 0,008, a finom részletek azonosak (stack 1,00, élesített 1,01).
A szintetikus teszt-Holdakon nincs torzítás: a modell ott nem lép életbe, a kimenet bitre azonos.
Napnál nem fut.

Mért k1: h001 +0,079 (a két félből 0,079 / 0,079), beegett +0,097 (0,098 / 0,098). A kész képek utólagos,
kráterekből számolt javítását is kipróbáltuk. Elvetettük, mert a vándorlásból mért adatok nem igazolták.

## v0.10.1 – pontosabb feliratok: libráció + lencsetorzítás modell

A v0.10 homográfiája a h001-en 7%-kal összenyomta a korongot, pedig a megvilágított perem 160°-on át
néhány px-en belül kör. 11 kézzel bemért kráteren a hibája 19,9 px RMS (max. 34) volt; a korábban
közölt ~14 px csak 5 ponton készült, és túl kedvező volt. A valódi ok a **sugárirányú (párnás)
lencsetorzítás**: a korong belseje a peremhez képest elcsúszik.

- **Modell:** libráció (az efemeriszhez kötve, a helyi parallaxis miatt ~1° szabadsággal), elforgatás,
  korong és radiális torzítás szabad középponttal.
- **Adat:** a megvilágított perem pontjai és ~50 kráter sablonillesztése együtt. Kráterenként a 6 legjobb
  csúcs szavaz, így egy hamis egyezés nem rántja el az eredményt.
- **Önellenőrzés:** csak akkor fogadja el, ha legalább 5–6 kráter legerősebb csúcsa a jósolt helyre
  (0,012 R-en belül) esik. Véletlenül 0,1–0,4 ilyen várható.
- **Gyenge tájolás:** 0,5 alatti korrelációnál kráter-igazolás nélkül nincs felirat.
- **Kétértelmű tájolás:** ha két elforgatás/tükrözés közel egyforma, a kráterek döntenek.

| felvétel | egyező kráter | k1 | megjegyzés |
|---|---|---|---|
| h001 (videó) | 10 | 0,077 | kézi pontokon 19,9 → **8,2 px** RMS, max. 34 → 18 px |
| 2025-12-30 (fotók) | 10 | 0,075 | |
| 2025-06-05 (fotók) | 15 | 0,049 | eddig felirat nélkül maradt (kétértelmű tájolás, 15 : 0) |
| beegett2 (videó) | 10 | 0,080 | eddig felirat nélkül maradt (10 : 0) |
| 2026-01-12 (sarló, időpont nélkül) | 5 (14-ből) | 0,050 | |
| beegett (telihold) | 2 | – | nem igazolható → homográfia |

A k1 minden igazolt felvételen pozitív (0,05–0,08), tehát a kész stack is őriz párnás torzítást. Ezt a
v0.11 sugárirányú modellje javítja.

## v0.10 – holdfelszíni alakzatok automatikus feliratozása (`_feliratozott`)

Holdnál egy további kép is készül, `*_feliratozott.png` néven. A kiegyenlített élesített képre (`_kiegyenlitett_elesitett`) kerülnek rá a
tengerek és a nagy kráterek nevei (84 alakzat, latin IAU-nevekkel). A felirat nélküli képek
külön maradnak.

Lépései:
1. **Efemerisz:** a felvétel idejéből számolódik, a Meeus-féle Astronomical Algorithms 47. és
   53. fejezete alapján. Videónál a `creation_time` mezőből, képsorozatnál az EXIF-ből, vagy kézzel
   a `--ido "2026-12-24 20:15"` kapcsolóval. Ebből jön a libráció (melyik perem látszik jobban) és
   a Nap iránya. A könyv 53.a példáját 0,005°-on belül adja vissza. A helyadatot nem használja.
2. **Tájolás:** a Hold elforgatását és egy esetleges tükrözést keresi meg, mert alt-az távcsőnél és
   telefonnál ez tetszőleges. A peremkörből és egy modellképből dolgozik: tengerek albedója ×
   megvilágítás. A korrelációs csúcs legyen erős és egyértelmű, különben nincs felirat.
3. **Finomítás fizikai modellel (v0.10.1):** lásd lent. Ha a kráterek nem igazolják (telihold,
   gyenge kép), a korábbi homográfiás ECC-illesztés a tartalék.
4. **Felirat:** csak a megvilágított, Föld felé néző alakzatok kapnak nevet. A híresebbek
   (Tycho, Copernicus, Plato…) elsőbbséget kapnak, a feliratok nem fedik egymást.

| eset | eredmény |
|---|---|
| sarló–gibbous korong, időponttal | fizikai modell; h001: 8,2 px RMS 11 kézzel mért ponton (R = 992 px) |
| telihold (nincs kráterárnyék) | homográfiás tartalék, pontatlanabb (h001-en ez 19,9 px RMS) |
| időpont nélkül (pl. metaadat nélküli kép) | működik, a Nap iránya a képből jön; ha a kráterek nem igazolják, pontatlanabb (~0,05 R) |
| közeli felvétel (a korongnak < 60%-a látszik) | **nincs felirat**: a tájolás így nem megbízható, téves név helyett inkább semmi |

Kikapcsolás: `--no-feliratozas`. A grafikus felületen jelölőnégyzet is van rá. Utólag bármely
holdképre: `python tools/feliratoz.py KEP [--forras VIDEO] [--ido "..."]`.

## v0.9 – két feldolgozási ág: eredeti és vizuálisan normalizált stack

A telefonos felvétel gyakran túl sötét, és kék vagy rózsaszín árnyalatú (a telefon fehéregyensúlya az
éjszakai égre áll be). Holdnál ezért a feldolgozás most két ágon fut, mindkettő teljes:

| ág | kiinduló kép | kimenetek |
|---|---|---|
| **A – eredeti** | a stack úgy, ahogy van (fényessége = a bemenetéé) | `_stack`, `_elesitett`, `_wavelet`, `_mineral` (változatlanok, bitre azonosak a korábbiakkal) |
| **B – normalizált** | fényességre és színhőmérsékletre normalizált stack | `_kiegyenlitett_stack`, `_kiegyenlitett_elesitett`, `_kiegyenlitett_wavelet`, `_kiegyenlitett_mineral` |

A normalizálás két részből áll, és közöttük fut az élesítés, mert a dekonvolúció lineáris adatot vár:
1. **Lineáris rész (élesítés előtt):**
   - fekete pont: az égi háttér csatornánkénti mediánja levonódik, így az ég fekete lesz;
   - színegyensúly: a korong közepesen fényes pixelei alapján enyhén meleg szürkére áll be
     (B:G:R = 0,93 : 1 : 1,05). A Hold valódi színe enyhén sárgás-barnás, a tökéletes szürke
     hidegzöldesnek hatna;
   - fényesség: a korong 99,8-as percentilise 0,92-re kerül (fej-tér, nincs beégés), legfeljebb 6×.
2. **Élesítés, wavelet, ásványi hold:** ugyanazok a beállítások és ugyanaz a peremből mért PSF,
   mint az A ágon. Az élesítés küszöbei a korong mediánjához viszonyítottak, ezért a normalizált
   képen ugyanúgy működnek.
3. **Nemlineáris rész (élesítés után):** ha a korong mediánja ezután is 0,30 alatt van, egy
   középtónus-görbe emel rajta, a csúcsfény érintetlen marad. Utána színtartó csúcsfény-kezelés.

| kép | korong-medián előtte → utána | beégett pixel |
|---|---|---|
| sötét, kékes referenciakép | 0,21 → 0,45, a kék árnyalat eltűnt | 0% |
| `beegett.mp4` stack | 0,39 → 0,46 | 0% |
| `h001` stack | 0,51 → 0,63 | 0% |

Kikapcsolás: `--no-kiegyenlites`. Ilyenkor csak az A ág készül. Nap-módban nincs B ág, ott a
`_nap_kiemelt` a megfelelő.

## v0.8.1 – gyorsítás, bitre azonos eredménnyel

**Hová megy az idő** (`beegett.mp4`, 282 kocka 4K, i5-3570, 4 mag): globális illesztés ~25%
(ebből szinte minden az ECC-finomítás, kockánként ~2,9 s egy szálon), két stack-menet és két
finomított-referencia-menet (a sigma-clip miatt minden kocka kétszer), két AP-mérés, torzítás-mérés.
A videó újradekódolása csak ~9%.

**Mit gyorsítottunk:** minden menet minden kockáján a teljes 4K képen futott a korrekció
(float-konverzió, flat, erősítés, fénysűrűség, telítettségi térkép), pedig a vetemítés ebből csak a
Hold körüli területet olvassa.
- A korrekció most csak azon a **forrás-téglalapon** fut, amelyből a vetemítés (és az AP-élességmérés)
  ténylegesen olvas: az interpolációs szomszédokkal és a tükrözött perem (BORDER_REFLECT) indexeivel
  együtt. A téglalapon kívül 0 marad, oda a vetemítés sosem olvas – így a homográfia és a térképek
  változatlanok, az eredmény **bitre azonos**.
- Az AP-mérő folyamatok kockánként csak a kivágást kapják meg, nem a teljes 25 MB-os 4K kockát.
- uint8 → float egy lépésben (minden lehetséges uint8/uint16 értékre bitre azonos).

**Eredmény**

| | régi | új |
|---|---|---|
| `beegett.mp4` futásidő (egyedül futva) | 831 s | **628 s (−24%)** |
| stack / élesített / wavelet / ásványi kép (SHA-256) | | **bitre azonos** |
| regressziós teszt, mind az 5 eset | | **bitre azonos** |

A globális illesztés ECC-je bitazonosan nem gyorsítható; az iterációszám csökkentése mérhetően
rontott (v0.5), ezért marad.

## v0.8 – helyfüggő élesítés (ferde telefon)

A telefon nincs az optikai tengelyben, ezért az elmosódás a látómezőben **helyről helyre változik**.
A dekonvolúció eddig egyetlen PSF-fel dolgozott: a jobb részeket túlélesítette (szemcsésedés),
a rosszabbakat alulélesítette.

**Mérés, hogy valódi-e (h001.mp4):** a perem szektoronként (30°) mért elmosódása 1,7–3,2 px.
A videó alatt a Hold kb. 250 px-t vándorolt lefelé a szenzoron: a felső perem szigmája közben
állandó maradt (1,6–1,8), a képszél felé kerülő alsó peremé 2,3–2,9-ről 3,2–4,3 px-re nőtt.
Az elmosódás tehát **a szenzorhoz kötött**, optikai, nem a holdfelszíné.

**Hogyan működik**
- A perem-PSF szektoronként mérve (erf-illesztés); a telített peremszektor kimarad, kiugró
  szektor ellen szomszédos szektorok mediánja.
- PSF-térkép: a perem mentén szög szerint interpolálva, a korong közepe felé a globális értékhez
  tartva. A megvilágított perem mindig csak a korong egyik felén van, ezért **nincs kivetítés**:
  ahol nincs mérés (terminátor, beégett perem), ott a globális szigma marad. A térkép a globális
  szigma ±30%-án belül marad (beégett terület melletti fényszivárgás ennél szélesebbnek
  mutathatja a peremet: `beegett.mp4`-en 6,3 px a globális 3,1 mellett).
- Helyfüggő Richardson–Lucy (Nagy–O'Leary-modell: szigma-szintek, pixelenkénti súlyokkal).
- Ha a térkép a korongon közel állandó (< 0,15 px eltérés), az eredmény **bitre azonos** az
  egy PSF-es élesítéssel. Kikapcsolás: `--no-psf-helyfuggo`. Ára: kb. +15 s.

**Eredmények**

| anyag | egy PSF | helyfüggő |
|---|---|---|
| modell (ismert helyfüggő elmosás 1,2→3,0 px), részlethűség | 0,947 | **0,975** |
| szintetikus Hold, szenzorhoz kötött többlet-elmosás (`--blur-grad 2`), részlethűség | 0,9174 | **0,9197** |
| ugyanott: legrosszabb kráter kontrasztja | 0,288 | **0,346** |
| szintetikus Hold, egyenletes PSF (3 eset) | – | bitre azonos |
| h001: a perem maradék elmosódásának szórása szektorok közt | 0,60 px | **0,48 px** |
| h001: az éles oldal túlélesítése (maradék szigma, kisebb = túlélesebb) | 0,96 px | 1,15 px |
| h001: beégett pixel (> 0,95) | 0,0040% | 0,0038% |

Eszközök: `tools/psf_terkep.py` (a perem-PSF szögfüggése egy stacken), `tools/bench_psf_map.py`
(egy vagy helyfüggő PSF ugyanabból a stackből), `tools/make_moon_test.py --blur-grad`
(szenzorhoz kötött helyfüggő elmosás), a regressziós tesztben új eset: `hold_gradiens`
(itt az élesített kép kerül kiértékelésre).

## v0.7 – robusztusabb stack, ugráskezelés, regressziós teszt

Ez a változat összegyűjti a v0.6.1 óta készült, eddig fel nem töltött munkát (Hoshi 1–4. lépése és
egy AP-mező-javítás), és mindet szintetikus, ismert igazságú anyagon mérve rögzíti.

**Új a stackben**
- **Sigma-clip** (alap: 2,5σ, `--sigma-clip`, `--no-sigma-clip`): pixelenként kiszűri a kiugró
  értékeket (repülő madár, kozmikus/hő-pixel, illesztési hiba).
- **Telítettségi maszk** (alap: be, `--no-sat-mask`, `--sat-level 0.98`): a beégett pixelek súlya
  2%-ra csökken (nem nullára, hogy erősen beégett anyagon se omoljon össze a súlyozás). Szintetikus
  beégett anyagon minden mutatóban jobb, normál anyagon semleges.
  **Valódi beégett videón** (`tools/bench_satmask.py`, maszkkal / nélküle):
  - `beegett.mp4` (a kockákon a korong medián 1%-a, legfeljebb 6%-a beégett): a korong egészén
    azonos; egy perem melletti fényes területen (kb. 16 600 px), ahol a kockák egy része égett be,
    a fényesség +1,5% (a beégett kockák alábecsült értéke nem húzza le), a részlet +1,8%, a
    struktúra nélküli foltok aránya 39% → 31%.
  - `beegett2.mp4` (első 20 s; legfeljebb 22% beégett): semleges (eltérés ≤ 0,02, a mutatók ±1%-on
    belül).
  - Tanulság: a maszk ott segít, ahol ugyanaz a terület csak a kockák **egy részén** égett be. Ami
    minden kockán beégett, azt semmilyen stackelés nem hozza vissza – ott csak kisebb expozíció
    (ISO / záridő) segít a felvételkor.
- **Ugráskezelés** (alap: ki, `--ugras-kezeles`): meglökött távcső, nagy ugrás – a képben maradó
  ugrásnál a kockák megmaradnak, a kilengő (képből kicsúszó) kockák kiesnek.
  `--dominans-terulet` (ránagyított felszínrészlethez: csak a leggyakrabban mutatott terület marad,
  `--klaszter-sugar px`), `--ref-point x,y` (csak a pont körüli területet mutató kockák).
- Kapcsolók méréshez: `--drizzle 1.5` (vegyes eredmény, nem alap), `--linearize-gamma`, `--ecc-warm`.
- **AP-mező többléptékű kitöltése** és **AP-hézagok pótlása** a gyengén strukturált peremen (Hold).

**Mérés: az AP-mező-javítás nélkül és vele** (`tools/regresszio.py`, seed 7, `--half-box 16`)

| eset | részlethűség nélküle → vele | kráterkontraszt-medián | legrosszabb kráter |
|---|---|---|---|
| normál Hold | 0,8927 → **0,9023** | 0,963 → 0,960 | 0,076 → 0,080 |
| beégett Hold (expozíció 1,8) | 0,5966 → **0,6017** | 0,599 → 0,581 | ≈ |
| ugró/kilengő Hold | 0,8990 → **0,9084** | 0,969 → 0,961 | 0,099 → **0,417** |
| Nap | 0,8977 → 0,8992 | 0,970 → 0,965 | ≈ |

A részlethűség minden Hold-esetben 0,005–0,010-zel jobb, a Nap semleges; ára Holdon kb. 20–30% több
futásidő. Ezért alapértelmezett marad.

**Regressziós teszt egy paranccsal**

```
python tools/regresszio.py              # 4 szintetikus eset, összevetés az alapállapottal
python tools/regresszio.py --rogzit     # szándékos javítás után: új alapállapot
python tools/regresszio.py --eset hold_alap -- --no-sat-mask   # egy eset, extra kapcsolóval
```

Esetek: normál, beégett és ugró Hold, Nap. A mutatók (részlethűség, kráterkontraszt / foltmélység,
fotometriai hiba, hamis foltok, illesztési maradék) tűréssel vetődnek össze a
`tools/regresszio_alap.json`-nal; a kimenet SHA-256 lenyomata megmutatja, hogy bitre azonos-e.
Kilépési kód: 0 rendben, 1 romlás, 2 hiba. Minden kódmódosítás után ezt érdemes lefuttatni
(kb. 15 perc).

## v0.6 – dekonvolúciós élesítés a Hold pereméből mért PSF-fel

A régi wavelet-élesítés minden felvételre ugyanazt a fix rétegerősséget használta. A v0.6 helyette **megméri**, mennyire mosódott el a stack, és ezt az elmosódást **visszafordítja** (dekonvolúció). Holdnál ez az alapértelmezés (`--sharpen-mode auto`, a felületen **Dekonvolúciós élesítés**). Ha a perem nem mérhető (pl. vékony sarló), a program a régi wavelet-élesítést használja.

**Hogyan működik** (`holdstack/sharpen.py`)
1. **PSF a peremből.** A Hold megvilágított pereme a valóságban éles lépcső. Robusztus körillesztés a peremre (a terminátor nem kör, kiesik). A sugár a valódi legmeredekebb pontra kerül, mert fényudvarnál a maszk határa kint van az égen. A szögenként igazított profilok mediánjára elmosott lépcsőt (erf) illeszt, szabad belső/külső szinttel, így a szórt fény „szoknyája” nem torzít. Ismert elmosású mesterséges korongon, fényudvarral is 2–7%-on belül pontos.
2. **Richardson–Lucy dekonvolúció**: 30 iteráció, a mért PSF 0,8-szeresével, csillapítással, **70%-os erősséggel** (`--deconv-strength`, a felületen „Dekonvolúció erőssége”).
   **Csúcsfény-védelem:** az élesített kép sehol sem lehet 2%-nál fényesebb a bemenet 5×5-ös környezetének legfényesebb pontjánál (puha korlát). Ami a stackben nem égett be, az az élesítéstől sem ég be.
3. **Sötét-kivezetés:** ahol a helyi fényesség a korong mediánjának ~30%-a alatt van (terminátor, árnyékok), a dekonvolúció fokozatosan kikapcsol. Ott főleg a zajt erősítené („férges” hullámminta).
4. **Haló-fék csak a perem sávjában:** a perem körüli ~6·σ sávban az eredmény nem léphet túl nagyon a bemenet helyi min/max értékén. Így eltűnik a perem menti világos csík, a felszín belseje pedig nem lágyul.

**Hogyan mértük.** A Holdhoz nincs „igazság”, ezért a mérések egy független tesztpadon futottak (`tools/bench_rl.py`, `tools/bench_rl2.py`). Az igazság a stack felére kicsinyített, élesebb és kevésbé zajos változata. Ezt a stack saját PSF-jére mostuk el, és hozzáadtuk a stack saját, valódi (korrelált) zaját. A tesztpad 3 valódi stacken futott: h001-videó, 20260112-videó, 17 fotó.

| Hiba az igazsághoz (élesítés nélkül = 1, kisebb a jobb) | perem sávja | felszín |
|---|---|---|
| Régi wavelet (2,0/1,5/1,2/1,0) | 0,76 | 0,87 |
| RL 40 / 0,8 | 0,50 | 0,72 |
| RL 40 / 0,8 + sötét-kivezetés + peremfék (v0.6) | 0,53 | 0,72 |

**v0.6.1 – a v0.6 túl agresszív volt.** A teljes erejű dekonvolúció a fényes kráterperemeket a bemenetnél jóval fényesebbre húzta: a h001-videón a szinte fehér (> 0,95) pixelek aránya 0,002%-ról 0,085%-ra nőtt, ezek beégtek. Az újabb fotós stacken ráadásul túllőtt: a hibája rosszabb lett, mint élesítés nélkül. Új mérés (`tools/bench_gentle.py`, hiba a tesztpadon és csúcsfény a valódi stacken):

| Változat | hiba: h001 / 20260112 / fotók (élesítés nélkül = 1) | > 0,95 pixelek átlaga |
|---|---|---|
| Régi wavelet | 0,87 / 0,80 / 0,88 | 0,001% |
| v0.6: RL 40 / 0,8 | 0,74 / 0,56 / **1,05** | **0,028%** |
| **v0.6.1: RL 30 / 0,8, 70%, csúcsfény-védelem (új alap)** | **0,79 / 0,68 / 0,77** | **0,001%** |

Az új alap mindhárom felvételen jobb a régi waveletnél, és nem ég be.

- Az iterációszám és a PSF-arány rácson lett kiválasztva (10–80 iteráció × 0,7–1,0). A 30–60 iteráció és a 0,8-es arány mindhárom felvételen közel optimális. 1,0-nál (a teljes PSF-fel) már túllő.
- **Wavelet a dekonvolúció után minden esetben rontott**, zajos rétegküszöböléssel is. Ezért az új alap nem használ waveletet.
- Kipróbált, de elvetett ötlet: a stack *önmagán* végzett kalibrációja (a stackot még egyszer elmosva keresni a legjobb beállítást). Ingadozott, és elmaradt a fenti rögzített beállítástól, mert a stack maga is elmosott „igazság”. Emiatt a wavelet-erősségek külön próbafutásos kalibrációja sem került be: a mérés szerint nincs mit kalibrálni rajtuk.
- A dekonvolúciót a mérés a hibamértéktől függetlenül szemre is igazolta: a kráterperemek és a kis kráterek határozottabbak, a zaj nem nő láthatóan.

**Napnál** ugyanez a PSF-mérés került a `_nap_reszlet` képbe. A régi, momentum-alapú becslés kb. 1,6 px-nél telítődött, ezért a valódi Napon 2,85 px helyett 1,6-ot mért. A helyes PSF-fel a szintetikus igazsághoz igazítva a PSF-arány 0,7 lett: foltmélység-arány 1,013, túllövés 4,2% (igazság 3,0%). A Nap `_elesitett` képe továbbra is waveletes, mert a teljes korong dekonvolúciója a granulációt rontotta.

## v0.5 – minőség az első, és gyorsabb sűrű AP-rács

**Elv: a képminőség az elsődleges szempont, a sebesség csak utána.** Gyorsítás csak akkor kerül be, ha a minőségi mutatók nem romlanak.

| Változás | Hatás |
|---|---|
| AP-nkénti élességmérés integrálképpel | 1,01 → 0,065 s/kocka (4195 AP), azonos eredmény (eltérés 4e-7) |
| AP-mérés külön folyamatokban (GIL nélkül) | azonos számítás, valódi párhuzamosság |
| Torzítás sűrű táblázatból (1 px-es rács, bilineáris) | 1,75 s → ~0,02 s/kocka, hiba < 0,001 px |
| Eltolási mező rácsa = AP-lépés/4 (2–8 px), bilineáris szétosztás | mintavételi hiba < ~0,02 px |
| **Visszaállítva minőségért:** ECC finom szint 30 iteráció (12 helyett) | kisebb globális maradék (fotó p95: 4,87 → 4,50 px) |
| **Visszaállítva minőségért:** torzítás-kalibráció 60 kocka, 600 pont (30/400 helyett) | videó: torzítás-maradék 0,518 → 0,500 px |
| Kipróbálva és elvetve: kötegelt FFT-s AP-mérés | lassabb volt (1,85 s vs 0,46 s), lapos csúcsoknál eltérő csúcsot adott |

**Videó, kalibrált futás (24 px-es box, 20%):**

| | v0.4 (tegnap) | v0.5 |
|---|---|---|
| Részlet | 3,5764e-4 | **3,5968e-4 (+0,6%)** |
| Élességmérték | 1,3319e-4 | **1,3428e-4 (+0,8%)** |
| Zaj | 0,00123 | 0,00123 |
| Torzítás-maradék | 0,518 px | **0,500 px** |
| Futásidő | 1672 s | **1290 s (−23%)** |

Az alapértékes v0.3-hoz képest (64 px, kalibráció nélkül): részlet +2,4%, élesség +4,3%, zaj −2%.

A mostani leghosszabb lépések a minőségi beállítások miatt vannak:
- torzítás-illesztés 60 kockán: ~270 s
- globális ECC 30 iterációval: ~230 s

Példa: a mintavideóra 36 px-es AP-boxot, 13 px-es keresést, erős élesítést és 0,7-es színszegély-csillapítást javasol. A 17 fotóra 56 px-es boxot (a digitális zoom miatt ~2980 px a Hold), 22 px-es keresést, 30%-ot és legalább 5 képet.

### Fontosabb opciók

| Opció | Alap | Jelentés |
|---|---|---|
| `--percent` | 20 | AP-nként a legjobb ennyi % kerül a stackbe |
| `--min-frames` | 5 | de legalább ennyi képkocka |
| `--candidates` | 50 | videónál a globálisan legjobb % megy a részletes feldolgozásba (≤ 60 kockánál mind) |
| `--half-box` | 32 | AP-box félszélessége px-ben (nagyobb = stabilabb, kisebb = finomabb torzításkövetés) |
| `--search` | 16 | lokális keresési sugár px-ben |
| `--no-refine` | | a finomító második mérés kihagyása (gyorsabb) |
| `--no-flat` | | a vinyettálás-korrekció kikapcsolása |
| `--sharpen-mode` | auto | `auto`: dekonvolúció a Hold pereméből mért PSF-fel (lásd v0.6); `wavelet`: a régi kézi élesítés |
| `--sharpen` | 2.0,1.5,1.2,1.0 | wavelet-rétegek erőssége (1 = változatlan), csak a fényességcsatornán; csak `wavelet` módban, vagy ha a perem nem mérhető |
| `--no-geometria` | | a sugárirányú lencsetorzítás-modell kikapcsolása (marad a polinom, mint v0.11 előtt) |
| `--no-distortion` | | a szenzorhoz kötött torzítás önkalibrációjának kikapcsolása |
| `--dist-deg` | 3 | a torzításpolinom foka (2–4) |
| `--stretch` | | automatikus széthúzás fej-térrel; **alapból ki**, a fényesség megegyezik a bemenetével |
| `--knee` | 0.85 | lágy csúcsfény-levágás kezdete az élesített képen |
| `--no-ca` | | a kromatikus aberráció korrekciójának kikapcsolása |
| `--defringe` | 0.5 | színszegély-csillapítás erőssége az élesített képen (0–1) |
| `--mineral` | 4 | „mineral moon” (ásványi hold) színerősítés; Holdnál mindig készül (0 = mégse) |
| `--deconv-strength` | 0.7 | a dekonvolúciós élesítés erőssége 0–1 |
| `--no-psf-helyfuggo` | (helyfüggő) | egyetlen PSF a dekonvolúcióhoz a helyfüggő helyett |
| `--no-feliratozas` | (készül) | ne készüljön `_feliratozott` kép (alakzatnevek) |
| `--ido` | (metaadat) | a felvétel ideje, ha a metaadatból nem olvasható |
| `--no-kiegyenlites` | (készül) | ne készüljön a normalizált (B) ág: `_kiegyenlitett_*` képek |

### Kromatikus aberráció

1. **Képkockánként, a stack előtt:**
   - Rácspontokon méri, mennyire csúszik el a piros és a kék csatorna a zöldhöz képest (zero-mean NCC, szubpixel). Legfeljebb 16 képkockából, időben egyenletesen.
   - Ebből a szenzorhoz kötött, robusztus 2. fokú polinom-mezőt illeszt, és **minden képkockát** ezzel korrigál.
   - Így a vándorló Hold különböző helyzeteiben más-más színhiba nem kenődik össze.
2. **A kész stacken:** egy második, lineáris mező a maradékot és a légköri diszperziót veszi ki.
3. **Szegélycsillapítás** (`--defringe`): az erős fényesség-éleknél a krominanciát a környezeti átlag felé húzza. A fényesség érintetlen marad.

Megjegyzés: a Samsung telefon JPEG-jei már a telefonban CA-korrigáltak (a mért maradék ≤ 0,15 px). A videókockáknál és a nyers felvételeknél nagyobb lehet.

### Ásványi hold (mineral moon)

Holdnál mindig elkészül: `*_mineral.tif` és `*_mineral.png` (erősség: `--mineral`, alap 4).
- A fényesség az élesített képé.
- A színinformáció lépései:
  1. Zajmentesítés: normált konvolúció, csak a megvilágított felszínből.
  2. A nagy léptékű színátmenet levonása, 2. fokú polinommal. Ez a telefon színvinyettálása, a fehéregyensúly és a légkör hatása, nem ásványi szín.
  3. Erősítés a megadott szorzóval.
- A perem és a terminátor felé a szín fokozatosan halványul, mert ott a színhiba és a háttér-bekeverés miatt megbízhatatlan.
- A valódi regionális különbségek megmaradnak: a titánban gazdag mare-k kékesek, a vasban gazdagok narancsosak.

### Fényesség: miért nem ég be

- A stack **súlyozott átlag**, ezért a fényessége megegyezik a bemeneti képekével. Nincs automatikus széthúzás.
- A vinyettálás-flat úgy van normálva, hogy a Hold által bejárt területen az átlaga 1 legyen. A képkockánkénti erősítések átlaga is 1. A korrekció tehát összességében nem világosít.
- Az élesítés csak a fényességet erősíti (a színarány marad). A túllövéseket lágy csúcsfény-levágás (tanh roll-off) kezeli, nem kemény vágás.
- A futás a bemenet, a stack és az élesített kép beégett pixelarányát is kiírja és a jelentésbe menti.

### Kimenet (`-o` mappa)

- `*_stack.tif`: 16 bites, élesítetlen stack. Ezt érdemes továbbvinni (Registax, AstroSurface, PixInsight).
- Mindig PNG-ben (8 bit) és TIF-ben (16 bit) is:
  - `*_stack`: az élesítetlen stack
  - `*_elesitett`: dekonvolúciós élesítéssel (Napnál és `--sharpen-mode wavelet` esetén waveletes)
  - `*_wavelet`: a régi wavelet-élesítéssel, összehasonlításhoz
  - `*_kiegyenlitett_stack/_elesitett/_wavelet/_mineral`: ugyanez a fényességre és színhőmérsékletre normalizált stackből (csak Holdnál)
  - `*_feliratozott`: a kiegyenlített kép a felszíni alakzatok nevével (csak Holdnál)
  - `*_mineral`: ásványi hold (csak Holdnál)
- `*_aps.jpg`: az alignment pointok a referencián. Zöld = megbízható, piros = gyakran sikertelen.
- `*_flat.png`: a becsült vinyettálás.
- Napnál: `*_nap_kiemelt.png/.tif` (szélsötétedés-kiegyenlített), `*_nap_reszlet.png/.tif` (umbra–penumbra dekonvolúció + fáklyamezők), `*_pormaszk.png`.
- `*_report.json`: minden paraméter, képkockánkénti élesség, illesztés, erősítés és súly.

## Algoritmus röviden

1. **Elemzés:**
   - Kicsinyített kép, Hold-maszk (az égi háttér és a blende kimarad).
   - Zajtűrő élesség: Gauss utáni Laplace-variancia / fényesség².
2. **Globális illesztés:**
   - AKAZE jellemzőpontok + RANSAC a durva becsléshez (nagy ugrás és forgás is mehet).
   - ECC **homográfia** két szintű piramison, csak a Hold-maszkon.
3. **Önkalibráló flat:**
   - A szenzorhoz rögzített vinyettálás 3. fokú polinomként, robusztus (Huber) illesztéssel.
   - Képkockánkénti erősítés-kiegyenlítés.
4. **Referencia:** a legjobb 5% átlaga.
5. **Torzítás-önkalibráció:**
   - A telefon ferdesége és az okulár miatt a kép a szenzorhoz kötötten, nemlineárisan torzul.
   - Modell: u = x + s·Σ c·monom((x−c)/s), 2–3. fokú tagok, x és y komponensre is.
   - A pontpárok a ref-pont és a képkockabeli helye (globális homográfia + mért AP-eltolás), legfeljebb 60 képkockából, időben egyenletesen.
   - Becslés „variable projection” módszerrel: adott c mellett képkockánként zárt alakú homográfia, a maradékra robusztus (Huber) legkisebb négyzetek.
   - Csak akkor alkalmazza, ha a maradékot ≥ 5%-kal csökkenti.
   - Utána a referencia és az AP-rács a torzítatlan térben épül újra, így a kimenet geometriája „kivasalt”.
6. **AP-rács:** lépcsőzetes, fényesség-, lefedettség- és struktúra-szűréssel.
7. **Lokális mérés:**
   - Zero-mean NCC (`matchTemplate`), szubpixeles parabola.
   - Kiugrók szűrése a szomszédok mediánjával.
   - AP-nkénti élesség az **eredeti**, nem interpolált képkockán.
8. **Finomítás:** AP-alapú élesebb referencia, majd újramérés.
9. **Stack:**
   - AP-nként a legjobb N% lágy kiválasztással.
   - A lokális eltolási mező, a homográfia és a torzítás **egyetlen** interpolációban (bicubic remap).
   - Pixelenkénti súlyozott átlag érvényességi maszkkal. Nincsenek patch-varratok.
10. **Mentés:** kivágás, 16 bites TIFF az eredeti fényességi skálán, wavelet-élesítés lágy csúcsfény-levágással.

Részletes háttér, szakirodalom és mérések: `KUTATAS_es_TERV.md`.

## v0.3 – gyorsítás

| Bemenet | v0.2 | v0.3 | Minőség |
|---|---|---|---|
| Videó, 620 kocka, 4K | 1483 s (~25 perc) | **796 s (~13 perc)** | élesség 1,293e-4 → 1,287e-4, fényesség azonos, torzítás-maradék 0,50 → 0,52 px |
| 17 fotó, 12 MP | 249 s | **141 s** | élesség 3,025e-5 → 3,030e-5, fényesség azonos |

A gyorsítás forrásai:
- **ROI munkaterület:** az első referencia után minden mérés és a stack csak a Hold körüli kivágáson fut. A videón ez a kép 55%-a.
- **Durva rácsú leképezés:** az eltolási mező, a homográfia, a torzítás és a CA 8 px-es rácson számolódik, majd lineárisan felskálázódik. A hiba < 0,01 px.
- **CA a stack remapjébe olvasztva:** csatornánként egyetlen interpoláció, nincs külön teljes képes CA-lépés.
- **Gyors elemzés:** szürke uint8, élesség és telítés csak a Hold kivágásán. 207 s → 55 s.
- **Rövidebb ECC finom szint, és a torzítás-kalibráció 30 kockán:** a maradékot úgyis az AP-mérés veszi át.

A videón a kromatikus aberráció érdemi volt: R legfeljebb 1,06 px, B legfeljebb 0,68 px. Ezt a program képkockánként korrigálta.

## Eredmények v0.2-vel

v0.2 újdonságai: torzítás-önkalibráció, fényességmegőrzés, kromatikus aberráció, ásványi hold, grafikus felület.

**Videó** (21 s, 620 kocka, 4K):
- A torzítás-korrekció a Holdon legfeljebb 24,6 px-ig egyenesít, a pontpár-maradék 0,78 → 0,49 px.
- A helyi maradék eltolás p95 értéke 2,7 → 2,0 px.
- Nincs beégett pixel. Az élesített kép 99,9%-os fényességszintje 0,82; v0.1-ben teljes fehérre volt húzva.
- A videót a CA-korrekció és az ásványi hold beépítése előtt futtattam, így ezek eredménye itt nincs.

**17 fotó:**
- A torzítás-korrekció legfeljebb 41 px a Holdon, a pontpár-maradék 1,43 → 0,62 px.
- A kromatikus aberráció ≤ 0,1 px, mert a telefon JPEG-je már korrigált. A program ezt is kijavítja.
- Nincs beégés. Ásványi hold kép készült `--mineral 5` erősséggel.

## Eddigi eredmények (v0.1)

| Bemenet | Felvétel | Eredmény | Futásidő |
|---|---|---|---|
| Videó, 21 s, 620 kocka, 4K H.264, Samsung | Dobson + telefon az okulárban | 310 jelölt, 881 AP, 100% sikeres AP-mérés, a lokális eltolás mediánja 0,77 px (p95: 2,7 px). Nincs dupla kontúr, részletgazdagabb, mint a legjobb egyedi képkocka. | ~23 perc |
| 17 JPG, 4000×3000, digitális zoom 1,72× | ugyanaz, egyedi fotók | 956 AP, 99,9% sikeres mérés, a becsült vinyettálás 0,75…1,14. Nincs dupla kontúr, kb. 20%-kal kisebb a zaj. | ~2,5 perc |

**Ismert korlátok és következő lépések:**
- Lassú 4K videón (~23 perc).
  - A globális ECC illesztés ritkítható: szomszédos képkockák kezdőértéke, kisebb piramis.
  - Az AP-mérés vektorizálható vagy GPU-ra vihető.
- A szenzorhoz kötött nemlineáris torzítást most a homográfia és a lokális AP-mező együtt kezeli. A külön torzítás-önkalibráció még hiányzik.
- Szintetikus tesztvideó-generátor a pixelpontosság számszerű ellenőrzéséhez.
- RAW/DNG bemenet, sigma-clipping, drizzle, RGB-csatornák lokális igazítása, grafikus felület.
