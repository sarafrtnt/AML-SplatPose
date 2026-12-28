# Pose-Agnostic Anomaly Detection with Gaussian Splatting: From Detection to Synthetic Defect Generation

Advanced Machine Learning, anno accademico 2026-27. TA: Silvio Chito

Autrici: Sara Fortunato, Federica Giordano, Diana Lisi, Francesca Roscigno

**Come usare questa bozza.** Dove c’è scritto DA FARE manca qualcosa. Le righe “In parole semplici” sono spiegazioni per noi, da cancellare prima della consegna. Ognuna scrive solo nella propria sezione.

## Abstract

**[DA FARE: Tutte, alla fine: 5-6 righe con problema, cosa abbiamo fatto, risultato principale]**

## Introduzione

**[DA FARE: Tutte. Tre punti: 1) perché cercare difetti senza conoscere la posa è difficile; 2) il limite di SplatPose, che segnala ogni differenza; 3) la nostra domanda: i difetti sintetici aiutano a riconoscere quelli veri?]**

## Lavori collegati

**[DA FARE: Chi se ne occupa: da decidere. La traccia indica: MVTec AD, PatchCore, CutPaste, DRAEM, 3D Gaussian Splatting, PAD/OmniposeAD, SplatPose]**

## Dataset e metriche

Usiamo MAD-Sim, la versione simulata del dataset MAD [7]: immagini di oggetti LEGO generate con Blender. Per ogni oggetto le immagini di training sono solo sane e hanno la posa nota. Le immagini di test sono sane o difettose e la loro posa non è nota. I difetti sono di tre tipi: Burrs (materiale in più), Stains (macchie di colore) e Missing (un pezzo assente).

Abbiamo scelto i quattro oggetti della Tabella 1 della traccia. Due hanno risultati alti nel paper (Unicorn e Mallard) e due più bassi (Owl e Cat), quindi possiamo studiare sia i casi in cui il metodo funziona sia quelli in cui fatica.

**Tabella 1.** Immagini di test usate per ogni oggetto.

| Oggetto | Immagini di test | Sane | Difettose |
|:---|:---:|:---:|:---:|
| Unicorn | 242 | 20 | 222 |
| Mallard | 237 | 20 | 217 |
| Owl | 230 | 30 | 200 |
| Cat | 343 | 36 | 307 |

Le metriche sono tre. L’**image AUROC** misura se il metodo distingue le immagini difettose da quelle sane. Il **pixel AUROC** misura se trova i pixel del difetto. L’**AUPRO** misura anch’esso la localizzazione, ma dà lo stesso peso a ogni difetto, grande o piccolo. Per tutte e tre, 100 è il valore perfetto; per l’AUROC, 50 equivale a tirare a caso.

> *In parole semplici: image AUROC 80 vuol dire questo: prendo a caso una foto rotta e una sana, e 80 volte su 100 la rotta ha il punteggio più alto.*

## Riproduzione di SplatPose

Sezione di Sara.

### Metodo

SplatPose [3] confronta ogni immagine di test con un’immagine dello stesso oggetto sano, vista dalla stessa posizione. Lavora in tre fasi.

**Ricostruzione.** Dalle immagini sane, con posa nota, si costruisce un modello 3D dell’oggetto con 3D Gaussian Splatting [2]. L’oggetto è rappresentato da tante piccole Gaussiane, ognuna con posizione, forma, opacità e colore. In SplatPose il colore di una Gaussiana è lo stesso da ogni punto di vista.

> *In parole semplici: è una copia 3D dell’oggetto sano, fatta di tante macchioline, che si può fotografare da dove si vuole.*

**Stima della posa.** Per un’immagine di test non si sa da dove è stata scattata. LoFTR [8] cerca l’immagine di training più simile e ne prende la posa come punto di partenza. La posa viene poi corretta in 175 passi: a ogni passo si genera un’immagine dal modello 3D, si misura quanto è diversa da quella di test e si riduce la differenza. È possibile perché il renderer è differenziabile. La funzione da minimizzare è L = 0,8 · L1 + 0,2 · (1 − SSIM).

> *In parole semplici: prima trovo una foto scattata più o meno dallo stesso punto, poi mi sposto un po’ alla volta finché le due immagini coincidono. L1 confronta i pixel, SSIM confronta la struttura.*

**Rilevamento.** L’immagine di test e quella generata dal modello sano passano in una rete già addestrata, EfficientNet-B4 [9]. Le differenze tra le loro caratteristiche, sommate a quelle tra i pixel, formano la mappa di anomalia. Il punteggio dell’immagine è il valore più alto della mappa.

> *In parole semplici: metto accanto la foto e la copia sana: dove sono diverse, la mappa si accende. Conta il punto più acceso.*

### Impostazioni degli esperimenti

Partiamo dal codice ufficiale di SplatPose e usiamo le impostazioni del paper: tutte le immagini di training, 30.000 iterazioni di Gaussian Splatting e 175 passi di correzione della posa. Gli esperimenti girano su Google Colab con una GPU T4. Abbiamo aggiunto al codice il salvataggio di modello, pose, immagini di riferimento, mappe e metriche, che servono anche alle sezioni successive, e abbiamo evitato di ricaricare LoFTR a ogni immagine. Ogni oggetto è stato eseguito una volta sola, con seed 0.

Per Unicorn il training dura circa 10 minuti. Sulla nostra GPU una immagine di test richiede circa 28 secondi, spesi in gran parte nella ricerca iniziale con LoFTR.

### Risultati della riproduzione

I nostri risultati sono vicini a quelli del paper: la media dell’image AUROC è 90,2 contro 91,1, quella del pixel AUROC 99,4 contro 99,5.

**Tabella 2.** Confronto con il paper [3], impostazioni standard. I valori del paper sono medie di 5 esecuzioni (± deviazione standard); i nostri vengono da una sola esecuzione.

| Oggetto | Image AUROC paper | Image AUROC nostro | Pixel AUROC paper | Pixel AUROC nostro | AUPRO paper | AUPRO nostro |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Unicorn | 97,9 ± 1,1 | 98,2 | 99,6 | 99,6 | 95,4 | 95,4 |
| Mallard | 97,4 ± 0,5 | 97,4 | 99,7 | 99,7 | 97,2 | 97,3 |
| Owl | 86,8 ± 0,9 | 85,4 | 99,2 | 99,2 | 94,2 | 94,0 |
| Cat | 82,4 ± 1,3 | 80,0 | 99,3 | 99,1 | 94,7 | 94,0 |
| **Media** | **91,1** | **90,2** | **99,5** | **99,4** | **95,4** | **95,2** |

Unicorn e Mallard coincidono quasi con il paper. Owl e Cat sono più bassi di 1,4 e 2,4 punti, cioè un po’ più della deviazione standard riportata. Con una sola esecuzione non possiamo dire se la differenza dipenda dal caso. Anche nel paper questi due oggetti sono i più difficili dei quattro.

Il pixel AUROC resta sopra 99 anche dove l’image AUROC scende a 80. Quasi tutti i pixel di un’immagine sono sani e facili da classificare, quindi questa metrica resta alta anche quando qualche difetto viene perso.

> *In parole semplici: se quasi tutta la foto è sfondo, indovinare lo sfondo basta per avere un voto alto sui pixel.*

### Esempi qualitativi

Gli esempi sono scelti con una regola uguale per tutti gli oggetti: per ogni tipo di difetto il caso rilevato con punteggio mediano, poi il difetto perso con il punteggio più basso e il falso allarme con il punteggio più alto. La soglia che separa “rilevato” da “perso” è calcolata sulle etichette di test: serve solo a scegliere gli esempi e non è un risultato.

![Figura 1](figure/esempi_02Unicorn.png)

**Figura 1.** Unicorn. Da sinistra: immagine di test (in rosso il difetto vero), immagine sana generata, mappa di anomalia, maschera vera. Nei tre casi rilevati la mappa si accende sul difetto. La macchia persa occupa pochissimi pixel.

![Figura 2](figure/esempi_16Cat.png)

**Figura 2.** Cat. Nell’ultima riga l’oggetto è sano, ma l’immagine generata ha un’orientazione diversa da quella di test: la posa stimata è sbagliata e tutta la sagoma viene segnalata.

![Figura 3](figure/esempi_07Owl.png)

**Figura 3.** Owl. La mappa si accende debolmente anche su parti sane. Nell’ultima riga la sagoma coincide, ma le ombreggiature sulla superficie scura sono diverse.

### Perché Owl e Cat sono più difficili

Il problema sta soprattutto nelle immagini sane. I difetti ricevono punteggi simili nei quattro oggetti, mentre le immagini sane di Owl e Cat hanno un punteggio mediano da 2,4 a 3,4 volte più alto di quelle di Unicorn e Mallard. Sane e difettose quindi si confondono.

![Figura 4](figure/distribuzione_score.png)

**Figura 4.** Punteggio di ogni immagine di test, diviso per tipo. La linea nera è la mediana. In Owl e Cat le immagini sane (good) si sovrappongono a quelle difettose. I punteggi sono normalizzati per oggetto, quindi le altezze non si confrontano tra un grafico e l’altro.

**Tabella 3.** Image AUROC per tipo di difetto (immagini sane contro un solo tipo di difetto).

| Oggetto | Burrs | Missing | Stains |
|:---|:---:|:---:|:---:|
| Unicorn | 95,7 | 100,0 | 95,5 |
| Mallard | 97,0 | 99,8 | 86,4 |
| Owl | 69,6 | 92,6 | 81,2 |
| Cat | 69,9 | 92,7 | 64,0 |

Il tipo di difetto conta. I pezzi mancanti restano facili anche su Owl e Cat, con AUROC sopra 92. Burrs e Stains scendono invece fino a 64.

Abbiamo cercato la causa in due direzioni.

**Posa sbagliata.** Confrontiamo la sagoma dell’oggetto nell’immagine di test e in quella generata, senza contare la zona del difetto. Se si sovrappongono per meno del 90% (IoU), consideriamo la posa sbagliata. Succede in 49 immagini su 343 di Cat (14%), in 6 su 242 di Unicorn e in nessuna di Mallard e Owl. La soglia è una nostra scelta: con 0,85 le immagini di Cat sono 34, con 0,95 sono 67. La Figura 10 in appendice mostra i casi peggiori. Quattro delle 49 immagini sono sane e, con la soglia usata per scegliere gli esempi, diventano tutte falsi allarmi. Senza le 49 immagini l’image AUROC di Cat sarebbe 82,9 invece di 80,0: la posa spiega quindi solo una parte della difficoltà. Questo valore serve solo a capire l’errore e non è un risultato. Nel paper, invece, l’errore di posa di Cat è molto basso e quello di Owl è il più alto: non sappiamo da dove venga questa differenza.

> *In parole semplici: su Cat, una volta su sette, la copia sana è fotografata dal punto sbagliato, quindi il confronto non ha senso.*

**Riflessi e superfici scure.** In Owl le sagome coincidono quasi sempre, quindi questa misura non indica la posa come causa. Il colore di ogni Gaussiana non cambia con il punto di vista, e il modello non può riprodurre un riflesso che si sposta. Le differenze di ombreggiatura in Owl (Figura 3) sono compatibili con questa idea, ma non la dimostrano.

### Effetto delle impostazioni (ablation)

Cambiamo una impostazione alla volta e lasciamo le altre ai valori standard. Ogni valore è la media sui quattro oggetti. Nelle prove su iterazioni e passi di posa riusiamo la posa iniziale trovata da LoFTR nell’esperimento standard, perché non dipende da queste due impostazioni. Nelle prove sulle immagini di training usiamo 42 e 126 immagini, cioè il 20% e il 60% come nel paper, scelte a caso una volta sola (le 42 fanno parte delle 126). La posa iniziale si ricalcola solo se l’immagine scelta da LoFTR nell’esperimento standard non è tra quelle rimaste.

**Tabella 4.** Ablation, media sui quattro oggetti.

| Impostazione | Valore | Image AUROC | Pixel AUROC |
|:---|:---:|:---:|:---:|
| Immagini di training | 42 | 73,5 | 97,4 |
|  | 126 | 90,5 | 99,3 |
|  | 210 (standard) | 90,2 | 99,4 |
| Iterazioni di Gaussian Splatting | 7.000 | 90,8 | 99,4 |
|  | 15.000 | 91,5 | 99,4 |
|  | 30.000 (standard) | 90,2 | 99,4 |
| Passi di correzione della posa | 50 | 70,8 | 96,5 |
|  | 100 | 85,7 | 98,5 |
|  | 175 (standard) | 90,2 | 99,4 |
|  | 250 | 91,0 | 99,5 |

![Figura 5](figure/ablation_grafici.png)

**Figura 5.** Image AUROC (sopra) e pixel AUROC (sotto) al variare di una impostazione alla volta. La linea nera è la media dei quattro oggetti, la fascia grigia indica il valore standard. Le due righe hanno scale diverse.

**Immagini di training.** Con 126 immagini il risultato è praticamente quello standard (90,5 contro 90,2). Con 42 l’image AUROC medio scende a 73,5 e peggiorano tutti gli oggetti, soprattutto Owl, da 85,4 a 61,1. Nel paper, sugli stessi quattro oggetti, la media è 91,7 con il 60% delle immagini e 80,7 con il 20%. L’andamento è lo stesso, ma con 42 immagini siamo più bassi di circa 7 punti, e la differenza più grande è su Mallard (78,6 contro 90,6). Non ne abbiamo verificato la causa: può dipendere da quali immagini sono state estratte, perché abbiamo provato una sola estrazione. La Figura 6 mostra un caso tipico su Owl: con meno immagini l’oggetto generato è meno pulito e anche l’immagine sana riceve un punteggio più alto.

> *In parole semplici: con poche foto la copia 3D viene peggio, e i suoi difetti vengono scambiati per difetti dell’oggetto.*

![Figura 6](figure/ablation_esempi_foto.png)

**Figura 6.** Owl con 42, 126 e 210 immagini di training. Per ogni immagine di test: sopra l’immagine sana generata, sotto la maschera vera (prima colonna) e la mappa di anomalia. Dentro ogni riga di mappe la scala dei colori è la stessa. Per ogni impostazione mostriamo l’oggetto che perde di più con il valore più basso e, tra le immagini sane e tra quelle difettose, quella con la variazione di punteggio mediana.

**Passi di posa.** Contano molto: con 50 passi l’image AUROC medio scende da 90,2 a 70,8. Con 100 passi è 85,7, e la perdita viene quasi tutta da Cat, che passa da 80,0 a 63,7. Da 175 a 250 passi la media sale solo da 90,2 a 91,0: Unicorn, Mallard e Owl restano uguali, mentre Cat passa da 80,0 a 83,3. Con una sola esecuzione non possiamo dire se il miglioramento di Cat sia stabile. La Figura 7 mostra il motivo del calo: con 50 passi l’oggetto generato non è ancora allineato a quello della foto, quindi si accende tutta la sagoma, anche se l’oggetto è sano.

![Figura 7](figure/ablation_esempi_passi.png)

**Figura 7.** Mallard con 50, 100, 175 e 250 passi di posa. Stessa disposizione della Figura 6. Da 100 passi in poi si accende solo la zona del pezzo mancante.

**Iterazioni di Gaussian Splatting.** Contano poco: tra 7.000 e 30.000 iterazioni l’image AUROC varia di circa un punto e il pixel AUROC resta a 99,4. Con una sola esecuzione per valore non possiamo dire che 15.000 iterazioni siano meglio di 30.000. Anche le immagini generate sono quasi identiche (Figura 9 in appendice).

Anche nel paper l’image AUROC smette di crescere in modo sostanziale dopo circa 175 passi di posa.

## Difetti sintetici

Sezione della persona 2.

**[DA FARE: Come si modificano le Gaussiane per creare Stains, Missing e Burrs; come si ottiene la maschera; quante immagini; esempi visivi; quali difetti sembrano veri e quali no. La traccia chiede qui un’analisi qualitativa approfondita]**

## Detector addestrato sui difetti sintetici

Sezione della persona 3.

**[DA FARE: Le due versioni (solo immagine, immagine + riferimento sano), training, confronto con SplatPose]**

**Tabella 5.** Image AUROC (prime tre colonne) e pixel AUROC (ultime tre) sui difetti veri del test.

| Oggetto | SplatPose (nostro) | Solo immagine | Immagine + riferimento | SplatPose (nostro) | Solo immagine | Immagine + riferimento |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Unicorn | 98,2 | DA FARE | DA FARE | 99,6 | DA FARE | DA FARE |
| Mallard | 97,4 | DA FARE | DA FARE | 99,7 | DA FARE | DA FARE |
| Owl | 85,4 | DA FARE | DA FARE | 99,2 | DA FARE | DA FARE |
| Cat | 80,0 | DA FARE | DA FARE | 99,1 | DA FARE | DA FARE |
| **Media** | **90,2** | DA FARE | DA FARE | **99,4** | DA FARE | DA FARE |

**[DA FARE: Rispondere alle quattro domande della traccia: quali difetti sintetici aiutano; cosa succede con tipi mai visti; quante immagini servono; se un modello funziona su un altro oggetto]**

## Estensione

Sezione della persona 4.

**[DA FARE: Proposta del piano: DINOv2 al posto di EfficientNet-B4, da confermare nel gruppo. Domanda della traccia: rende il confronto più robusto ai piccoli errori di rendering e di posa?]**

## Conclusioni

**[DA FARE: Tutte, alla fine: risposta alla domanda dell’introduzione, limiti, cosa faremmo dopo]**

## Codice e riproducibilità

Codice: https://github.com/sarafrtnt/AML-SplatPose. **[DA FARE: Elenco dei notebook e degli script, e quale tabella o figura produce ognuno]**

## Bibliografia

[1] P. Bergmann, M. Fauser, D. Sattlegger, C. Steger. MVTec AD: a comprehensive real-world dataset for unsupervised anomaly detection. CVPR, 2019.

[2] B. Kerbl, G. Kopanas, T. Leimkühler, G. Drettakis. 3D Gaussian Splatting for real-time radiance field rendering. ACM Transactions on Graphics, 42(4), 2023.

[3] M. Kruse, M. Rudolph, D. Woiwode, B. Rosenhahn. SplatPose & Detect: Pose-agnostic 3D anomaly detection. CVPR Workshops, 2024.

[4] C.-L. Li, K. Sohn, J. Yoon, T. Pfister. CutPaste: Self-supervised learning for anomaly detection and localization. CVPR, 2021.

[5] K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, P. Gehler. Towards total recall in industrial anomaly detection. CVPR, 2022.

[6] V. Zavrtanik, M. Kristan, D. Skočaj. DRAEM: a discriminatively trained reconstruction embedding for surface anomaly detection. ICCV, 2021.

[7] Q. Zhou, W. Li, L. Jiang, G. Wang, G. Zhou, S. Zhang, H. Zhao. PAD: A dataset and benchmark for pose-agnostic anomaly detection. NeurIPS Datasets and Benchmarks, 2023.

[8] J. Sun, Z. Shen, Y. Wang, H. Bao, X. Zhou. LoFTR: Detector-free local feature matching with transformers. CVPR, 2021.

[9] M. Tan, Q. V. Le. EfficientNet: Rethinking model scaling for convolutional neural networks. ICML, 2019.

## Appendice

![Figura 8](figure/esempi_03Mallard.png)

**Figura 8.** Mallard. Stessa disposizione della Figura 1.

![Figura 9](figure/ablation_esempi_iterazioni.png)

**Figura 9.** Mallard con 7.000, 15.000 e 30.000 iterazioni di Gaussian Splatting. Stessa disposizione della Figura 6.

![Figura 10](figure/pose_16Cat.png)

**Figura 10.** Cat. Le sei immagini con la minore sovrapposizione tra le sagome. Sopra l’immagine di test, sotto quella generata.
