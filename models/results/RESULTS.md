# Resultater: robusthed og beregningseffektivitet

Beijing-samplet `beijing_20200` (49.934 trajectories), de Fréchet-trænede modeller fra databasen
(`tsmini.file`, `trajcl.file`, `convtraj.file`). Ingen modeller er trænet igen, og databasen er ikke ændret.
Seed 2000 overalt. Tallene er lavet af scripts i `models/results/scripts/` (se nederst).

Rådata: `robustness.csv` og `efficiency.csv` i samme mappe; rang pr. query i `parts/robustness_ranks_<model>.csv`.

## Tabel 5.5: Robusthed

1.000 queries fra test-splittet. Mean Rank: lavere er bedre (1 = den anden halvdel er nærmeste nabo blandt
49.934). HR@10: højere er bedre.

| Betingelse | Mål | TrajCL | TSMini | ConvTraj |
|---|---|---|---|---|
| a) Uændret | Mean Rank | 41.83 | 3.48 | 2.54 |
|  | Median rank | 9.0 | 1.0 | 1.0 |
|  | HR@10 | 0.504 | 0.772 | 0.734 |
| b) 20 % punkter fjernet | Mean Rank | 79.79 | 3.42 | 2.58 |
|  | Median rank | 15.0 | 1.0 | 1.0 |
|  | HR@10 | 0.462 | 0.769 | 0.736 |
| c) 40 % punkter fjernet | Mean Rank | 190.68 | 39.92 | 2.94 |
|  | Median rank | 33.0 | 1.0 | 1.0 |
|  | HR@10 | 0.403 | 0.682 | 0.718 |
| d) Punkter flyttet 100 m | Mean Rank | 4656.64 | 3.57 | 2.63 |
|  | Median rank | 1171.5 | 1.0 | 1.0 |
|  | HR@10 | 0.115 | 0.768 | 0.733 |
| e) Punkter flyttet 500 m | Mean Rank | 7779.03 | 8.23 | 5.31 |
|  | Median rank | 2801.5 | 3.0 | 2.0 |
|  | HR@10 | 0.064 | 0.696 | 0.691 |
| Reference: hel query, gemte embeddings | HR@10 | 0.599 | 0.810 | 0.771 |

Tillæg (ikke i planen): den anden mulige læsning af d) og e), hvor hele query-halvdelen forskydes samlet i én
tilfældig retning i stedet for at hvert punkt flyttes i sin egen retning.

| Betingelse | Mål | TrajCL | TSMini | ConvTraj |
|---|---|---|---|---|
| d2) Hele query-halvdelen forskudt 100 m (tillæg) | Mean Rank | 5106.32 | 3.66 | 2.71 |
|  | Median rank | 1240.0 | 1.0 | 1.0 |
|  | HR@10 | 0.104 | 0.767 | 0.729 |
| e2) Hele query-halvdelen forskudt 500 m (tillæg) | Mean Rank | 7824.07 | 8.33 | 7.13 |
|  | Median rank | 2752.5 | 3.0 | 3.0 |
|  | HR@10 | 0.068 | 0.685 | 0.664 |

## Tabel 5.6: Beregningseffektivitet

Responstid pr. query i ms: gennemsnit ± standardafvigelse (95-percentil), 1.000 queries efter 20 warm-up queries.
\* = syntetisk databasestørrelse (de gemte embeddings gentaget; søgetiden afhænger kun af antallet).

| Mål | TrajCL | TSMini | ConvTraj |
|---|---|---|---|
| Responstid CPU, 10.000 traj. | 7.66 ± 2.14 (P95 11.36) | 9.60 ± 7.66 (P95 16.18) | 2.75 ± 0.90 (P95 3.72) |
| Responstid CPU, 49.934 traj. | 14.91 ± 3.66 (P95 22.41) | 13.99 ± 6.63 (P95 22.23) | 4.29 ± 1.38 (P95 6.10) |
| Responstid CPU, 100.000 traj. * | 24.79 ± 6.52 (P95 36.17) | 18.89 ± 7.80 (P95 28.37) | 6.75 ± 1.49 (P95 9.67) |
| Responstid CPU, 1.000.000 traj. * | 182.23 ± 21.49 (P95 223.27) | 134.76 ± 44.87 (P95 218.36) | 38.67 ± 6.85 (P95 48.41) |
|   heraf embed / søg CPU, 49.934 traj. | 6.00 / 8.92 | 8.75 / 5.24 | 2.43 / 1.87 |
| Embed alle 49.934 traj. CPU | 245.7 s | 166.7 s | 26.1 s |
| Responstid GPU, 10.000 traj. | 7.48 ± 0.98 (P95 8.83) | 5.41 ± 6.65 (P95 6.57) | 3.50 ± 1.78 (P95 5.24) |
| Responstid GPU, 49.934 traj. | 9.66 ± 1.03 (P95 10.89) | 7.40 ± 0.77 (P95 8.39) | 5.13 ± 2.64 (P95 7.94) |
| Responstid GPU, 100.000 traj. * | 12.09 ± 1.37 (P95 13.24) | 9.79 ± 0.73 (P95 10.61) | 6.73 ± 8.10 (P95 10.14) |
| Responstid GPU, 1.000.000 traj. * | 54.11 ± 1.40 (P95 56.65) | 48.09 ± 14.57 (P95 53.80) | 18.32 ± 4.56 (P95 20.94) |
|   heraf embed / søg GPU, 49.934 traj. | 6.51 / 3.15 | 4.47 / 2.93 | 3.35 / 1.78 |
| Embed alle 49.934 traj. GPU | 48.4 s | 23.5 s | 10.3 s |
| Antal parametre | 2.762.893 | 328.480 | 190.196 |
| Embedding-størrelse | 256 float32 (1024 B) | 128 float32 (512 B) | 128 float32 (512 B) |

Baseline, eksakt Fréchet brute force mod 10.000 trajectories, 50 queries (CPU): 10 ms i gennemsnit, P95 16 ms (numba 4 threads, brute force over 10,000, Intel64 Family 6 Model 158 Stepping 9, GenuineIntel).

Parametre:
- TrajCL: encoder_q 2,631,309 + head 131,584; plus a frozen node2vec cell table of 42,700,800 values ((166800, 256))
- TSMini: TSMini encoder
- ConvTraj: ShortCutCNN, grid 175x140, max length 195

Hardware: CPU Intel(R) Core(TM) i5-7400 CPU @ 3.00GHz (4 cores / 4 threads); RAM 15,9 GB; GPU NVIDIA GeForce GTX 1070, 8192 MiB, 582.28; Microsoft Windows 10 Home.

## Sådan er tallene beregnet

### Fælles

- **Queries:** `numpy.random.default_rng(2000).choice` af 1.000 idx uden tilbagelægning blandt test-splittet
  (idx 42953–44952), sorteret. De samme 1.000 queries bruges for alle tre modeller og i begge dele.
- **Modeller:** de Fréchet-trænede checkpoints `beijing_20200_trajsimi_TSMini_frechet_best.pt`,
  `beijing_20200_trajsimi_TrajCL_frechet_best.pt` og ConvTraj `exp/beijing_20200/model/beijing_20200_frechet`.
- **Preprocessing og afstand:** Hver model embedder nye og ændrede trajectories med sin egen kode fra repoet.
  - TSMini: `utils.traj.preprocess_traj`, 7 features pr. punkt, L1.
  - TrajCL: celler via `merc2cell2`, node2vec-celle-embeddings og `generate_spatial_features`, encoder_q og regression-head, L1.
  - ConvTraj: lon/lat-sekvens plus et binært billede med 0,002°-celler, `ShortCutCNN.inference`, L2.
- **Kontrol af embedding-koden:** De 2.000 test-trajectories er embeddet igen og sammenlignet med de gemte
  embeddings i databasen:

| Model | Middel abs. afvigelse | Maks. abs. afvigelse | Samme nærmeste nabo (første 500) |
|---|---|---|---|
| TSMini | 1.51e-03 | 7.48e-02 | 0.974 |
| TrajCL | 5.45e-09 | 1.79e-07 | 1.000 |
| ConvTraj | 1.56e-06 | 2.84e-05 | 0.998 |

  TrajCL og ConvTraj rammer de gemte embeddings op til float-afrunding. TSMini afviger lidt; forklaringen står
  under afvigelser, punkt 4.

### Del 1: Robusthed

- **Opdeling:** Hver query deles i de lige punkter (`[::2]`, query-halvdelen) og de ulige (`[1::2]`, den anden
  halvdel). Det er samme opdeling som repoets TrajCL-robusthedssæt (`TrajCL/utils/preprocessing.py`).
- **Database:** de gemte embeddings af alle 49.934 trajectories. De 1.000 queries' rækker er udskiftet med
  embeddings af deres anden halvdel, så originalerne ikke er i databasen. De andre 48.934 er de gemte embeddings.
- **Ændringer:** De laves kun på query-halvdelen. Hver betingelse har sin egen generator,
  `default_rng([2000, i])`, så tallene kan genskabes præcist.
  - b) og c): `round(0,2·n)` hhv. `round(0,4·n)` punkter fjernes tilfældigt blandt de indre punkter, så første og
    sidste punkt altid bevares.
  - d) og e): hvert punkt flyttes 100 hhv. 500 virkelige meter (× 1,304 i Web Mercator) i sin egen tilfældige
    retning.
- **Mean Rank:** For hver query er rang = 1 + antallet af database-embeddings, der ligger strengt tættere på
  query-halvdelens embedding end dens egen anden halvdel. Kandidaterne er alle 49.934, og Mean Rank er
  gennemsnittet over de 1.000 queries. Medianen er også vist, fordi gennemsnittet er følsomt over for få
  outliers. Eksempel: TSMini c) har median 1, men ét kort query (idx 43044: 22 punkter, kun 7 tilbage efter
  opdeling og fjernelse) får rang 35.784 og trækker alene gennemsnittet op med ca. 36.
- **HR@10:** |modellens top-10 ∩ sand top-10| / 10, gennemsnit over de 1.000 queries.
  - Modellens top-10 er de nærmeste blandt de 2.000 test-trajectories, med query-rækkerne udskiftet som ovenfor.
  - Den sande top-10 er de 10 test-trajectories med mindst Fréchet-afstand til den fulde query
    (`data.ground_truth`).
  - Queryens eget idx er udeladt af begge lister, som i repoets `hitting_ratio`.
  - Referencerækken er HR@10 for den fulde, uændrede query med de gemte embeddings, beregnet på samme måde.

### Del 2: Beregningseffektivitet

- **Responstid:** embed queryen (modellens preprocessing og forward pass, én query) + afstand til alle
  database-embeddings + top-10 + kopiering af de 10 id'er til CPU'en. Den måles med `time.perf_counter`, og på
  GPU synkroniseres der før hver tidsmåling.
  - Database-embeddings er lagt på enheden på forhånd; indlæsningen er ikke med i tiden.
  - De 20 warm-up queries er andre test-trajectories (seed 2001), som ikke indgår i de 1.000 målte.
  - Queries er de fulde, uændrede trajectories.
  - "heraf embed / søg" deler tiden op for 49.934.
- **Databasestørrelser:** 10.000 = de første 10.000 gemte embeddings (idx 0–9.999), 49.934 = alle. 100.000 og
  1.000.000 er de gemte embeddings gentaget og markeret med \*.
- **Embed alle 49.934:** batches på 256, preprocessing medregnet, én warm-up-batch først.
- **Fréchet-baseline:** `exact_one_to_all` fra `TSMini/search.py` (diskret Fréchet, numba, parallelt over
  databasen) fra 50 af de samme queries til trajectories idx 0–9.999, én query ad gangen. Den første kørsel
  (JIT-kompilering) er ikke medregnet.

## Afvigelser fra planen

1. **Placering:** Filerne ligger i `models/results/` og ikke i `results/` i roden, fordi repoets resultatmappe
   allerede er `models/results/`. Scripts ligger i `models/results/scripts/`, mellemresultater i
   `models/results/parts/`. Kun nye filer er skrevet.
2. **Opdeling:** `trajcl.test_trajectory` er ikke brugt som data. Den passer ikke til planen: den bruger idx
   39.947–49.933 og ikke test-splittet, databasen er kun 9.987 trajectories, ændringerne er lavet på både query og
   database, og der er intet seed. Kun dens opdelingsmetode (lige/ulige punkter) er genbrugt.
3. **HR@10:** Modellens top-10 søges inden for test-splittet og ikke i hele databasen, fordi ground truth kun
   findes dér. Queryens eget idx er udeladt af begge lister.
4. **TSMini-padding:** TSMini's embedding afhænger af padding. `padding_traj` gentager sidste punkt op til den
   længste trajectory i batchen, og attention-masken bygges ud fra den længste rigtige længde i batchen.
   - Embeddes en trajectory alene, får den ingen padding. Det er et input, modellen aldrig så under træningen, og
     HR@10 på test-splittet falder fra 0,811 med de gemte embeddings til 0,660.
   - Derfor embeddes hver TSMini-batch, også en enkelt query, sammen med datasættets længste trajectory
     (idx 38103, 195 feature-rækker), hvis output smides væk. Alle trajectories paddes dermed til samme længde.
   - Med den metode er HR@10 0,809, og middelafvigelsen fra de gemte embeddings er 0,0015 (tabellen ovenfor).
   - I responstiden er en TSMini-query derfor en batch på 2.
5. **Gyldigt område:** Et punkt, der flyttes uden for modellens gyldige område, lægges ind på kanten.
   TrajCL's celle-rum har 500 m buffer, og ConvTraj's billede har 175 × 140 celler. Antal flyttede punkter i
   betingelse e): TrajCL: 0, TSMini: 0, ConvTraj: 2. Ingen i a) til d).
6. **ConvTraj's gitter og normalisering** genberegnes fra alle 49.934 trajectories, ligesom i `train.py`, og
   kontrolleres mod træningens konfiguration (175 × 140). Der findes ikke noget embed-script til nye
   trajectories, så ConvTraj embeddes med en lille wrapper omkring `ShortCutCNN.inference`.
7. **L2 for ConvTraj** beregnes i søgningen som ‖e‖² − 2·e·q + ‖q‖² uden kvadratrod. Det giver samme top-10.
8. **Parametre:** For TrajCL tælles kun encoder_q og regression-head, som bruges ved inferens. Momentum-encoderen
   bruges kun under træning og er ikke talt med. Den frosne node2vec-celletabel er angivet for sig.
9. **GPU:** Projektets `.venv` har CPU-versionen af PyTorch. GPU-målingerne er kørt i en separat venv med
   PyTorch 2.1.1+cu121 og ellers de samme pakker. Projektets miljø er ikke ændret.
10. **Tillæg d2/e2:** samlet forskydning af hele query-halvdelen, som alternativ læsning af d) og e). Det er ikke
    en del af planen og vist for sig.
11. **CPU-målinger med `torch.set_flush_denormal(True)`:** Uden den er TSMini ca. 10 gange langsommere på denne
    CPU (104 mod 11 ms pr. query, og 38 min for at embedde alle 49.934), fordi meget små tal (denormale floats)
    regnes langsomt. Indstillingen ændrer ikke embeddings; det er tjekket for hver model på 50 queries, og den
    største ændring står i `note` i `efficiency.csv`. Den er standard ved CPU-inferens. GPU-målingerne er uden
    indstillingen.

12. **Variation mellem kørsler:** CPU-tiderne varierer med op til ca. 20 % mellem kørsler. TSMini på CPU har den
    største spredning (se ±). Tallene her er fra en kørsel, hvor maskinen ikke lavede andet. GPU-tiderne er mere
    stabile.

## Bemærkning om Fréchet-baselinen

Den eksakte Fréchet-søgning er kontrolleret mod `data.ground_truth`; afvigelsen er under 3 mm. Den er hurtig her,
fordi trajectories er korte (33 punkter i gennemsnit for idx 0–9.999), så én Fréchet-beregning kun er ca. 1.100
celler. Implementeringen er numba-kompileret og parallel over 4 kerner. Tiden vokser lineært med databasen
(ca. 5 × ved 49.934 og 100 × ved 1.000.000), og kvadratisk med trajectory-længden. De lærte modellers søgetid
vokser også lineært, men med en langt mindre konstant pr. trajectory.

## Kør igen

```powershell
docker compose up -d db
powershell -ExecutionPolicy Bypass -File models\results\scripts\run_all.ps1 -CudaPython <python med CUDA-PyTorch>
```

Eller enkeltvis fra `models/results/scripts/`: `check_embeddings.py --model M`, `robustness.py --model M`,
`efficiency.py --model M --device cpu|cuda:0`, `efficiency.py --baseline`, til sidst `make_report.py`.
