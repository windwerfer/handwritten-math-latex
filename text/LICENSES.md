# Licences and data provenance

Fine-tuned weights are derived from de-htr-web-v2 (Apache-2.0) and trained on the data below. Terms of each source
apply to the weights/artefacts: ScaDS.AI and DHSD need **attribution (CC BY 4.0)**, fhswf is **AFL-3.0** (keep
notice/attribution), German-Wikipedia text lines are **CC BY-SA 4.0** (share-alike: text only is used as *labels* for
synthetic renders, but treat derived synthetic data as BY-SA). **No NC data is used for training** (v1 train set);
OnHW (CC BY-NC 4.0) and Thomas's note are **evaluation only**, so the weights are not NC-encumbered by them. If you
ever add OnHW or any NC source to training, the resulting weights become **non-commercial**.

| Source | SPDX / terms | Role | URL |
|---|---|---|---|
| de-htr-web-v2 weights + code (naeyn); ImageNet-pretrained ResNet-18 stem provenance: torchvision | Apache-2.0 | init weights / architecture | https://huggingface.co/naeyn/de-htr-web-v2 , https://github.com/pytorch/vision |
| ScaDS.AI German Line/Word (Burghardt & Alzin) | CC-BY-4.0, Zenodo 10.5281/zenodo.18301532 | train (`lines.train`, 4675), early-stop (`lines.val`, 567), eval (`lines.test`, 601); page_id = writer proxy, split manifest v1 | https://doi.org/10.5281/zenodo.18301532 |
| fhswf/german_handwriting | AFL-3.0 | train (10,854 rows, 10,834 usable) | https://huggingface.co/datasets/fhswf/german_handwriting |
| DHSD (Nauman Riaz et al.) | CC-BY-4.0, Zenodo 10.5281/zenodo.18743313 | `train.csv` train (4745 words); `test.csv` eval/report only | https://doi.org/10.5281/zenodo.18743313 |
| German Wikipedia text lines (`data/german_wikipedia_lines.txt`, sources in `german_wikipedia_sources.json`) | CC-BY-SA-4.0 | label text for synthetic renders | https://de.wikipedia.org |
| OnHW-wordsTraj (val fold 0, persons 1+2) | CC-BY-NC-4.0 | **eval only** (never trained on) | https://www.iis.fraunhofer.de/de/ff/lv/dataanalytics/anwproj/schreibtrainer/onhw-dataset.html |
| Thomas's handwriting (`eval/thomas.xnote`, `sentences_de.txt`) | personal data, **not redistributable** | **eval only**; keep the Kaggle dataset private | - |

## Fonts (SPDX OFL-1.1; used only to render synthetic training images; licence texts in `fonts/licenses/`)
1. Architects Daughter - Kimberly Geswein
2. Caveat (variable) - The Caveat Project Authors
3. Covered By Your Grace - Kimberly Geswein
4. Gloria Hallelujah - Kimberly Geswein
5. Indie Flower - The Indie Flower Authors
6. Kalam - Indian Type Foundry
7. La Belle Aurore - Kimberly Geswein
8. Patrick Hand - Patrick Wagesreiter
9. Reenie Beanie - James Grieshaber
10. Shadows Into Light - Kimberly Geswein
11. Shadows Into Light Two - Kimberly Geswein
12. Waiting for the Sunrise - Kimberly Geswein

## Held out (never in training)
Thomas's note + sentences, all OnHW trajectories, ScaDS `val` (stop metric only) and `test` writers/lines, DHSD `test.csv`.
Synthetic text sources exclude any ScaDS val/test transcript. `texthtr.data.assert_clean` refuses to start training
if a train path mentions thomas/.xnote/onhw/sentences_de or is a ScaDS val/test id.
