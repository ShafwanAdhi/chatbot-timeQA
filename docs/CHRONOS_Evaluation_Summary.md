# Rangkuman evaluasi CHRONOS pada TimeQA

## Protokol membaca tabel

- EM menghitung kecocokan jawaban pertama setelah normalisasi TimeQA. F1 adalah rerata token F1 per soal terhadap referensi terbaik. Jawaban kosong dinilai terhadap target kosong.
- Tabel menghitung persentase dari seluruh baris hasil yang tercatat, termasuk galat sebagai miss. Kolom **Galat** mencatat galat hasil akhir. Galat internal yang dipulihkan dicatat tersendiri. Perbandingan berpasangan arsip bisa memakai denominator lain jika galat infrastruktur dikeluarkan.
- Evaluasi utama memakai `closed_context`, Top-5 BM25 + E5 + RRF, dan revisi TimeQA `38b05989070c1168b2bef3d5a2656afeeba763dc`. E1 adalah Hybrid RAG dengan jawaban langsung. E3 adalah CHRONOS dengan parsing, ekstraksi, dan penalaran temporal. Konfigurasi historis dicatat di manifest masing-masing.
- Bandingkan metode pada kohor dan pasokan passage yang sama. Kohor dev C, A, dan B masing-masing berisi 75 Easy dan 75 Hard. Set A dan B berasal dari halaman yang berbeda satu sama lain. Nama C di sini merujuk pada gabungan 128 + 22 soal yang dipakai untuk eksperimen `challenge` dan `legacy`.
- Arsip memakai split `dev` dan `test`. Evaluasi `train` dan hasil E2 belum tercatat. Split test resmi memuat 2.997 Easy dan 3.078 Hard. Hasil test di sini mencakup sampel atau prefiks run yang terhenti.

## 1. Hasil utama pada tiga kohor dev 150 soal

Model utama GPT-OSS-120B. Ekstraksi pada E3, `legacy-label`, dan `challenge` memakai Qwen3.8-27B. `evidence-rag` memakai GPT-OSS-120B untuk membaca kandidat dan menentukan dukungan relasi serta waktu.

| Kohor | Metode | EM tepat/N | F1 | Galat | Sumber |
| --- | --- | --- | --- | --- | --- |
| C | Hybrid RAG (E1) | 75/150 (50,00%) | 61,29% | 0 | [dev-challenge-45bc92a-150-comparison.json](../artifacts/eval/dev-challenge-45bc92a-150-comparison.json) |
| C | CHRONOS challenge | 75/150 (50,00%) | 61,29% | 0 | [dev-challenge-45bc92a-150-comparison.json](../artifacts/eval/dev-challenge-45bc92a-150-comparison.json) |
| C | CHRONOS legacy ketat | 26/150 (17,33%) | 18,83% | 4 | [dev-standard-45bc92a-150.jsonl](../artifacts/eval/dev-standard-45bc92a-150.jsonl) |
| C | CHRONOS legacy longgar | 72/150 (48,00%) | 56,30% | 4 | [dev-standard-45bc92a-150.jsonl](../artifacts/eval/dev-standard-45bc92a-150.jsonl) |
| C | E1 + koreksi label CHRONOS (simulasi replay) | 77/150 (51,33%) | 61,76% | 0 | [dev-standard-45bc92a-150.jsonl](../artifacts/eval/dev-standard-45bc92a-150.jsonl), [referensi E1](../artifacts/eval/dev-challenge-45bc92a-150-comparison.json) |
| A | Hybrid RAG (E1) | 74/150 (49,33%) | 58,76% | 0 | [legacy-label-holdout-a-66cc7fa.comparison.json](../artifacts/eval/legacy-label-holdout-a-66cc7fa.comparison.json) |
| A | CHRONOS legacy longgar | 71/150 (47,33%) | 55,36% | 3 | [legacy-label-holdout-a-66cc7fa.comparison.json](../artifacts/eval/legacy-label-holdout-a-66cc7fa.comparison.json) |
| A | E1 + koreksi label CHRONOS | 73/150 (48,67%) | 58,73% | 0 | [legacy-label-holdout-a-66cc7fa.comparison.json](../artifacts/eval/legacy-label-holdout-a-66cc7fa.comparison.json) |
| B | Hybrid RAG (E1) | 64/150 (42,67%) | 56,86% | 0 | [legacy-label-holdout-b-636bda5.comparison.json](../artifacts/eval/legacy-label-holdout-b-636bda5.comparison.json) |
| B | CHRONOS legacy longgar | 65/150 (43,33%) | 50,45% | 3 | [legacy-label-holdout-b-636bda5.comparison.json](../artifacts/eval/legacy-label-holdout-b-636bda5.comparison.json) |
| B | E1 + koreksi label CHRONOS | 64/150 (42,67%) | 56,86% | 0 | [legacy-label-holdout-b-636bda5.comparison.json](../artifacts/eval/legacy-label-holdout-b-636bda5.comparison.json) |
| B | Pembaca bukti Top-5 + fallback E1 | 65/150 (43,33%) | 58,43% | 0 | [evidence-rag-b-ae5b0ef.comparison.json](../artifacts/eval/evidence-rag-b-ae5b0ef.comparison.json) |
| B | Pembaca bukti Top-5 + abstensi | 37/150 (24,67%) | 28,78% | 60 | [evidence-rag-b-ae5b0ef.comparison.json](../artifacts/eval/evidence-rag-b-ae5b0ef.comparison.json) |
| B | Pembaca bukti + abstensi + retrieval adaptif | 37/150 (24,67%) | 29,62% | 67 | [evidence-rag-b-ae5b0ef.comparison.json](../artifacts/eval/evidence-rag-b-ae5b0ef.comparison.json) |

- Kohor C. `challenge` menghasilkan nol penggantian jawaban dan lima galat internal saat menantang E1. E3 longgar memperbaiki empat soal dan kehilangan tujuh jawaban tepat. Jalur E3 memakai replay parser, ekstraksi awal, dan jawaban langsung jika tersedia, dengan pemulihan/verifikasi live. [dev-challenge-45bc92a-150-comparison.json](../artifacts/eval/dev-challenge-45bc92a-150-comparison.json) [dev-standard-45bc92a-150.jsonl](../artifacts/eval/dev-standard-45bc92a-150.jsonl)
- Kohor A dan B. Koreksi label membuat tiga perubahan dan satu regresi EM di A, serta nol perubahan di B. B memakai versi grounding rujukan sesi dan prioritas cakupan penuh. Selisih A dan B mencakup perbedaan soal, sehingga efektivitas grounding memerlukan ablation pada kasus yang sama. [legacy-label-holdout-a-66cc7fa.comparison.json](../artifacts/eval/legacy-label-holdout-a-66cc7fa.comparison.json) [legacy-label-holdout-b-636bda5.comparison.json](../artifacts/eval/legacy-label-holdout-b-636bda5.comparison.json)
- Bukti + fallback E1 memberi tiga koreksi dan dua regresi. CI 95% selisih EM -2,07 hingga +3,95 poin persentase dari bootstrap per halaman. Alur lengkap mencatat 11 koreksi, 38 regresi, serta 67 respons invalid. Retrieval adaptif menambah passage pada 50 soal, menghasilkan tiga jawaban tambahan, dan tidak menambah EM. [evidence-rag-b-ae5b0ef.comparison.json](../artifacts/eval/evidence-rag-b-ae5b0ef.comparison.json)

## 2. Sampel split test resmi

Semua baris di bagian ini masuk split `test`. Sampel 4, 16, dan 24 selesai sesuai rancangan. Angka 41 berasal dari prefiks run yang terhenti, lalu dipakai ulang untuk replay dan pembandingan model.

| Kohor | Metode | Model | Easy+Hard | EM tepat/N | F1 | Galat | Sumber |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pilot 4 | Hybrid RAG | GPT-OSS-120b | 2+2 | 3/4 (75,00%) | 91,67% | 0 | [test-pilot-120b-e1.jsonl](../artifacts/eval/test-pilot-120b-e1.jsonl) |
| Pilot 4 | CHRONOS | GPT-OSS-120b | 2+2 | 1/4 (25,00%) | 25,00% | 0 | [test-pilot-120b-e3.jsonl](../artifacts/eval/test-pilot-120b-e3.jsonl) |
| Pilot 16 | Hybrid RAG | GPT-OSS-120b | 8+8 | 7/16 (43,75%) | 64,99% | 0 | [test-pilot-ce9d779-e1-s2711.jsonl](../artifacts/eval/test-pilot-ce9d779-e1-s2711.jsonl) |
| Pilot 16 | CHRONOS | GPT-OSS-120b | 8+8 | 4/16 (25,00%) | 28,75% | 0 | [test-pilot-ce9d779-e3-s2711.jsonl](../artifacts/eval/test-pilot-ce9d779-e3-s2711.jsonl) |
| Sampel 24 | Hybrid RAG | GPT-OSS-120b | 12+12 | 10/24 (41,67%) | 50,87% | 0 | [test-02446ba-24-e1.jsonl](../artifacts/eval/test-02446ba-24-e1.jsonl) |
| Sampel 24 | CHRONOS, pemulihan via jawaban langsung | GPT-OSS-120b | 12+12 | 5/24 (20,83%) | 25,46% | 1 | [test-02446ba-24-e3.jsonl](../artifacts/eval/test-02446ba-24-e3.jsonl) |
| Prefiks 41 | CHRONOS legacy longgar | GPT-OSS-120b | 23+18 | 19/41 (46,34%) | 53,87% | 0 | [test-official-03297eb-e3.jsonl](../artifacts/eval/test-official-03297eb-e3.jsonl) |
| Replay 41 | CHRONOS legacy longgar + Qwen3.8-27B ekstraksi | GPT-OSS-120b | 23+18 | 20/41 (48,78%) | 56,31% | 0 | [test-qwen-extractor-8119288-41.jsonl](../artifacts/eval/test-qwen-extractor-8119288-41.jsonl) |
| Prefiks 41 | Hybrid RAG (jawaban arsip dan pelengkap live) | GPT-OSS-120B | 23+18 | 20/41 (48,78%) | 57,41% | 0 | [test-official-03297eb-e3-baseline-41.json](../artifacts/eval/test-official-03297eb-e3-baseline-41.json) |
| Prefiks 41 | CHRONOS ketat (replay) | GPT-OSS-120B | 23+18 | 8/41 (19,51%) | 19,51% | 0 | [test-official-03297eb-e3-baseline-41.json](../artifacts/eval/test-official-03297eb-e3-baseline-41.json) |

- Pada 41 soal, ekstraktor Qwen menambah satu EM terhadap E3 longgar. E1 dan Qwen sama-sama 20/41 EM. F1 E1 57,41% dan F1 Qwen 56,31%. Pada Hard keduanya 6/18 EM. [test-qwen-extractor-8119288-41.jsonl](../artifacts/eval/test-qwen-extractor-8119288-41.jsonl) [test-official-03297eb-e3-baseline-41.json](../artifacts/eval/test-official-03297eb-e3-baseline-41.json)

## 3. Eksperimen pengembangan dev

| Kohor | Metode atau perubahan | Model | Easy+Hard | EM tepat/N | F1 | Galat | Sumber |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dev 16 | CHRONOS awal | GPT-OSS-20b | 8+8 | 2/16 (12,50%) | 12,50% | 1 | [dev-baseline.jsonl](../artifacts/eval/dev-baseline.jsonl) |
| Dev 16 | CHRONOS setelah perluasan pola relasi | GPT-OSS-20b | 8+8 | 2/16 (12,50%) | 12,50% | 2 | [dev-improved.jsonl](../artifacts/eval/dev-improved.jsonl) |
| Dev 16 | CHRONOS dengan review bukti | GPT-OSS-20b | 8+8 | 2/16 (12,50%) | 13,89% | 1 | [dev-reviewed.jsonl](../artifacts/eval/dev-reviewed.jsonl) |
| Dev 16 | CHRONOS audit grounding | GPT-OSS-120b | 8+8 | 2/16 (12,50%) | 12,50% | 0 | [dev-grounding-diagnosis-3e0aa24.jsonl](../artifacts/eval/dev-grounding-diagnosis-3e0aa24.jsonl) |
| Dev 8 | Hybrid RAG | GPT-OSS-20b | 4+4 | 0/8 (0,00%) | 0,00% | 7 | [dev-e1.jsonl](../artifacts/eval/dev-e1.jsonl) |
| Dev 8 | Hybrid RAG, retry | GPT-OSS-20b | 4+4 | 2/8 (25,00%) | 39,17% | 2 | [dev-e1-retry.jsonl](../artifacts/eval/dev-e1-retry.jsonl) |
| Dev 8 | CHRONOS dengan prioritas window waktu | GPT-OSS-20b | 4+4 | 0/8 (0,00%) | 0,00% | 6 | [dev-window.jsonl](../artifacts/eval/dev-window.jsonl) |
| Pilot 6 | Hybrid RAG | GPT-OSS-120b | 3+3 | 3/6 (50,00%) | 63,33% | 0 | [dev-120b-e1.jsonl](../artifacts/eval/dev-120b-e1.jsonl) |
| Pilot 6 | CHRONOS | GPT-OSS-120b | 3+3 | 0/6 (0,00%) | 5,56% | 0 | [dev-120b-e3.jsonl](../artifacts/eval/dev-120b-e3.jsonl) |
| Grounding 32 | Baseline grounding | GPT-OSS-120b | 16+16 | 7/32 (21,88%) | 25,01% | 1 | [dev-grounding-pair-0245c27.jsonl](../artifacts/eval/dev-grounding-pair-0245c27.jsonl) |
| Grounding 32 | Varian grounding ketat | GPT-OSS-120b | 16+16 | 2/32 (6,25%) | 10,65% | 3 | [dev-grounding-pair-3e0aa24.jsonl](../artifacts/eval/dev-grounding-pair-3e0aa24.jsonl) |
| Bukti 32 | Baseline grounding | GPT-OSS-120b | 16+16 | 8/32 (25,00%) | 26,39% | 0 | [dev-evidence-fresh-0245c27.jsonl](../artifacts/eval/dev-evidence-fresh-0245c27.jsonl) |
| Bukti 32 | Klausa relatif afirmatif | GPT-OSS-120b | 16+16 | 10/32 (31,25%) | 31,94% | 1 | [dev-evidence-fresh-10096cb.jsonl](../artifacts/eval/dev-evidence-fresh-10096cb.jsonl) |
| Bukti 32 | Pemulihan label dari sumber | GPT-OSS-120b | 16+16 | 10/32 (31,25%) | 31,94% | 2 | [dev-baseline-d6dbfae.jsonl](../artifacts/eval/dev-baseline-d6dbfae.jsonl) |
| Bukti 32 | Verifikasi bukti lintas span | GPT-OSS-120b | 16+16 | 12/32 (37,50%) | 38,19% | 0 | [dev-adjacent-ce9d779.jsonl](../artifacts/eval/dev-adjacent-ce9d779.jsonl) |
| Bukti 32 | Legacy dengan pemulihan jawaban langsung | GPT-OSS-120b | 16+16 | 10/32 (31,25%) | 32,84% | 0 | [dev-anchored-baseline-02446ba.jsonl](../artifacts/eval/dev-anchored-baseline-02446ba.jsonl) |
| Bukti 32 | Ekstraksi anchored | GPT-OSS-120b | 16+16 | 5/32 (15,62%) | 15,62% | 0 | [dev-anchored-ed2ece7.jsonl](../artifacts/eval/dev-anchored-ed2ece7.jsonl) |
| Bukti 32 | Anchored dengan ID bukti numerik | GPT-OSS-120b | 16+16 | 7/32 (21,88%) | 21,88% | 0 | [dev-anchored-e2171c8.jsonl](../artifacts/eval/dev-anchored-e2171c8.jsonl) |
| Bukti 32 | Anchored dengan pemulihan span bukti | GPT-OSS-120b | 16+16 | 10/32 (31,25%) | 31,94% | 0 | [dev-anchored-c99e3ca.jsonl](../artifacts/eval/dev-anchored-c99e3ca.jsonl) |
| Bukti 32 | Scoped-time | GPT-OSS-120b | 16+16 | 9/32 (28,12%) | 31,66% | 0 | [dev-scoped-time-1cbfe70.jsonl](../artifacts/eval/dev-scoped-time-1cbfe70.jsonl) |
| Bukti 32 | Jawaban tentative dengan tanggal parsial | GPT-OSS-120b | 16+16 | 9/32 (28,12%) | 31,66% | 0 | [dev-tentative-2ff5e9b.jsonl](../artifacts/eval/dev-tentative-2ff5e9b.jsonl) |
| Bukti 32 | Riwayat relasi dengan perluasan bukti live | GPT-OSS-120b | 16+16 | 16/32 (50,00%) | 57,08% | 0 | [dev-history-8119288.jsonl](../artifacts/eval/dev-history-8119288.jsonl) |
| Bukti 32 | Legacy longgar + Qwen3.8-27B ekstraksi | GPT-OSS-120b | 16+16 | 18/32 (56,25%) | 60,27% | 0 | [dev-qwen-extractor-8119288.jsonl](../artifacts/eval/dev-qwen-extractor-8119288.jsonl) |
| Bukti 32 | Fallback kutipan UNVERIFIED (replay), sebelum | GPT-OSS-120B | 16+16 | 9/32 (28,12%) | 31,66% | 0 | [dev-unverified-replay-e14bad5.json](../artifacts/eval/dev-unverified-replay-e14bad5.json) |
| Bukti 32 | Fallback kutipan UNVERIFIED (replay), sesudah | GPT-OSS-120B | 16+16 | 15/32 (46,88%) | 53,18% | 0 | [dev-unverified-replay-e14bad5.json](../artifacts/eval/dev-unverified-replay-e14bad5.json) |
| Bukti 32 | Pemulihan label dari sumber (replay + pelabelan live), sebelum | GPT-OSS-120B | 16+16 | 9/32 (28,12%) | 31,66% | 0 | [dev-source-label-03297eb.json](../artifacts/eval/dev-source-label-03297eb.json) |
| Bukti 32 | Pemulihan label dari sumber (replay + pelabelan live), sesudah | GPT-OSS-120B | 16+16 | 17/32 (53,12%) | 59,43% | 0 | [dev-source-label-03297eb.json](../artifacts/eval/dev-source-label-03297eb.json) |

- Hasil 32 soal grounding dan 32 soal bukti adalah dua kohor berbeda. Di kohor bukti, verifikasi lintas span memberi +6,25 poin EM dan +6,25 poin F1 terhadap baseline yang sudah mengganti dua baris rate limit dengan hasil retry. CI 95% selisih EM 0 hingga +15,63 poin. Manifest mencatat `expand_neighbors=false`. [dev-paired-d6dbfae-ce9d779.json](../artifacts/eval/dev-paired-d6dbfae-ce9d779.json) [dev-baseline-d6-retry.jsonl](../artifacts/eval/dev-baseline-d6-retry.jsonl)
- Replay fallback UNVERIFIED mengurangi jawaban kosong dari 21 menjadi 7. Pemulihan label sumber menguranginya lagi menjadi 4. Riwayat relasi mengurangi satu EM dan Qwen menambah satu EM terhadap replay label sumber yang sama. [dev-unverified-replay-e14bad5.json](../artifacts/eval/dev-unverified-replay-e14bad5.json) [dev-source-label-03297eb.json](../artifacts/eval/dev-source-label-03297eb.json) [dev-history-8119288.jsonl](../artifacts/eval/dev-history-8119288.jsonl) [dev-qwen-extractor-8119288.jsonl](../artifacts/eval/dev-qwen-extractor-8119288.jsonl)

## 4. Audit label dan diagnostik

Audit ekuivalensi manual mengakui alias, terjemahan, akronim, atau detail tambahan bila referennya sama. Gunakan skornya sebagai metrik tambahan di samping EM dan F1 resmi.

| Kohor | Metode | EM | Ekuivalensi manual | Sumber |
| --- | --- | --- | --- | --- |
| Test 16 | Hybrid RAG | 7/16 (43,75%) | 11/16 (68,75%) | [answer-equivalence-audit.json](../artifacts/eval/answer-equivalence-audit.json) |
| Test 16 | CHRONOS | 4/16 (25,00%) | 5/16 (31,25%) | [answer-equivalence-audit.json](../artifacts/eval/answer-equivalence-audit.json) |
| Test 24 | Hybrid RAG | 10/24 (41,67%) | 12/24 (50,00%) | [answer-equivalence-audit.json](../artifacts/eval/answer-equivalence-audit.json) |
| Test 24 | CHRONOS | 5/24 (20,83%) | 6/24 (25,00%) | [answer-equivalence-audit.json](../artifacts/eval/answer-equivalence-audit.json) |
| Dev bukti 32 | CHRONOS legacy | 10/32 (31,25%) | 10/32 (31,25%) | [answer-equivalence-audit.json](../artifacts/eval/answer-equivalence-audit.json) |
| Dev bukti 32 | Scoped-time | 9/32 (28,12%) | 10/32 (31,25%) | [answer-equivalence-audit.json](../artifacts/eval/answer-equivalence-audit.json) |
| Gabungan audit 40 | Hybrid RAG | 17/40 (42,50%) | 23/40 (57,50%) | [answer-equivalence-audit.json](../artifacts/eval/answer-equivalence-audit.json) |
| Gabungan audit 40 | CHRONOS | 9/40 (22,50%) | 11/40 (27,50%) | [answer-equivalence-audit.json](../artifacts/eval/answer-equivalence-audit.json) |

| Audit | N | Hasil | Sumber |
| --- | --- | --- | --- |
| Cakupan teks jawaban pada retrieval | 31 | Top-5 24/31, query relasi Top-5 25/31, tetangga 26/31, konteks penuh 26/31 | [dev-research-retrieval-d6dbfae.jsonl](../artifacts/eval/dev-research-retrieval-d6dbfae.jsonl) |
| Audit ekstraksi dan tanggal | 17 | 17 kasus terpilih untuk tracing bukti dan tanggal. | [dev-evidence-17-audit.jsonl](../artifacts/eval/dev-evidence-17-audit.jsonl) |
| Replay kasus bukti | 17 | 1 perubahan keluaran dari 17 kasus. | [dev-evidence-17-replay.jsonl](../artifacts/eval/dev-evidence-17-replay.jsonl) |
| Replay dan tambahan live | 20 | 17 rekaman baseline dan 3 rekaman live. | [dev-evidence-17-replay-d6dbfae.jsonl](../artifacts/eval/dev-evidence-17-replay-d6dbfae.jsonl) |
| Rerun kasus terpilih | 2 | 1 keluaran valid tanpa EM dan 1 rate limit. | [dev-evidence-17-rerun.jsonl](../artifacts/eval/dev-evidence-17-rerun.jsonl) |
| Rerun prioritas relasi/waktu | 4 | 3 keluaran valid tanpa EM dan 1 rate limit. | [dev-evidence-17-rerun-0aae594.jsonl](../artifacts/eval/dev-evidence-17-rerun-0aae594.jsonl) |
| Replay parser/ekstraktor | 32 | 29 kasus dapat dibandingkan. 1 keluaran berubah. 3 galat. | [dev-evidence-frozen-replay.jsonl](../artifacts/eval/dev-evidence-frozen-replay.jsonl) |
| Replay klausa relatif | 32 | 29 kasus dapat dibandingkan. Nol keluaran berubah. 3 galat. | [dev-evidence-frozen-replay-10096cb.jsonl](../artifacts/eval/dev-evidence-frozen-replay-10096cb.jsonl) |
| Probe ekstraksi dari span terpilih | 4 | 3 dari 4 kutipan verbatim setelah normalisasi spasi. 2 cocok waktu. | [dev-research-span-probe-d6dbfae.json](../artifacts/eval/dev-research-span-probe-d6dbfae.json) |

## 5. Run parsial dan artefak seleksi

Gunakan angka di sini untuk melacak cakupan eksekusi. Laporan tanpa summary tidak membuktikan target pengujian selesai.

| Run | Split | Baris hasil | EM tepat/N | F1 | Galat | Sumber |
| --- | --- | --- | --- | --- | --- | --- |
| CHRONOS dengan pacing | dev | 2 | 0/2 (0,00%) | 0,00% | 2 | [dev-window-paced.jsonl](../artifacts/eval/dev-window-paced.jsonl) |
| CHRONOS dengan token budget terbatas | dev | 2 | 0/2 (0,00%) | 0,00% | 2 | [dev-bounded.jsonl](../artifacts/eval/dev-bounded.jsonl) |
| Uji span yang hanya mencatat manifest | dev | 0 | - | - | - | [dev-adjacent-230a8da.jsonl](../artifacts/eval/dev-adjacent-230a8da.jsonl) |
| Smoke run sebelum perbaikan skoring galat | dev | 4 | 1/4 (25,00%) | 25,00% | 1 | [evidence-rag-b-1f3d3d6.jsonl](../artifacts/eval/evidence-rag-b-1f3d3d6.jsonl) |
| Hybrid RAG, percobaan test penuh | test | 1 | 0/1 (0,00%) | 25,00% | 0 | [test-official-c99e3ca-e1.jsonl](../artifacts/eval/test-official-c99e3ca-e1.jsonl) |
| CHRONOS legacy, percobaan test penuh (semua Easy) | test | 73 | 9/73 (12,33%) | 16,26% | 0 | [test-official-c99e3ca-e3.jsonl](../artifacts/eval/test-official-c99e3ca-e3.jsonl) |

- Arsip `challenge` 128 dan 22 soal adalah pecahan kohor C. Masing-masing 63/128 EM dan 61,51% F1, serta 12/22 EM dan 60,00% F1. [dev-challenge-45bc92a-128.jsonl](../artifacts/eval/dev-challenge-45bc92a-128.jsonl) [dev-challenge-45bc92a-extension-22.jsonl](../artifacts/eval/dev-challenge-45bc92a-extension-22.jsonl)
- Referensi E1 untuk `evidence-rag` disalin dari baseline set B. Berkas hasil test 20 soal dengan sufiks `excluded` dipakai sebagai daftar pengecualian untuk sampel 24. Arsip itu berisi 10/20 EM dan 70,33% F1. Identitas metode tidak tercatat di manifest. [evidence-rag-reference-b.jsonl](../artifacts/eval/evidence-rag-reference-b.jsonl) [test-02446ba-24-excluded.jsonl](../artifacts/eval/test-02446ba-24-excluded.jsonl)
- Berkas seleksi kasus dan pengecualian halaman. [dev-baseline-d6-retry-cases.jsonl](../artifacts/eval/dev-baseline-d6-retry-cases.jsonl) [dev-confirmation-128.jsonl](../artifacts/eval/dev-confirmation-128.jsonl) [dev-confirmation-extension-22.jsonl](../artifacts/eval/dev-confirmation-extension-22.jsonl) [dev-evidence-excluded.jsonl](../artifacts/eval/dev-evidence-excluded.jsonl) [legacy-label-holdout-a-cases.jsonl](../artifacts/eval/legacy-label-holdout-a-cases.jsonl) [legacy-label-holdout-b-cases.jsonl](../artifacts/eval/legacy-label-holdout-b-cases.jsonl)

## Interpretasi untuk paper

Pada kohor C, E1 dan CHRONOS challenge mencapai EM 50,00% dan F1 61,29%, dengan keluaran identik. CHRONOS legacy longgar mencapai EM 48,00% dan F1 56,30%. Pada sampel test 41 soal, pelonggaran E3 naik dari 8/41 menjadi 19/41 EM. Pergantian ekstraktor ke Qwen menghasilkan 20/41 EM, setara dengan Hybrid RAG pada sampel tersebut. Hasil ini mendukung manfaat pelonggaran abstensi bagi E3. Keunggulan E3 atas Hybrid RAG pada split test penuh belum teruji.

Laporan per soal holdout. [legacy-label-holdout-a-66cc7fa.jsonl](../artifacts/eval/legacy-label-holdout-a-66cc7fa.jsonl) [legacy-label-holdout-b-636bda5.jsonl](../artifacts/eval/legacy-label-holdout-b-636bda5.jsonl) [evidence-rag-b-ae5b0ef.jsonl](../artifacts/eval/evidence-rag-b-ae5b0ef.jsonl)
